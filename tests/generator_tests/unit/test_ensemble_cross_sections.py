"""XS characterization policies, moments and compact HDF5 storage contracts."""
from copy import deepcopy
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tables

from dataset_generation.analysis import ensemble_cross_sections as characterization
from dataset_generation.persistence.ensemble_cross_sections import write_ensemble_xs
from tara_samples._shared import ensemble_cross_sections as contract
from tara_samples.export import cross_sections as native, ncrystal_xs, ncrystal_mf7
from tests.generator_tests.fixtures.cross_sections import xs_summary


META = dict(state="solid", temperature_model="fixed_vdos", n_samples=5,
            tara_version="1.1.17", tara_commit="a" * 40,
            external_sources={"sources": {"neutron_endf": {"sha256": "b" * 64}}})
PARAMS = {"ncrystal": {"liquid": False, "fractions": {"C": 1.0}, "atom_label": "C"}, "njoy": {}}


class CharacterizationTests(unittest.TestCase):
    def _result(self, ids, temperature, grid, engine):
        """Construct an ordered native-result stand-in with distinct stochastic curves."""
        ids = tuple(ids)
        rows = np.array([20.0 if i == 0 else float(i) for i in ids])[:, None]
        inelastic = np.broadcast_to(rows, (len(ids), len(grid))).copy()
        runtime = dict(engine=engine, tara_version=META["tara_version"], tara_commit=META["tara_commit"])
        if engine == "ncrystal":
            runtime["ncrystal_version"] = "4.4.6"
            return native.CrossSections(ids, grid, 2*inelastic, inelastic, temperature, None, 1, 1,
                                        None, (), runtime, tuple("c" * 64 for i in ids))
        runtime.update(njoy_sha256="d" * 64, endf_parserpy_version="0.19")
        return native.CrossSections(ids, grid, 2*inelastic, inelastic, temperature, 5.0, 1, 1,
                                    "b" * 64, tuple("e" * 64 for i in ids), runtime)

    def test_ncrystal_preference_and_correct_selected_moments(self):
        properties = np.random.default_rng(42).normal(size=(5, 30))
        def calculate(data, metadata, parameters, indices, source_ids, temperature, energy_ev, **kwargs):
            self.assertEqual(indices, source_ids)
            self.assertEqual(indices[0], 0)
            return self._result(source_ids, temperature, energy_ev, "ncrystal")
        with (patch.object(ncrystal_mf7, "_template"),
              patch.object(ncrystal_xs, "available", return_value=True),
              patch.object(ncrystal_xs, "calculate", side_effect=calculate) as calc,
              patch.object(characterization, "_njoy_xs") as fallback):
            summary = characterization.characterize_ensemble_xs(
                None, META, PARAMS, properties, 3)
        self.assertEqual(calc.call_count, 4)
        fallback.assert_not_called()
        self.assertEqual(summary["selected_sample_ids"].shape, (4, 3))
        for index, selected in enumerate(summary["selected_sample_ids"]):
            self.assertEqual(calc.call_args_list[index].args[3], [0, *selected.tolist()])
            for channel, factor in (("total", 2), ("inelastic", 1)):
                self.assertTrue(np.all(summary[channel]["reference"][index] == 20 * factor))
                self.assertTrue(np.all(summary[channel]["mean"][index] == selected.mean() * factor))
                np.testing.assert_allclose(summary[channel]["std"][index], selected.std(ddof=0) * factor)
                self.assertTrue(np.all(summary[channel]["min"][index] == selected.min() * factor))
                self.assertTrue(np.all(summary[channel]["max"][index] == selected.max() * factor))

    def test_absence_falls_back_and_native_failure_does_not(self):
        properties = np.ones((5, 30), dtype=np.float64)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "neutron.endf"
            base.write_text("verified synthetic input")
            with (patch.object(ncrystal_mf7, "_template"),
                  patch.object(ncrystal_xs, "available", return_value=False),
                  patch.object(characterization, "_njoy_xs", side_effect=lambda data, meta, params, ids, t, grid, *rest:
                               self._result(ids, t, grid, "njoy")) as fallback):
                summary = characterization.characterize_ensemble_xs(
                    None, META, PARAMS, properties, 2, base_endf=base)
                self.assertEqual(fallback.call_count, 4)
                self.assertEqual({p["engine"] for p in summary["provenance"]}, {"njoy"})
            with (patch.object(ncrystal_mf7, "_template"),
                  patch.object(ncrystal_xs, "available", return_value=True),
                  patch.object(ncrystal_xs, "calculate", side_effect=RuntimeError("native failure")),
                  patch.object(characterization, "_njoy_xs") as fallback):
                with self.assertRaisesRegex(RuntimeError, "native failure"):
                    characterization.characterize_ensemble_xs(None, META, PARAMS, properties, 2, base_endf=base)
                fallback.assert_not_called()

    def test_unsupported_engine_or_missing_source_fails_closed(self):
        with (patch.object(ncrystal_mf7, "_template"),
              patch.object(ncrystal_xs, "available", return_value=False)):
            with self.assertRaisesRegex(ValueError, "verified neutron source"):
                characterization.choose_engine(PARAMS, None)

    def test_njoy_private_tape_order_and_cleanup(self):
        from dataset_generation.persistence import replay
        from tara_samples._shared import replay as shared_replay
        from tara_samples.execution import parallel_tasks

        spectrum = SimpleNamespace(energy_grid=np.array([0., 1.]),
                                   density_values=np.array([0., 2.]),
                                   original_starts_at_zero=True)
        reference = SimpleNamespace(_v_attrs=SimpleNamespace(original_starts_at_zero=True))
        data = SimpleNamespace(root=SimpleNamespace(reference=reference))
        ids = [0, 2, 5]
        grid = native.report_energy_grid()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "neutron.endf"
            source.write_text("synthetic")
            made = []

            def complete(worker, calls, workers, **kwargs):
                requests = list(calls)
                self.assertEqual([args[0] for args in requests], ids)
                for args in reversed(requests):
                    path = args[-2] / "sample.endf"
                    path.write_text(str(args[0]))
                    made.append(path)
                    yield args[0], path, {"njoy_sha256": "d" * 64}

            def calculate(files, base, temperature, energy, **kwargs):
                self.assertEqual(list(files), ids)
                self.assertEqual(base, source)
                self.assertEqual([p.read_text() for p in files.values()], list(map(str, ids)))
                return self._result(ids, temperature, energy, "njoy")

            with (patch.object(shared_replay, "restore_reference", return_value=spectrum),
                  patch.object(replay, "read_sample", return_value=spectrum) as replay_sample,
                  patch.object(parallel_tasks, "worker_count", return_value=2),
                  patch.object(parallel_tasks, "completed_calls", side_effect=complete),
                  patch.object(native, "calculate_cross_sections", side_effect=calculate)):
                result = characterization._njoy_xs(
                    data, dict(META, auto_normalize_reference=True), {}, ids,
                    293.6, grid, source, root)
            self.assertEqual(result.source_sample_ids, tuple(ids))
            self.assertEqual([c.args[1] for c in replay_sample.call_args_list], ids[1:])
            self.assertTrue(all(not path.exists() for path in made))
            self.assertTrue(source.is_file())

    def test_native_solid_route_preserves_legacy_and_requires_matching_base(self):
        for atom in ("H", "C"):
            compound = {"ncrystal": dict(liquid=False, fractions={"H": 2/3, "C": 1/3},
                                         atom_label=atom)}
            with tempfile.TemporaryDirectory() as directory:
                base = Path(directory) / "neutron.endf"
                base.write_text("verified synthetic input")
                self.assertEqual(characterization.choose_engine(compound, base),
                                 characterization.NATIVE_SOLID_ROUTE)
                self.assertEqual(characterization.choose_engine(dict(compound, njoy={}), base), "njoy")
                with self.assertRaises(ValueError):
                    characterization.choose_engine(compound, None)
                for invalid in (dict(compound["ncrystal"], liquid=True),
                                dict(compound["ncrystal"], atom_label="O"),
                                dict(compound["ncrystal"], fractions={"C": 1.0}, atom_label="H")):
                    with self.assertRaises(ValueError):
                        characterization.choose_engine({"ncrystal": invalid}, base)

    def test_native_solid_preflight_uses_explicit_pairing_and_cleans_up(self):
        spectrum = SimpleNamespace(energy_grid=np.array([0., 1.]), density_values=np.array([0., 2.]),
                                   original_starts_at_zero=True)
        config = SimpleNamespace(natom=1)
        requests = []
        def pairing(*, expected_component, **kwargs):
            requests.append((expected_component, kwargs))
            return config
        def generate(**kwargs):
            self.assertEqual(kwargs["engine"], "ncrystal")
            self.assertEqual(kwargs["metadata"]["atom_label"], "H")
            target = kwargs["workdir"] / "selected.endf"
            target.write_bytes(b"synthetic")
            return target
        modules = {
            "processing.backends.njoy_executable": SimpleNamespace(resolve_njoy_executable=lambda p: p),
            "processing.core.config": SimpleNamespace(AceGenerationConfig=SimpleNamespace(from_endf=pairing)),
            "dataset_generation.backends.tara": SimpleNamespace(generate_endf=generate),
        }
        with patch.dict(sys.modules, modules):
            characterization.check_native_solid_readiness(spectrum, {}, "H", Path("base.endf"))
            atom, kwargs = requests[0]
            self.assertEqual(atom, "H")
            self.assertEqual(kwargs["emax"], 5.)
            self.assertFalse(Path(kwargs["tsl_endf_files"]["0"]).exists())
            config.natom = 2
            with self.assertRaisesRegex(ValueError, "exactly one principal atom"):
                characterization.check_native_solid_readiness(spectrum, {}, "H", Path("base.endf"))
            modules["processing.core.config"].AceGenerationConfig.from_endf = lambda **kw: config
            with self.assertRaisesRegex(RuntimeError, "lacks selected-component"):
                characterization.check_native_solid_readiness(spectrum, {}, "H", Path("base.endf"))

    def test_mixed_route_passes_component_and_checks_generation_runtime(self):
        from dataset_generation.persistence import replay
        from tara_samples._shared import replay as shared_replay
        from tara_samples.execution import parallel_tasks

        spectrum = SimpleNamespace(energy_grid=np.array([0., 1.]),
                                   density_values=np.array([0., 2.]),
                                   original_starts_at_zero=True)
        reference = SimpleNamespace(_v_attrs=SimpleNamespace(original_starts_at_zero=True))
        data = SimpleNamespace(root=SimpleNamespace(reference=reference))
        ids = [0, 2, 5]
        grid = native.report_energy_grid()
        template = dict(META, atom_label="H", auto_normalize_reference=True)
        identity = {"ncrystal_version": "4.4.6"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "neutron.endf"
            base.write_text("synthetic")
            calls_seen = []
            def complete(worker, calls, workers, **kwargs):
                for args in reversed(list(calls)):
                    self.assertEqual(args[-1], "ncrystal")
                    path = args[-3] / "sample.endf"
                    path.write_text(str(args[0]))
                    calls_seen.append(path)
                    yield args[0], path, identity
            def calculate(files, neutron, temperature, energy, **kwargs):
                self.assertEqual(list(files), ids)
                self.assertEqual([p.read_text() for p in files.values()], list(map(str, ids)))
                self.assertEqual(kwargs["expected_component"], "H")
                return self._result(ids, temperature, energy, "njoy")
            with (patch.object(shared_replay, "restore_reference", return_value=spectrum),
                  patch.object(replay, "read_sample", return_value=spectrum),
                  patch.object(parallel_tasks, "worker_count", return_value=2),
                  patch.object(parallel_tasks, "completed_calls", side_effect=complete),
                  patch.object(native, "calculate_cross_sections", side_effect=calculate)):
                result, observed = characterization._njoy_xs(
                    data, template, {}, ids, 293.6, grid, base, root, mf7_engine="ncrystal")
                self.assertEqual(result.source_sample_ids, tuple(ids))
                self.assertEqual(observed, identity)
                self.assertTrue(all(not path.exists() for path in calls_seen))
                identity.clear()
                with self.assertRaisesRegex(ValueError, "one NCrystal runtime"):
                    characterization._njoy_xs(data, template, {}, ids, 293.6, grid, base, root,
                                              mf7_engine="ncrystal")

    def test_mixed_route_records_distinct_mf7_and_processing_engines(self):
        compound = {"ncrystal": dict(liquid=False, fractions={"H": 2/3, "C": 1/3},
                                     atom_label="C")}
        meta = dict(META, atom_label="C")
        properties = np.ones((5, 30))
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "neutron.endf"
            base.write_text("verified synthetic input")
            def calculate(data, metadata, parameters, ids, t, grid, *rest, **kwargs):
                self.assertEqual(kwargs, {"mf7_engine": "ncrystal"})
                self.assertEqual(parameters, compound["ncrystal"])
                return self._result(ids, t, grid, "njoy"), {"ncrystal_version": "4.4.6"}
            with (patch.object(characterization, "_njoy_xs", side_effect=calculate) as run,
                  patch.object(ncrystal_xs, "calculate") as direct):
                summary = characterization.characterize_ensemble_xs(None, meta, compound, properties, 2,
                                                                     base_endf=base)
            self.assertEqual(run.call_count, 4)
            direct.assert_not_called()
            for record in summary["provenance"]:
                self.assertEqual(record["engine"], "njoy")
                self.assertEqual(record["mf7_generation_engine"], "ncrystal")
                self.assertEqual(record["selected_component"], "C")
                self.assertEqual(record["xs_basis"], "selected_principal_atom")
            for mutation in ({"selected_component": "H"}, {"principal_atom_count": 2},
                             {"mf7_generation_runtime": {"ncrystal_version": "other"}},
                             {"xs_basis": "compound"}):
                changed = deepcopy(summary)
                changed["provenance"][0].update(mutation)
                with self.assertRaises(ValueError):
                    contract.validate_summary(changed, accepted_samples=5, metadata=meta)

    def test_native_misaligned_sample_identity_rejected(self):
        properties = np.ones((5, 30), dtype=np.float64)
        with (patch.object(ncrystal_mf7, "_template"),
              patch.object(ncrystal_xs, "available", return_value=True),
              patch.object(ncrystal_xs, "calculate", side_effect=lambda *args, **kwargs:
                           self._result([0, 2, 3], args[5], args[6], "ncrystal"))):
            with self.assertRaisesRegex(ValueError, "selected population"):
                characterization.characterize_ensemble_xs(None, META, PARAMS, properties, 2)


class StorageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "material.h5"
        self.metadata = dict(META, has_ensemble_cross_sections=True)
        self.summary = xs_summary(self.metadata, accepted=5, requested=3)

    def _file(self):
        """Make a minimal private compact-file header for the XS writer."""
        dataset = tables.open_file(self.path, "w")
        dataset.root._v_attrs.dataset_id = "source"
        dataset.create_group("/", "reference")._v_attrs.sample_id = 0
        reconstruction = dataset.create_group("/", "reconstruction")
        engine = dataset.create_group(reconstruction, "ncrystal")
        dataset.create_array(engine, "parameters_json", np.frombuffer(b"{}", dtype=np.uint8))
        self.addCleanup(dataset.close)
        return dataset

    def test_roundtrip_preserves_exact_coordinates_and_arrays(self):
        with self._file() as data:
            write_ensemble_xs(data, self.summary, accepted_samples=5, metadata=self.metadata)
            observed = contract.read_optional_ensemble_xs(
                data, self.metadata, accepted_samples=5, required=True)
            np.testing.assert_array_equal(observed["selected_sample_ids"], self.summary["selected_sample_ids"])
            self.assertEqual(observed["provenance"], self.summary["provenance"])
            for channel in contract.CHANNELS:
                for key in contract.STATISTICS:
                    self.assertEqual(observed[channel][key].tobytes(), self.summary[channel][key].tobytes())

    def test_mixed_provenance_uses_ncrystal_reconstruction(self):
        self.metadata["atom_label"] = "H"
        for record in self.summary["provenance"]:
            record.update(engine="njoy", input_kind="generated_mf7_endf",
                          base_endf_sha256="b" * 64, processing_emax_ev=5.0, nbin=16, tolerance=.001,
                          selected_component="H", mf7_generation_engine="ncrystal",
                          mf7_generation_runtime={"ncrystal_version": "4.4.6"},
                          xs_basis="selected_principal_atom")
            record["runtime"] = dict(engine="njoy", tara_version=META["tara_version"],
                                     tara_commit=META["tara_commit"], njoy_sha256="d" * 64,
                                     endf_parserpy_version="0.19")
        with self._file() as data:
            write_ensemble_xs(data, self.summary, accepted_samples=5, metadata=self.metadata)
            actual = contract.read_optional_ensemble_xs(data, self.metadata, accepted_samples=5, required=True)
            self.assertEqual(actual["provenance"], self.summary["provenance"])
            data.remove_node("/reconstruction/ncrystal", recursive=True)
            with self.assertRaisesRegex(ValueError, "lacks reconstruction"):
                contract.read_ensemble_xs(data, accepted_samples=5, metadata=self.metadata)

    def test_historical_omission_and_inconsistent_flag(self):
        with self._file() as data:
            self.assertIsNone(contract.read_optional_ensemble_xs(data, META, accepted_samples=5))
            with self.assertRaisesRegex(ValueError, "Missing required"):
                contract.read_optional_ensemble_xs(data, META, accepted_samples=5, required=True)
            with self.assertRaisesRegex(ValueError, "flag or group"):
                contract.read_optional_ensemble_xs(data, self.metadata, accepted_samples=5)
            write_ensemble_xs(data, self.summary, accepted_samples=5, metadata=self.metadata)
            with self.assertRaisesRegex(ValueError, "flag or group"):
                contract.read_optional_ensemble_xs(data, META, accepted_samples=5)

    def test_invalid_ids_moments_coordinates_and_provenance(self):
        mutations = [
            lambda s: s["selected_sample_ids"].__setitem__((0, 0), 0),
            lambda s: s["selected_sample_ids"].__setitem__((0, 1), 1),
            lambda s: s["selected_sample_ids"].__setitem__((0, 2), 6),
            lambda s: s["total"]["std"].__setitem__((0, 0), 1.0),
            lambda s: s["inelastic"]["reference"].__setitem__((0, 0), 3.0),
            lambda s: s["energy_ev"].__setitem__(1, 0.0),
            lambda s: s["temperatures_k"].__setitem__(0, 296.0),
            lambda s: s["provenance"][0]["runtime"].update(tara_commit="d" * 40),
            lambda s: s["provenance"][0].update(input_set_sha256="bad"),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                summary = deepcopy(self.summary)
                mutate(summary)
                with self.assertRaises(ValueError):
                    contract.validate_summary(summary, accepted_samples=5, metadata=self.metadata)

    def test_group_population_binding_and_unit_corruption(self):
        with self._file() as data:
            write_ensemble_xs(data, self.summary, accepted_samples=5, metadata=self.metadata)
            with self.assertRaisesRegex(ValueError, "population identity"):
                contract.read_ensemble_xs(data, accepted_samples=6, metadata=self.metadata)
            data.root.ensemble.cross_sections.total.reference._v_attrs.unit = "m2"
            with self.assertRaisesRegex(ValueError, "storage array"):
                contract.read_ensemble_xs(data, accepted_samples=5, metadata=self.metadata)

    def test_writer_rolls_back_group_on_readback_failure(self):
        from dataset_generation.persistence import ensemble_cross_sections as writer
        with self._file() as data:
            data.create_group("/", "ensemble")
            data.create_group("/ensemble", "other")
            with patch.object(writer, "read_ensemble_xs", side_effect=RuntimeError("readback failed")):
                with self.assertRaisesRegex(RuntimeError, "readback failed"):
                    write_ensemble_xs(data, self.summary, accepted_samples=5, metadata=self.metadata)
            self.assertNotIn(contract.GROUP, data)
            self.assertIn("/ensemble/other", data)
