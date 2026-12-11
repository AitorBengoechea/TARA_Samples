"""Portable subset storage, archive integration and native replay qualification."""

import copy
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from tara_samples import dataset
from tara_samples.export import pipeline, portable_ensemble as portable
from . import compare_endf_bundles


def write_ensemble_fixture(source, destination, manifest, *, characterization=None, report_out=None):
    """Deterministic placeholder for existing tests of mocked ENDF processors.

    This is not HDF5; actual HDF5 writing and reading are tested below.
    """
    payload = {"dataset": manifest["dataset_sha256"], "ids": portable._mapping(manifest)}
    destination.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return {"file": "ensemble.h5", "sha256": dataset._sha256(destination)}


def _manifest(source, ids, version="1.1.10", engine="njoy"):
    import tables
    from tara_samples._shared.source_inputs import ACQUISITION_FIELDS
    from tara_samples.export.neutron_input import expected_source

    with tables.open_file(source, "r") as data:
        metadata = json.loads(data.root._v_attrs.metadata_json)
        source_id = str(data.root._v_attrs.dataset_id)
    # Synthetic manifest for portable storage tests, not evidence of an ACE run.
    # Current source provenance must still satisfy the production manifest contract.
    neutron = expected_source(metadata)
    base_digest = "base-digest" if neutron is None else neutron["sha256"]
    receipt = neutron
    if neutron is not None and neutron["acquisition"] == "local":
        receipt = {key: value for key, value in neutron.items()
                   if key not in ({"url"} | ACQUISITION_FIELDS)}
    files = {i: (None, 293.6) for i in [0, *ids]}
    return pipeline._bundle_manifest(
        "graphite", source_id, dataset._sha256(source), metadata, 293.6, engine,
        "native", {"tara_version": version, "tara_commit": "test"}, 42, ids,
        files, "ace-digest", base_digest, base_endf_source=receipt)


def _characterization(manifest, values):
    from types import SimpleNamespace
    import numpy as np
    from tara_samples.selection.spectral_summary import summarize_spectra

    ids = portable._mapping(manifest)[1:]
    energy = np.array([0., .1, .2])
    reference = SimpleNamespace(energy_grid=energy, density_values=np.array([0., 10., 0.]))
    spectra = [(i, SimpleNamespace(energy_grid=energy, density_values=np.array([0., 10.-j, 2.*j])))
               for j, i in enumerate(ids, 1)]
    return {"dataset_id": manifest["dataset_id"], "temperature_k": manifest["temperature_k"],
            "tara_version": manifest["runtime"]["tara_version"],
            "spectra": summarize_spectra(reference, iter(spectra), ids), "thermodynamics": None,
            "selected_thermodynamics": {"source_sample_ids": portable._mapping(manifest),
                                        "properties": list(portable.PROPERTIES),
                                        "native_values": values.tolist()}}


@unittest.skipUnless(find_spec("numpy") and find_spec("tables") and find_spec("scipy"),
                     "Portable storage tests require the scientific array libraries")
class PortableEnsembleTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import tables

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source.h5"
        self.target = self.root / "ensemble.h5"
        self.ids = [2, 4, 7, 9]
        self.values = np.arange(20, dtype=np.float64).reshape(5, 4) + 1
        with tables.open_file(self.source, "w") as f:
            f.root._v_attrs.schema_version = 6
            f.root._v_attrs.dataset_id = "source-fixture"
            f.root._v_attrs.metadata_json = json.dumps({"material": "graphite", "state": "solid",
                "temperature_model": "fixed_vdos", "n_samples": 10,
                "auto_normalize_reference": True, "nuclear_data_library": "JEFF-4.0"})
            reference = f.create_group("/", "reference")
            reference._v_attrs.sample_id = 0
            reference._v_attrs.original_starts_at_zero = True
            f.create_array(reference, "energy_ev", np.array([0., .1, .2]))
            f.create_array(reference, "density_per_ev", np.array([0., 10., 0.]))
            reconstruction = f.create_group("/", "reconstruction")
            for backend in ("njoy", "ncrystal"):
                group = f.create_group(reconstruction, backend)
                portable._json_array(f, group, "parameters_json", {"fixture": backend})
            samples = f.create_group("/", "samples")
            f.create_table("/", "case_index", obj=np.array([(1, 1, 6, 5), (2, 6, 11, 5)],
                dtype=[("case_id", "i8"), ("first_sample_id", "i8"),
                       ("stop_sample_id", "i8"), ("n_samples", "i8")]))
            for case_id, ranges in ((1, ((1, 3), (3, 6))), (2, ((6, 11),))):
                case = f.create_group(samples, f"case_{case_id:06d}")
                case._v_attrs.evaluation_mode = "stochastic"
                portable._json_array(f, case, "config_json", {"fixture": case_id})
                portable._json_array(f, case, "generation_json", {"fixture": True})
                for block_id, (start, stop) in enumerate(ranges):
                    block = f.create_group(case, f"block_{block_id:06d}")
                    block._v_attrs.first_sample_id, block._v_attrs.stop_sample_id = start, stop
                    block._v_attrs.n_domains = 1
                    f.create_array(block, "boundaries_ev", [[0., .2]])
                    f.create_array(block, "sample_id", np.arange(start, stop, dtype=np.int64))
                    f.create_array(block, "spatial_multipliers", np.arange(start, stop)[:, None] / 10.)
                    if case_id == 1:
                        f.create_array(block, "amplitude_multipliers", -np.arange(start, stop)[:, None] / 10.)
        self.manifest = _manifest(self.source, self.ids)
        self.characterization = _characterization(self.manifest, self.values)

    def write(self, **kwargs):
        return portable.write_ensemble(self.source, self.target, self.manifest,
                                       characterization=self.characterization, **kwargs)

    def test_exact_subset_mapping_multipliers_and_properties(self):
        import numpy as np
        import tables
        from tara_samples._shared.physical_units import INDEPENDENT_PROPERTIES, DEPENDENT_PROPERTIES

        with (patch.object(portable, "_evaluate_selected", side_effect=AssertionError("Unexpected repeat calculation")),
              patch.object(dataset, "_reconstruct", side_effect=AssertionError("Unexpected repeat replay"))):
            descriptor = self.write()
        self.assertEqual(descriptor["sha256"], dataset._sha256(self.target))
        self.assertNotEqual(descriptor["dataset_id"], self.manifest["dataset_id"])
        self.assertEqual(descriptor["reconstruction_records"], ["leapr", "ncmat"])
        self.assertEqual(descriptor["thermodynamic_method"], "selection_features")
        with tables.open_file(self.target) as f, tables.open_file(self.source) as source:
            self.assertEqual(f.root._v_attrs.dataset_kind, "selected_ensemble")
            self.assertEqual(f.root._v_attrs.schema_version, 6)
            self.assertEqual(json.loads(f.root._v_attrs.metadata_json)["n_samples"], 4)
            np.testing.assert_array_equal(f.root.sample_mapping.export_index[:], np.arange(5))
            np.testing.assert_array_equal(f.root.sample_mapping.source_sample_id[:], [0, *self.ids])
            np.testing.assert_array_equal(f.root.thermodynamics.native_values[:], self.values)
            self.assertTrue(descriptor["has_selected_vdos"])
            self.assertNotIn("/ensemble/vdos", f)
            from tara_samples._shared.ensemble_vdos import FIELDS
            for key in FIELDS:
                np.testing.assert_array_equal(f.root.vdos_statistics._f_get_child(key)[:],
                                              self.characterization["spectra"][key])
            factors = {name: factor for name, _, factor in INDEPENDENT_PROPERTIES + DEPENDENT_PROPERTIES}
            np.testing.assert_array_equal(f.root.thermodynamics.physical_values[:],
                                          self.values * [factors[name] for name in portable.PROPERTIES])
            self.assertEqual(f.root.thermodynamics._v_attrs.temperature_k, 293.6)
            np.testing.assert_array_equal(f.root.reference.energy_ev[:], source.root.reference.energy_ev[:])
            np.testing.assert_array_equal(f.root.reference.density_per_ev[:], source.root.reference.density_per_ev[:])
            self.assertEqual(f.root.case_index[:]["first_sample_id"].tolist(), [1, 3])
            self.assertEqual(f.root.case_index[:]["stop_sample_id"].tolist(), [3, 5])
            for block in f.root.samples.case_000001._f_iter_nodes("Group"):
                self.assertIn("amplitude_multipliers", block._v_children)
            block = next(f.root.samples.case_000002._f_iter_nodes("Group"))
            self.assertNotIn("amplitude_multipliers", block._v_children)
            np.testing.assert_array_equal(block.spatial_multipliers[:, 0], np.array([7, 9]) / 10.)
            for backend in ("njoy", "ncrystal"):
                path = f"/reconstruction/{backend}/parameters_json"
                np.testing.assert_array_equal(f.get_node(path)[:], source.get_node(path)[:])
        with self.assertRaises(FileExistsError):
            self.write()

    def test_subset_identity_does_not_depend_on_export_engine_runtime(self):
        import tables

        first = self.write()
        other = self.root / "other.h5"
        self.manifest["runtime"].update(njoy_sha256="different", njoy_release="2016.78")
        self.manifest["ncrystal"] = {"ncrystal_version": "4.4.6"}
        second = portable.write_ensemble(self.source, other, self.manifest,
                                         characterization=self.characterization)
        self.assertEqual(first["dataset_id"], second["dataset_id"])
        with tables.open_file(other) as f:
            provenance = dataset._read_json(f.root.provenance.source_json)
            self.assertEqual(provenance["runtime"], {"tara_version": "1.1.10", "tara_commit": "test"})

    def test_backend_availability_is_independent(self):
        import tables

        for present, missing, engine, expected in (("njoy", "ncrystal", "njoy", ["leapr"]),
                                                     ("ncrystal", "njoy", "ncrystal", ["ncmat"])):
            with self.subTest(present=present):
                source = self.root / (present + ".h5")
                source.write_bytes(self.source.read_bytes())
                with tables.open_file(source, "a") as f:
                    f.remove_node("/reconstruction/" + missing, recursive=True)
                manifest = _manifest(source, self.ids, engine=engine)
                descriptor = portable.write_ensemble(source, self.root / (present + "-selected.h5"), manifest,
                    characterization=_characterization(manifest, self.values))
                self.assertEqual(descriptor["reconstruction_records"], expected)

    def test_ineligible_vdos_keeps_native_values_only(self):
        import tables

        with tables.open_file(self.source, "a") as f:
            metadata = json.loads(f.root._v_attrs.metadata_json)
            metadata["auto_normalize_reference"] = False
            f.root._v_attrs.metadata_json = json.dumps(metadata)
        manifest = _manifest(self.source, self.ids, version="1.1.16")
        descriptor = portable.write_ensemble(self.source, self.target, manifest,
            characterization=_characterization(manifest, self.values))
        self.assertFalse(descriptor["physical_units_available"])
        with tables.open_file(self.target) as f:
            self.assertNotIn("physical_values", f.root.thermodynamics._v_children)
            self.assertEqual(f.root.thermodynamics.native_values.shape, (5, 4))

    def test_new_tara_version_preserves_physical_values(self):
        import numpy as np
        import tables
        from tara_samples._shared.physical_units import INDEPENDENT_PROPERTIES, DEPENDENT_PROPERTIES

        manifest = _manifest(self.source, self.ids, version="1.1.16")
        descriptor = portable.write_ensemble(self.source, self.target, manifest,
            characterization=_characterization(manifest, self.values))
        self.assertTrue(descriptor["physical_units_available"])
        factors = {name: factor for name, _, factor in INDEPENDENT_PROPERTIES + DEPENDENT_PROPERTIES}
        with tables.open_file(self.target) as f:
            np.testing.assert_array_equal(f.root.thermodynamics.physical_values[:],
                                          self.values * [factors[name] for name in portable.PROPERTIES])

    def test_rejects_mismatched_ids_temperature_runtime_and_source(self):
        for path, replacement in (("source_sample_ids", [0, 2, 4, 7, 10]),
                                  ("native_values", [[float("nan")] * 4] * 5),
                                  ("properties", list(reversed(portable.PROPERTIES)))):
            char = copy.deepcopy(self.characterization)
            char["selected_thermodynamics"][path] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                portable.write_ensemble(self.source, self.target, self.manifest, characterization=char)
            self.assertFalse(self.target.exists())
        for key, replacement in (("temperature_k", 500.), ("tara_version", "other"), ("dataset_id", "other")):
            char = dict(self.characterization, **{key: replacement})
            with self.subTest(key=key), self.assertRaises(ValueError):
                portable.write_ensemble(self.source, self.target, self.manifest, characterization=char)
            self.assertFalse(self.target.exists())
        with self.assertRaisesRegex(ValueError, "Source dataset changed"):
            portable.write_ensemble(self.source, self.target, dict(self.manifest, dataset_sha256="bad"),
                                    characterization=self.characterization)
        self.assertFalse(self.target.exists())

    def test_seeded_fallback_evaluates_only_requested_ids(self):
        import numpy as np
        import tables
        from types import SimpleNamespace
        from unittest.mock import Mock

        expected = self.characterization["spectra"]
        grid = np.array(expected["energy_ev"])
        reference = SimpleNamespace(energy_grid=grid, density_values=np.array(expected["reference_per_ev"]))
        spectra = [(p["sample_id"], SimpleNamespace(energy_grid=grid, density_values=np.array(p["density_per_ev"])))
                   for p in expected["previews"]]
        calculator = Mock()
        calculator.evaluate.side_effect = [row[None, :] for row in self.values]
        module = SimpleNamespace(ThermodynamicBatchCalculator=Mock(return_value=calculator))
        output = {}
        with (patch.dict("sys.modules", {"analyzer.physics.thermodynamics": module}),
              patch.object(dataset, "_read_reference", return_value=reference),
              patch.object(dataset, "_reconstruct", return_value=iter(spectra)) as replay):
            desc = portable.write_ensemble(self.source, self.target, self.manifest, report_out=output)
        replay.assert_called_once()
        self.assertEqual(replay.call_args.args[2], self.ids)
        self.assertEqual(calculator.evaluate.call_count, len(self.ids) + 1)
        self.assertEqual(desc["thermodynamic_method"], "selected_only_replay")
        self.assertEqual(output["spectra"], expected)
        with tables.open_file(self.target) as data:
            np.testing.assert_array_equal(data.root.thermodynamics.native_values[:], self.values)

    def test_invalid_selected_vdos_mapping_blocks_publication(self):
        bad = copy.deepcopy(self.characterization)
        bad["spectra"]["source_sample_ids"][-1] += 1
        with self.assertRaisesRegex(ValueError, "accepted mapping"):
            portable.write_ensemble(self.source, self.target, self.manifest, characterization=bad)
        self.assertFalse(self.target.exists())

    def test_historical_and_corrupt_portable_vdos(self):
        import tables
        from tara_samples.ensemble import Ensemble

        self.write()
        with tables.open_file(self.target, "a") as data:
            data.root.vdos_statistics._v_attrs.selected_samples = 3
        with self.assertRaisesRegex(ValueError, "identity or population"):
            Ensemble(self.target)
        with tables.open_file(self.target, "a") as data:
            data.remove_node("/vdos_statistics", recursive=True)
        with self.assertRaisesRegex(ValueError, "flag or group"):
            Ensemble(self.target)
        with tables.open_file(self.target, "a") as data:
            meta = json.loads(data.root._v_attrs.metadata_json)
            meta.pop("has_selected_vdos")
            data.root._v_attrs.metadata_json = json.dumps(meta)
        old = Ensemble(self.target)
        self.assertFalse(old.info()["has_selected_vdos"])
        self.assertIsNone(old.vdos_statistics())

    def test_selected_feature_extraction_preserves_float64_rows(self):
        import numpy as np
        from tara_samples.selection.characterization import selected_thermodynamics

        ids = np.arange(1, 11, dtype=np.int64)
        features = np.arange(40, dtype=np.float64).reshape(10, 4) / 7
        reference = np.arange(4, dtype=np.float64)
        payload = selected_thermodynamics(ids, features, self.ids, portable.PROPERTIES, reference)
        self.assertEqual(payload["source_sample_ids"], [0, *self.ids])
        np.testing.assert_array_equal(payload["native_values"], np.vstack((reference, features[np.array(self.ids) - 1])))

    def test_archive_adds_portable_members_and_preserves_endf(self):
        files = {}
        for sample_id in [0, *self.ids]:
            path = self.root / f"original-{sample_id}.endf"
            path.write_bytes(f"fixture-{sample_id}".encode())
            files[sample_id] = path, 293.6
        previous, current = self.root / "previous.zip", self.root / "current.zip"
        pipeline._publish_zip(previous, self.root / "stage-previous.zip", files, self.manifest)
        # Use actual HDF5 writer and the same selected-only report summary.
        original = portable.write_ensemble
        with patch.object(portable, "write_ensemble", side_effect=lambda *a, **k:
                          original(*a, characterization=self.characterization, report_out=k.get("report_out"))):
            pipeline._publish_zip(current, self.root / "stage-current.zip", files, self.manifest,
                                  source_dataset=self.source)
        with ZipFile(current) as archive:
            saved = json.loads(archive.read("manifest.json"))
            html = archive.read("report.html").decode()
            self.assertIn("min–max of all 4 selected spectra", html)
            self.assertNotIn('id="thermo"', html)
            self.assertEqual(archive.namelist(), ["report.html", "manifest.json", "ensemble.h5", "export_ensemble"] +
                             [f"samples/sample_{i}.endf" for i in range(5)])
            self.assertEqual(saved["ensemble"]["sha256"], dataset._sha256(self.target))
            script = Path(pipeline.__file__).with_name("export_ensemble")
            self.assertEqual(archive.read("export_ensemble"), script.read_bytes())
            self.assertTrue(archive.getinfo("export_ensemble").external_attr >> 16 & 0o111)
            self.assertEqual(saved["ensemble"]["export_script"],
                             {"file": "export_ensemble", "sha256": dataset._sha256(script)})
            self.assertEqual({k: v for k, v in saved.items() if k != "ensemble"}, self.manifest)
            self.assertNotIn("ensemble", self.manifest)
        self.assertTrue(compare_endf_bundles.compare(previous, current)["exact_match"])
        damaged = self.root / "damaged.zip"
        for member, error in (("ensemble.h5", "Portable ensemble member checksum"),
                              ("export_ensemble", "Portable export script checksum")):
            with ZipFile(current) as archive, ZipFile(damaged, "w") as out:
                for name in archive.namelist():
                    out.writestr(name, b"damaged" if name == member else archive.read(name))
            with self.assertRaisesRegex(ValueError, error):
                compare_endf_bundles.compare(previous, damaged)
        # UI-07a archives remain readable even without the later script.
        previous_portable = self.root / "previous-portable.zip"
        with ZipFile(current) as archive, ZipFile(previous_portable, "w") as out:
            older = json.loads(archive.read("manifest.json"))
            older["ensemble"].pop("export_script")
            for name in archive.namelist():
                if name == "export_ensemble":
                    continue
                out.writestr(name, json.dumps(older) if name == "manifest.json" else archive.read(name))
        self.assertTrue(compare_endf_bundles.compare(previous_portable, current)["exact_match"])

    def test_failed_portable_creation_blocks_publication(self):
        files = {}
        for i in [0, *self.ids]:
            path = self.root / f"original-{i}.endf"
            path.write_bytes(b"fixture")
            files[i] = path, 293.6
        with patch.object(portable, "write_ensemble", side_effect=ValueError("invalid portable subset")):
            with self.assertRaisesRegex(ValueError, "invalid portable subset"):
                pipeline._publish_zip(self.root / "out.zip", self.root / "stage.zip", files, self.manifest,
                                      source_dataset=self.source)
        self.assertFalse((self.root / "out.zip").exists())


@unittest.skipUnless(os.environ.get("TARA_SAMPLES_NATIVE_ENSEMBLE") == "1", "Native qualification is opt-in")
class NativePortableEnsembleTests(unittest.TestCase):
    def _runtime(self):
        from importlib.metadata import distribution

        tara = distribution("tara")
        installed = json.loads(tara.read_text("direct_url.json") or "{}")
        revision = installed.get("vcs_info", {}).get("commit_id") or os.environ.get("TARA_SAMPLES_TARA_COMMIT")
        self.assertTrue(tara.version)
        self.assertRegex(revision or "", r"^[0-9a-f]{40}$",
                         "Prepare TARA main and record its actual revision")
        print(f"Native ensemble qualification: TARA {tara.version} ({revision})", flush=True)
        return {"tara_version": tara.version, "tara_commit": revision}

    def test_statistical_scan_values_are_retained(self):
        import numpy as np
        import tables
        from tara_samples.selection import statistical_selection, thermodynamic_scan

        runtime = self._runtime()
        source = dataset._dataset_path("graphite")
        with tables.open_file(source, "r") as data:
            first = int(data.root.case_index[0]["stop_sample_id"]) - 100
        scan = thermodynamic_scan.ThermodynamicScan(source, 293.6, portable.PROPERTIES, 200,
                                                   first_id=first, n_jobs=1)
        selection = statistical_selection.select_from_scan(scan, 10, seed=42,
                                                            calibration_size=128, characterize=True)
        manifest = _manifest(source, list(selection.selected_ids), runtime["tara_version"])
        manifest["runtime"] = runtime
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "ensemble.h5"
            with patch.object(portable, "_evaluate_selected", side_effect=AssertionError("Unexpected recomputation")):
                descriptor = portable.write_ensemble(source, target, manifest,
                                                     characterization=selection.characterization)
            self.assertEqual(descriptor["thermodynamic_method"], "selection_features")
            with tables.open_file(target) as data:
                np.testing.assert_array_equal(data.root.thermodynamics.native_values[:],
                    selection.characterization["selected_thermodynamics"]["native_values"])
                self.assertEqual(data.root.sample_mapping.source_sample_id[:].tolist(),
                                 [0, *selection.selected_ids])

    def test_graphite_1000_exact_replay_and_serializer_equivalence(self):
        """Qualify all 1000 selected spectra and available format inputs, without NJOY processing."""
        import numpy as np
        import tables
        from tara_samples.export import ncrystal_mf7

        runtime = self._runtime()
        source = dataset._dataset_path("graphite")
        with tables.open_file(source, "r") as data:
            count = json.loads(data.root._v_attrs.metadata_json)["n_samples"]
        self.assertGreaterEqual(count, 1000)
        ids = pipeline._select_ids(1000, count, 42)
        manifest = _manifest(source, ids, runtime["tara_version"])
        manifest["runtime"] = runtime
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "ensemble.h5"
            started = perf_counter()
            descriptor = portable.write_ensemble(source, target, manifest)
            print("Portable HDF5 creation seconds:", perf_counter() - started, flush=True)
            self.assertTrue(descriptor["physical_units_available"])
            self.assertEqual(descriptor["reconstruction_records"], ["leapr", "ncmat"])
            with tables.open_file(source) as a, tables.open_file(target) as b:
                ma = json.loads(a.root._v_attrs.metadata_json)
                mb = json.loads(b.root._v_attrs.metadata_json)
                ra, rb = dataset._read_reference(a, ma), dataset._read_reference(b, mb)
                np.testing.assert_array_equal(ra.energy_grid, rb.energy_grid)
                np.testing.assert_array_equal(ra.density_values, rb.density_values)
                for index, ((source_id, sa), (local_id, sb)) in enumerate(zip(
                        dataset._reconstruct(a, ma, ids, reference=ra),
                        dataset._reconstruct(b, mb, list(range(1, 1001)), reference=rb), strict=True), 1):
                    self.assertEqual(source_id, ids[index - 1])
                    self.assertEqual(local_id, index)
                    np.testing.assert_array_equal(sa.energy_grid, sb.energy_grid)
                    np.testing.assert_array_equal(sa.density_values, sb.density_values)
                # Compare the native LEAPR serialization, not formatted approximations.
                for (i, deck_a, _), (j, deck_b, _) in zip(
                        pipeline._leapr_calls(a, ma, [*ids, 0], 293.6, root),
                        pipeline._leapr_calls(b, mb, [*range(1, 1001), 0], 293.6, root), strict=True):
                    self.assertEqual(i, 0 if j == 0 else ids[j - 1])
                    self.assertEqual(deck_a, deck_b)
                pa = dataset._read_json(a.root.reconstruction.ncrystal.parameters_json)
                pb = dataset._read_json(b.root.reconstruction.ncrystal.parameters_json)
                ta, tb = ncrystal_mf7._template(pa), ncrystal_mf7._template(pb)
                ncrystal_mf7._prepare_ncmat(ra, pa, ta, root / "a.ncmat")
                ncrystal_mf7._prepare_ncmat(rb, pb, tb, root / "b.ncmat")
                self.assertEqual((root / "a.ncmat").read_bytes(), (root / "b.ncmat").read_bytes())
                for (i, sa), (j, sb) in zip(dataset._reconstruct(a, ma, ids, reference=ra),
                        dataset._reconstruct(b, mb, list(range(1, 1001)), reference=rb), strict=True):
                    self.assertEqual(i, ids[j - 1])
                    ncrystal_mf7._prepare_ncmat(sa, pa, ta, root / "a.ncmat")
                    ncrystal_mf7._prepare_ncmat(sb, pb, tb, root / "b.ncmat")
                    self.assertEqual((root / "a.ncmat").read_bytes(), (root / "b.ncmat").read_bytes())
                # Seeded fallback native properties must agree from the subset.
                replay = portable._evaluate_selected(b, mb, [*range(1001)], 293.6)
                np.testing.assert_array_equal(b.root.thermodynamics.native_values[:], replay)
            with ZipFile(root / "ensemble.zip", "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                archive.write(target, "ensemble.h5")
                print("Portable HDF5 bytes:", target.stat().st_size,
                      "compressed bytes:", archive.getinfo("ensemble.h5").compress_size, flush=True)
