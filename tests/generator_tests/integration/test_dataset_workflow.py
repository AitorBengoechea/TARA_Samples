"""Workflow tests only: synthetic spectra and fake acceptance calculations.

No test here claims to exercise actual TARA, NJOY or NCrystal.
"""

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import tables

from dataset_generation import create_dataset as entry
from dataset_generation import dataset_parameters as config
from dataset_generation import sampling_parameters as sampling
from dataset_generation import __version__
from dataset_generation.backends import tara as tara_backend
from dataset_generation.persistence.manifest import write_manifest
from dataset_generation.persistence.publication import publish_all
from dataset_generation.persistence.reconstruction import write_parameters, extract_parameters
from dataset_generation.acceptance.scientific import acceptance_sample_id, check_endf, validate_all, validate_reference


from tests.generator_tests.fixtures.compact import make_file, fake_spectrum, fake_expected, fake_endf


BASE = dict(material_state="solid", atom_label="C", nuclear_data_library="fixture-library")


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source_materials"
        self.output = self.root / "materials"
        self.source.mkdir()
        self.output.mkdir()
        root_patch = patch.object(config, "DATASET_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def test_reference_validation_requires_unit_area_and_valid_grid(self):
        energy = np.array([0., .01, .03])
        density = np.array([0., 2. / .03, 0.])
        original = density.copy()
        self.assertAlmostEqual(validate_reference(energy, density), 1.)
        np.testing.assert_array_equal(density, original)
        for x, y in ((energy, density * .5), (energy, density * 2),
                     (energy, np.zeros(3)), (energy, -density),
                     (energy, [0., np.nan, 0.]), (energy, [0., np.inf, 0.]),
                     ([0., .01, np.inf], density), ([0., .01, .01], density),
                     ([0., .03, .01], density), (energy + .01, density),
                     (energy, density[:2]), ([0.], [1.]),
                     (energy.reshape(1, 3), density), (energy, density.astype(complex))):
            with self.subTest(energy=x, density=y), self.assertRaises(ValueError):
                validate_reference(x, y)
        self.assertAlmostEqual(validate_reference(energy, density * (1. + 5e-13)), 1.)
        with self.assertRaisesRegex(ValueError, "unit integrated area"):
            validate_reference(energy, density * (1. + 5e-12))

    def test_invalid_reference_blocks_preflight_and_sampling_for_all_materials(self):
        for material in ("graphite", "water"):
            folder = self.source / material
            folder.mkdir()
            (folder / "sample.ncmat").write_text("fixture")
        def load(settings, path):
            spectrum = fake_spectrum(None, 0)
            if path.parent.name == "water":
                spectrum.density_values *= .5
            return spectrum, None, None
        for args in (["--check-inputs"], []):
            loader = Mock(side_effect=load)
            preparation = {
                "dataset_generation.backends.reference": SimpleNamespace(load_reference=loader),
                "dataset_generation.analysis.reference_calculation": SimpleNamespace(
                    resolve_reference_mass=Mock(return_value=(12., "test"))),
                "dataset_generation.sampling_engine.cases": SimpleNamespace(
                    sampling_cases=Mock(return_value=()), check_batch_matrix_limit=Mock()),
            }
            with self.subTest(args=args), \
                 patch.multiple(config, SOURCE_MATERIALS_ROOT=self.source,
                                MATERIALS_ROOT=self.output, SELECTED_MATERIALS=("graphite", "water"),
                                MATERIAL_PARAMETERS={m: config.material_parameters(**BASE) for m in ("graphite", "water")}, create=True), \
                 patch.object(entry, "require_backend"), \
                 patch.dict(sys.modules, preparation), \
                 patch.object(entry, "extract_parameters", return_value={"ncrystal": {}}), \
                 patch.object(entry, "_generate_dataset") as generate, \
                 patch.object(sys, "argv", ["create_dataset.py", *args]), redirect_stderr(StringIO()) as errors:
                with self.assertRaises(SystemExit) as failure:
                    entry.main()
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("water/sample.ncmat", errors.getvalue())
                self.assertIn("unit integrated area", errors.getvalue())
                self.assertEqual([call.args[1].parent.name for call in loader.call_args_list], ["graphite", "water"])
                generate.assert_not_called()
            self.assertEqual(list(self.output.iterdir()), [])
            reports = self.root / "performance_report"
            if args:
                self.assertFalse(reports.exists())
            else:
                graphite = (reports / "graphite.txt").read_text()
                water = (reports / "water.txt").read_text()
                self.assertIn("Material status: GENERATION NOT STARTED", graphite)
                self.assertIn("Material status: FAILED", water)
                self.assertIn("unit integrated area", water)
                self.assertIn("Run status: PUBLICATION NOT CONFIRMED", graphite)

    def test_reference_endf_uses_stored_arrays_and_failure_blocks_acceptance(self):
        path = self.output / "graphite.h5"
        make_file(path, ("njoy", "ncrystal"))
        expected = fake_expected("graphite")
        reference_density = np.array([50., 50., 50.])
        with tables.open_file(path, "a") as info:
            info.root.reference.density_per_ev[:] = reference_density
            info.root.reference._v_attrs.original_starts_at_zero = False
        expected["graphite"][0] = (np.array([0., .01, .02]), reference_density.copy(), False)
        calls = []
        def calculate(**kw):
            calls.append((kw["engine"], kw["density_per_ev"].copy(), kw["original_starts_at_zero"]))
            if kw["engine"] == "njoy" and not kw["original_starts_at_zero"]:
                raise RuntimeError("reference engine failure")
            return fake_endf(kw["workdir"])
        report_dir = self.root / "reports"
        with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "generate_endf", side_effect=calculate):
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                validate_all(self.output, ["graphite"], 12, expected, report_dir=report_dir)
        self.assertEqual([(engine, origin) for engine, _, origin in calls],
                         [("ncrystal", False), ("ncrystal", True), ("njoy", False), ("njoy", True)])
        for _, density, origin in calls:
            np.testing.assert_array_equal(density, [0., 100., 0.] if origin else reference_density)
        report = (report_dir / "graphite.txt").read_text()
        self.assertIn("njoy | sample_id=0 | FAILED: reference engine failure", report)
        self.assertIn("3/4 engine checks passed", report)
        self.assertIn("Overall acceptance: FAILED", report)

    def test_material_sampling_overrides_and_default_isolation(self):
        overrides = {"max_energy_shift_mev": 2.0, "grid_partition_method": "manual",
                     "manual_energy_ranges": [(0., .01), (.02, .03)]}
        material = config.material_parameters(**BASE, sampling_overrides=overrides,
            sampling_basis="experimental_information", scientific_justification="fixture evidence")
        overrides["manual_energy_ranges"].append((.04, .05))
        params = {"graphite": config.material_parameters(**BASE), "other": material}
        templates = {".ncmat": Path("fixture.ncmat")}
        with patch.object(config, "MATERIAL_PARAMETERS", params, create=True), \
             patch.object(sampling, "MAX_ENERGY_SHIFT_MEV", 5.0), \
             patch.object(sampling, "MAX_AMPLITUDE_SHIFT_PCT", 5.0), \
             patch.object(sampling, "GRID_PARTITION_METHOD", "automatic"), \
             patch.object(sampling, "MANUAL_ENERGY_RANGES", None):
            specific = entry._settings("other", templates)
            default = entry._settings("graphite", templates)
            entry._validate_run_options(specific)
            entry._validate_run_options(default)
            self.assertEqual(default.sampling_configuration, {"type": "default", "basis": "graphite",
                "scientific_justification": None, "overrides": {}})
            self.assertEqual((default.max_energy_shift_mev, default.max_amplitude_shift_pct), (5., 5.))
            self.assertEqual((specific.max_energy_shift_mev, specific.max_amplitude_shift_pct), (2., 5.))
            self.assertEqual(specific.manual_energy_ranges, [(0., .01), (.02, .03)])
            self.assertEqual(specific.n_samples, default.n_samples)
            self.assertEqual(specific.sampling_configuration, {"type": "material_specific",
                "basis": "experimental_information", "scientific_justification": "fixture evidence",
                "overrides": {"max_energy_shift_mev": 2., "grid_partition_method": "manual",
                              "manual_energy_ranges": [[0., .01], [.02, .03]]}})
            specific.manual_energy_ranges.append((.04, .05))
            self.assertEqual(len(specific.sampling_configuration["overrides"]["manual_energy_ranges"]), 2)
            self.assertEqual(entry._settings("other", templates).manual_energy_ranges, [(0., .01), (.02, .03)])

    def test_invalid_material_sampling_overrides(self):
        for overrides in ({"n_samples": 0}, {"n_samples": True}, {"freeze_origin": [True, True]}, {"random_seed": 42}, {"max_energy_shift_mev": -1},
                          {"max_amplitude_shift_pct": float("nan")}, {"max_energy_shift_mev": True},
                          {"grid_partition_method": "unknown"}, {"manual_energy_ranges": [(0., .02), (.01, .03)]},
                          {"manual_energy_ranges": []}, {"automatic_partition_prominence_pct": 101}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                config.material_parameters(**BASE, sampling_overrides=overrides)
        for overrides in ({"grid_partition_method": "manual"},
                          {"grid_partition_method": "automatic", "manual_energy_ranges": [(0., .01)]},
                          {"max_energy_shift_mev": 0, "max_amplitude_shift_pct": 0}):
            material = config.material_parameters(**BASE, sampling_overrides=overrides)
            with self.subTest(overrides=overrides), patch.object(config, "MATERIAL_PARAMETERS", {"fixture": material}, create=True), \
                 patch.object(sampling, "MANUAL_ENERGY_RANGES", None):
                with self.assertRaises(ValueError):
                    entry._validate_run_options(entry._settings("fixture", {".ncmat": Path("fixture.ncmat")}))

    def test_manifest_sampling_configuration_comes_from_hdf5(self):
        path = self.output / "graphite.h5"
        make_file(path, ("ncrystal",))
        self.assertNotIn("sampling_configuration", json.loads(write_manifest(self.output).read_text())["materials"][0])
        provenance = {"type": "material_specific", "basis": "fixture evidence",
                      "scientific_justification": None, "overrides": {"max_energy_shift_mev": 2.}}
        with tables.open_file(path, "a") as info:
            meta = json.loads(info.root._v_attrs.metadata_json)
            meta["sampling_configuration"] = provenance
            info.root._v_attrs.metadata_json = json.dumps(meta)
        with patch.object(config, "MATERIAL_PARAMETERS", {}, create=True), patch.object(sampling, "MAX_ENERGY_SHIFT_MEV", 99.):
            result = json.loads(write_manifest(self.output).read_text())["materials"][0]
        self.assertEqual(result["sampling_configuration"], provenance)

    def test_random_seed_configuration_and_per_material_entropy(self):
        parameters = {name: config.material_parameters(**BASE)
                      for name in ("graphite", "beryllium")}
        templates = {".ncmat": Path("fixture.ncmat")}
        with patch.object(config, "MATERIAL_PARAMETERS", parameters, create=True), \
             patch.object(sampling, "RANDOM_SEED", None), \
             patch.object(entry.secrets, "randbits", side_effect=[11, 22, 33]) as entropy:
            first = entry._settings("graphite", templates)
            second = entry._settings("beryllium", templates)
            repeated = entry._settings("graphite", templates)
            self.assertEqual((first.random_seed, second.random_seed, repeated.random_seed), (11, 22, 33))
            self.assertEqual([call.args for call in entropy.call_args_list], [(32,), (32,), (32,)])
        with patch.object(config, "MATERIAL_PARAMETERS", parameters, create=True), \
             patch.object(entry.secrets, "randbits") as entropy:
            for seed in (0, 42, 2**32 - 1):
                with self.subTest(seed=seed), patch.object(sampling, "RANDOM_SEED", seed):
                    for material in parameters:
                        self.assertEqual(entry._settings(material, templates).random_seed, seed)
            for seed in (-1, 2**32, True, 1.0, "42", float("nan")):
                with self.subTest(seed=seed), patch.object(sampling, "RANDOM_SEED", seed):
                    with self.assertRaisesRegex(ValueError, "RANDOM_SEED"):
                        entry._settings("graphite", templates)
            entropy.assert_not_called()

    def test_acceptance_uses_each_material_effective_seed(self):
        seeds = {"graphite": 11, "beryllium": 22}
        for material, seed in seeds.items():
            path = self.output / f"{material}.h5"
            make_file(path, ("ncrystal",), n_samples=5)
            with tables.open_file(path, "a") as info:
                metadata = json.loads(info.root._v_attrs.metadata_json)
                metadata["random_seed"] = seed
                info.root._v_attrs.metadata_json = json.dumps(metadata)
        expected = fake_expected(*seeds, n_samples=5)
        with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])), \
             patch("dataset_generation.acceptance.scientific.acceptance_sample_id", wraps=acceptance_sample_id) as select:
            validate_all(self.output, list(reversed(seeds)), seeds, expected)
            self.assertEqual([call.args for call in select.call_args_list],
                             [(22, "beryllium", "ncrystal", 5), (11, "graphite", "ncrystal", 5)])
            select.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                validate_all(self.output, ["graphite"], {"graphite": 99}, expected)
            select.assert_not_called()

    def test_missing_configurations_pruned_during_preflight(self):
        folder = self.source / "graphite"
        folder.mkdir()
        (folder / "sample.ncmat").write_text("fixture")
        (self.source / "water").write_text("not a directory")
        parameters = {name: config.material_parameters(**BASE)
                      for name in ("graphite", "water", "beryllium")}
        original = parameters["graphite"].copy()
        output = StringIO()
        with patch.multiple(config, SOURCE_MATERIALS_ROOT=self.source,
                            MATERIALS_ROOT=self.output, SELECTED_MATERIALS=None,
                            MATERIAL_PARAMETERS=parameters, create=True), \
             patch.object(entry, "require_backend"), \
             patch.object(entry, "_load_validated_reference"), \
             patch.object(sys, "argv", ["create_dataset.py", "--check-inputs"]), \
             redirect_stdout(output):
            entry.main()
        self.assertEqual(parameters, {"graphite": original})
        for name in ("beryllium", "water"):
            self.assertIn(f"Removed {name!r} from MATERIAL_PARAMETERS", output.getvalue())
        self.assertIn("Checked graphite:", output.getvalue())
        self.assertEqual(list(self.output.iterdir()), [])

    def test_check_inputs_without_output_directory(self):
        self.output.rmdir()
        folder = self.source / "graphite"
        folder.mkdir()
        (folder / "sample.ncmat").write_text("fixture")
        with patch.multiple(config, SOURCE_MATERIALS_ROOT=self.source,
                            MATERIALS_ROOT=self.output, SELECTED_MATERIALS=None,
                            MATERIAL_PARAMETERS={"graphite": config.material_parameters(**BASE)}, create=True), \
             patch.object(entry, "require_backend") as backend, \
             patch.object(entry, "_load_validated_reference") as reference, \
             patch.object(sys, "argv", ["create_dataset.py", "--check-inputs"]):
            entry.main()
        reference.assert_called_once()
        self.assertEqual(reference.call_args.args[1], folder / "sample.ncmat")
        backend.return_value.check_generation_api.assert_called_once_with()
        backend.return_value.check_sampling_configuration.assert_called_once()
        backend.return_value.check_environment.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / "performance_report").exists())

    def test_generation_creates_missing_output_directory(self):
        self.output.rmdir()
        folder = self.source / "graphite"
        folder.mkdir()
        (folder / "sample.ncmat").write_text("fixture")

        shared = {"generator_version": __version__}
        collect_software = Mock(return_value=shared)

        effective_seeds = {}

        def generate(settings, material, templates, staging, *, software):
            effective_seeds[material] = settings.random_seed
            self.assertIs(software, shared)
            self.assertTrue(self.output.is_dir())
            self.assertEqual(staging.parent.parent, self.output)
            make_file(staging, ("ncrystal",))
            return fake_expected(material)[material]

        with patch.multiple(config, DATASET_ROOT=self.root, SOURCE_MATERIALS_ROOT=self.source,
                            MATERIALS_ROOT=self.output, SELECTED_MATERIALS=None,
                            MATERIAL_PARAMETERS={"graphite": config.material_parameters(**BASE)}, create=True), \
             patch.object(entry, "require_backend") as backend, \
             patch.dict(sys.modules, {"dataset_generation.reporting.provenance":
                                      SimpleNamespace(software_metadata=collect_software)}), \
             patch.object(entry, "_check_generation_readiness"), \
             patch.object(entry, "_generate_dataset", side_effect=generate), \
             patch.object(entry, "validate_all") as acceptance, \
             patch.object(sys, "argv", ["create_dataset.py"]):
            backend.return_value.check_environment.side_effect = RuntimeError("fixture preflight failure")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                entry.main()
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(self.output.exists())
            acceptance.assert_not_called()
            collect_software.assert_not_called()
            report_path = self.root / "performance_report" / "graphite.txt"
            failed_report = report_path.read_text()
            self.assertIn("fixture preflight failure", failed_report)
            self.assertIn("PUBLICATION NOT CONFIRMED", failed_report)
            backend.return_value.check_environment.side_effect = None
            entry.main()
            report = report_path.read_text()
            self.assertIn("Run status: PUBLISHED", report)
            self.assertNotIn("fixture preflight failure", report)
            self.assertIn("Completed staged HDF5 size (bytes): ", report)
            self.assertIn("run_total | ", report)
            summary_path = report_path.parent / "summary.csv"
            summary = summary_path.read_bytes()
            self.assertIn(b"PUBLISHED", summary)
            with patch.object(sys, "argv", ["create_dataset.py", "--manifest-only"]):
                entry.main()
            self.assertEqual(report_path.read_text(), report)
            self.assertEqual(summary_path.read_bytes(), summary)
            acceptance.assert_called_once()
            self.assertEqual(acceptance.call_args.args[2], effective_seeds)
            collect_software.assert_called_once_with()
        self.assertEqual({path.name for path in self.output.iterdir()}, {"graphite.h5", "manifest.json"})
        self.assertEqual(json.loads((self.output / "manifest.json").read_text())["materials"][0]["material_id"],
                         "graphite")

    def test_invalid_output_root_is_rejected(self):
        self.output.rmdir()
        target = self.root / "target"
        target.mkdir()
        for kind in ("file", "directory link", "dangling link"):
            if kind == "file":
                self.output.write_text("untouched")
            else:
                self.output.symlink_to(target if kind == "directory link" else self.root / "absent",
                                       target_is_directory=True)
            for args in ([], ["--check-inputs"], ["--manifest-only"]):
                with self.subTest(kind=kind, args=args), \
                     patch.object(config, "MATERIALS_ROOT", self.output), \
                     patch.object(entry, "require_backend") as backend, \
                     patch.object(sys, "argv", ["create_dataset.py", *args]), \
                     redirect_stderr(StringIO()) as errors:
                    if args == ["--manifest-only"]:
                        with self.assertRaises(ValueError):
                            entry.main()
                    else:
                        with self.assertRaises(SystemExit) as failure:
                            entry.main()
                        self.assertEqual(failure.exception.code, 2)
                        self.assertIn("Expected a regular output root", errors.getvalue())
                    backend.assert_not_called()
            if kind == "file":
                self.assertEqual(self.output.read_text(), "untouched")
            else:
                self.assertTrue(self.output.is_symlink())
            self.output.unlink()
        self.assertEqual(list(target.iterdir()), [])

    def test_explicit_selection_skips_pruned_entries_preserving_order(self):
        for name in ("graphite", "water"):
            (self.source / name).mkdir()
        parameters = {name: config.material_parameters(**BASE)
                      for name in ("graphite", "water", "missing")}
        with patch.multiple(config, SOURCE_MATERIALS_ROOT=self.source,
                            SELECTED_MATERIALS=("water", "missing", "graphite"),
                            MATERIAL_PARAMETERS=parameters, create=True), redirect_stdout(StringIO()):
            self.assertEqual(entry._selected_materials(), ("water", "graphite"))
        self.assertNotIn("missing", parameters)

    def test_empty_selection_after_pruning_is_error(self):
        parameters = {"missing": config.material_parameters(**BASE)}
        with patch.multiple(config, SOURCE_MATERIALS_ROOT=self.source,
                            SELECTED_MATERIALS="missing", MATERIAL_PARAMETERS=parameters, create=True), \
             redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, "No material directories selected"):
                entry._selected_materials()
        self.assertEqual(parameters, {})

    def test_invalid_source_root_or_unsafe_key_never_prunes(self):
        for root, name in ((self.root / "absent", "missing"),
                           (self.source, "../escape")):
            with self.subTest(root=root, name=name):
                parameters = {"missing": config.material_parameters(**BASE),
                              name: config.material_parameters(**BASE)}
                before = parameters.copy()
                with patch.multiple(config, SOURCE_MATERIALS_ROOT=root,
                                    SELECTED_MATERIALS=None, MATERIAL_PARAMETERS=parameters, create=True):
                    with self.assertRaises(ValueError):
                        entry._selected_materials()
                self.assertEqual(parameters, before)

    def test_manifest_only_does_not_prune_configurations(self):
        self.source.rmdir()
        parameters = {"missing": config.material_parameters(**BASE)}
        with patch.multiple(config, SOURCE_MATERIALS_ROOT=self.source,
                            MATERIALS_ROOT=self.output, MATERIAL_PARAMETERS=parameters, create=True), \
             patch.object(sys, "argv", ["create_dataset.py", "--manifest-only"]), \
             redirect_stdout(StringIO()):
            entry.main()
        self.assertIn("missing", parameters)
        self.assertTrue((self.output / "manifest.json").exists())

    def test_reference_selection(self):
        folder = self.source / "graphite"
        folder.mkdir()
        (folder / "sample.leapr").write_text("fixture")
        with patch.object(config, "SOURCE_MATERIALS_ROOT", self.source), patch.object(config, "MATERIAL_PARAMETERS", {
                "graphite": config.material_parameters(**BASE)}, create=True):
            self.assertEqual(entry._settings("graphite", entry._material_templates("graphite")).reference_format, "leapr")
            (folder / "sample.ncmat").write_text("fixture")
            with self.assertRaisesRegex(ValueError, "Both LEAPR and NCMAT"):
                entry._settings("graphite", entry._material_templates("graphite"))
            config.MATERIAL_PARAMETERS["graphite"] = config.material_parameters(**BASE, reference_format="ncmat",
                source_libraries={"leapr": "other-library"})
            settings = entry._settings("graphite", entry._material_templates("graphite"))
            self.assertEqual(settings.reference_format, "ncmat")
            self.assertEqual(settings.source_libraries["leapr"], "other-library")
            (folder / "sample.ncmat").unlink()
            with self.assertRaisesRegex(ValueError, "not available"):
                entry._settings("graphite", entry._material_templates("graphite"))
            (folder / "sample.leapr").unlink()
            (folder / "sample.ncmat").write_text("fixture")
            config.MATERIAL_PARAMETERS["graphite"] = config.material_parameters(**BASE)
            self.assertEqual(entry._settings("graphite", entry._material_templates("graphite")).reference_format, "ncmat")
            (folder / "duplicate.ncmat").write_text("fixture")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                entry._material_templates("graphite")
            (folder / "duplicate.ncmat").unlink()
            (folder / "sample.ncmat").unlink()
            with self.assertRaisesRegex(ValueError, "must contain"):
                entry._material_templates("graphite")

    def test_main_ambiguous_reference_reports_cli_error(self):
        """Report ambiguous input selection before checking the native backend."""
        folder = self.source / "graphite"
        folder.mkdir()
        for suffix in ("leapr", "ncmat"):
            (folder / f"sample.{suffix}").write_text("fixture")
        with patch.object(config, "SOURCE_MATERIALS_ROOT", self.source), \
                patch.object(config, "MATERIALS_ROOT", self.output), \
                patch.object(config, "SELECTED_MATERIALS", None), \
                patch.object(config, "MATERIAL_PARAMETERS", {
                    "graphite": config.material_parameters(**BASE)}, create=True), \
                patch.object(entry, "require_backend") as backend:
            for args in ([], ["--check-inputs"]):
                with self.subTest(args=args), patch.object(sys, "argv", ["create_dataset.py", *args]), \
                     redirect_stderr(StringIO()) as errors:
                    with self.assertRaises(SystemExit) as failure:
                        entry.main()
                    self.assertEqual(failure.exception.code, 2)
                    self.assertRegex(errors.getvalue(), "Both LEAPR and NCMAT.*reference_format")
            backend.assert_not_called()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_backend_fails_closed(self):
        with patch.object(tara_backend, "READY", False):
            with self.assertRaisesRegex(RuntimeError, "not integrated"):
                extract_parameters(None, {".leapr": Path("fake.leapr")})
        with patch.object(tara_backend, "READY", True), patch.object(tara_backend, "extract_parameters", return_value={"njoy": {"x": 1}}):
            with self.assertRaisesRegex(ValueError, "Missing native"):
                extract_parameters(None, {".leapr": Path("fake.leapr"), ".ncmat": Path("fake.ncmat")})

    def test_manifest_independent_of_sources(self):
        make_file(self.output / "graphite.h5", ("njoy", "ncrystal"))
        make_file(self.output / "legacy.h5", ("njoy",), schema=5)
        (self.output / "old_material").mkdir()
        (self.output / "old_material" / "samples.h5").write_text("legacy untouched")
        make_file(self.output / ".staged.h5", ("ncrystal",))
        self.source.rmdir()
        result = write_manifest(self.output)
        data = {x["material_id"]: x for x in json.loads(result.read_text())["materials"]}
        self.assertEqual(set(data), {"graphite"})
        self.assertEqual(data["graphite"]["n_samples"], 2)
        self.assertEqual(data["graphite"]["available_engines"], ["ncrystal", "njoy"])
        self.assertTrue((self.output / "legacy.h5").exists())
        self.assertEqual((self.output / "old_material" / "samples.h5").read_text(), "legacy untouched")
        self.assertNotIn("engine", data["graphite"])
        self.assertNotIn("version", data["graphite"])

    def test_solid_and_future_liquid_configuration(self):
        solid = config.material_parameters(**BASE)
        self.assertIsNone(solid["temperature_k"])
        self.assertIsNone(solid["reference_temperature_k"])
        for value in (0., -1., float("nan"), float("inf"), True, 293.6):
            with self.subTest(value=value), self.assertRaises(ValueError):
                config.material_parameters(**BASE, temperature_k=value)
        liquid = {**BASE, "material_state": "liquid"}
        with self.assertRaisesRegex(ValueError, "Liquid sampling requires"):
            config.material_parameters(**liquid)
        options = config.material_parameters(**liquid, temperature_k=300.)
        self.assertEqual(options["temperature_k"], 300.)
        with patch.object(config, "MATERIAL_PARAMETERS", {"water": options}, create=True):
            settings = entry._settings("water", {".leapr": Path("water.leapr")})
            with self.assertRaisesRegex(ValueError, "restricted to solid"):
                entry._validate_run_options(settings)
        options = config.material_parameters(**BASE, reference_temperature_k=400.)
        with patch.object(config, "MATERIAL_PARAMETERS", {"graphite": options}, create=True):
            with self.assertRaisesRegex(ValueError, "requires a LEAPR source"):
                entry._settings("graphite", {".ncmat": Path("graphite.ncmat")})
            settings = entry._settings("graphite", {".leapr": Path("graphite.leapr")})
            self.assertEqual(settings.reference_temperature_k, 400.)
            entry._validate_run_options(settings)

    def test_fixed_solid_manifest_and_independent_acceptance_temperature(self):
        path = self.output / "graphite.h5"
        make_file(path, ("njoy", "ncrystal"))
        with tables.open_file(path, "a") as info:
            meta = json.loads(info.root._v_attrs.metadata_json)
            del meta["temperature_k"]
            meta["temperature_model"] = "fixed_vdos"
            info.root._v_attrs.metadata_json = json.dumps(meta)
        entry_data = json.loads(write_manifest(self.output).read_text())["materials"][0]
        self.assertNotIn("sampling_temperature_k", entry_data)
        self.assertEqual(entry_data["temperature_model"], "fixed_vdos")
        calls = []
        def calculate(**kw):
            calls.append((kw["engine"], tuple(kw["energy_ev"]), tuple(kw["density_per_ev"]),
                          kw["temperature_k"]))
            return fake_endf(kw["workdir"])
        with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "generate_endf", side_effect=calculate):
            for temperature in (100., 850.):
                validate_all(self.output, ["graphite"], 12, fake_expected("graphite"),
                             validation_temperature_k=temperature,
                             report_dir=self.root / "reports")
        self.assertEqual([x[:-1] for x in calls[:4]], [x[:-1] for x in calls[4:]])
        self.assertEqual([x[-1] for x in calls], [100.] * 4 + [850.] * 4)
        self.assertIn("calculation temperature=850.0 K", (self.root / "reports/graphite.txt").read_text())
        with tables.open_file(path) as info:
            self.assertNotIn("temperature_k", json.loads(info.root._v_attrs.metadata_json))

    def test_manifest_preserves_legacy_temperature_and_rejects_mixed_model(self):
        path = self.output / "graphite.h5"
        make_file(path, ("ncrystal",))
        old = json.loads(write_manifest(self.output).read_text())["materials"][0]
        self.assertEqual(old["sampling_temperature_k"], 293.6)
        with tables.open_file(path, "a") as info:
            meta = json.loads(info.root._v_attrs.metadata_json)
            meta["temperature_model"] = "fixed_vdos"
            info.root._v_attrs.metadata_json = json.dumps(meta)
        self.assertEqual(json.loads(write_manifest(self.output).read_text()), {"materials": []})

    def test_acceptance_reference_and_one_stochastic_sample_per_engine_and_material(self):
        make_file(self.output / "graphite.h5", ("njoy", "ncrystal"))
        make_file(self.output / "water.h5", ("ncrystal",))
        self.source.rmdir()
        calls = []
        def calculate(**kwargs):
            self.assertNotIn("source_path", kwargs)
            self.assertEqual(kwargs["parameters"], {"fixture": 1})
            self.assertIn(len(kwargs["energy_ev"]), (2, 3))
            self.assertEqual(len(kwargs["energy_ev"]), len(kwargs["density_per_ev"]))
            calls.append((kwargs["metadata"]["material"], kwargs["engine"], tuple(kwargs["density_per_ev"])))
            return fake_endf(kwargs["workdir"])
        with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "READY", True), patch.object(tara_backend, "generate_endf", side_effect=calculate):
            validate_all(self.output, ["graphite", "water"], 12, fake_expected("graphite", "water"))
            first = calls[:]
            self.assertEqual(len(first), 6)
            validate_all(self.output, ["graphite", "water"], 12, fake_expected("graphite", "water"))
            self.assertEqual(first, calls[6:])
        self.assertEqual(set(x.name for x in self.output.iterdir()), {"graphite.h5", "water.h5"})
        with tables.open_file(self.output / "graphite.h5") as info:
            self.assertNotIn("validation", info.root._v_children)
            self.assertNotIn("source", info.root._v_children)

    def test_acceptance_replays_every_case_and_preserves_engine_selection(self):
        engines = ("ncrystal", "njoy")
        make_file(self.output / "graphite.h5", engines, case_sizes=(3, 4, 5))
        engine_ids = [acceptance_sample_id(12, "graphite", engine, 12) for engine in engines]
        required_ids = {0, 1, 4, 8, *engine_ids}
        expected = fake_expected("graphite", n_samples=12)
        expected["graphite"] = {i: expected["graphite"][i] for i in required_ids}
        with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum) as replay, \
             patch.object(tara_backend, "READY", True), \
             patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])) as calculate:
            validate_all(self.output, ["graphite"], 12, expected)
            self.assertEqual([call.args[1] for call in replay.call_args_list], [1, 4, 8] + engine_ids)
            self.assertEqual([call.kwargs["engine"] for call in calculate.call_args_list], [engine for engine in engines for _ in range(2)])

    def test_acceptance_rejects_case_replay_mismatch_or_missing_original(self):
        make_file(self.output / "graphite.h5", ("ncrystal", "njoy"), case_sizes=(3, 4, 5))
        # Neither engine selects the first sample of the third case.
        for missing in (False, True):
            with self.subTest(missing_original=missing):
                expected = fake_expected("graphite", n_samples=12)
                if missing:
                    del expected["graphite"][8]
                else:
                    expected["graphite"][8][1][1] += 1.
                output = StringIO()
                with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
                     patch.object(tara_backend, "READY", True), \
                     patch.object(tara_backend, "generate_endf") as calculate, redirect_stdout(output):
                    with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                        validate_all(self.output, ["graphite"], 12, expected)
                    calculate.assert_not_called()
                self.assertIn("Case 3 | sample_id=8 | spectrum replay failed", output.getvalue())

    def test_acceptance_rejects_modified_reference(self):
        path = self.output / "graphite.h5"
        for name in ("energy_ev", "density_per_ev", "original_starts_at_zero"):
            with self.subTest(field=name):
                make_file(path, ("ncrystal",))
                with tables.open_file(path, "a") as info:
                    reference = info.root.reference
                    if name == "original_starts_at_zero":
                        reference._v_attrs.original_starts_at_zero = False
                    else:
                        array = reference._v_children[name]
                        # One ULP: structurally valid but not exactly preserved.
                        array[1] = np.nextafter(array[1], np.inf)
                self.assertEqual(len(json.loads(write_manifest(self.output).read_text())["materials"]), 1)
                output = StringIO()
                with patch("dataset_generation.acceptance.scientific._sample") as replay, \
                     patch.object(tara_backend, "READY", True), \
                     patch.object(tara_backend, "generate_endf") as calculate, redirect_stdout(output):
                    with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                        validate_all(self.output, ["graphite"], 12, fake_expected("graphite"))
                    replay.assert_not_called()
                    calculate.assert_not_called()
                self.assertIn(f"Reference sample_id=0: {name} differs from original", output.getvalue())

    def test_acceptance_requires_original_reference(self):
        make_file(self.output / "graphite.h5", ("ncrystal",))
        expected = fake_expected("graphite")
        del expected["graphite"][0]
        output = StringIO()
        with patch("dataset_generation.acceptance.scientific._sample") as replay, \
             patch.object(tara_backend, "READY", True), \
             patch.object(tara_backend, "generate_endf") as calculate, redirect_stdout(output):
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                validate_all(self.output, ["graphite"], 12, expected)
            replay.assert_not_called()
            calculate.assert_not_called()
        self.assertIn("Missing original reference comparison target", output.getvalue())

    def test_acceptance_checks_sample_ids_across_batches(self):
        make_file(self.output / "graphite.h5", ("ncrystal",), n_samples=5)
        with patch("dataset_generation.acceptance.integrity._SAMPLE_ID_BATCH_ROWS", 2), \
             patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "READY", True), \
             patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])) as mock:
            validate_all(self.output, ["graphite"], 12, fake_expected("graphite", n_samples=5))
            self.assertEqual(mock.call_count, 2)

    def test_acceptance_rejects_invalid_interior_sample_ids(self):
        path = self.output / "graphite.h5"
        for ids in ([1, 2, 2, 4, 5], [1, 2, 4, 3, 5], [1, 2, 0, 4, 5], [1, 2, 6, 4, 5]):
            with self.subTest(ids=ids):
                make_file(path, ("ncrystal",), n_samples=5)
                with tables.open_file(path, "a") as info:
                    info.root.samples.case_000001.block_000000.sample_id[:] = ids
                # The lightweight manifest still checks only the endpoints.
                manifest = json.loads(write_manifest(self.output).read_text())
                self.assertEqual(manifest["materials"][0]["n_samples"], 5)
                output = StringIO()
                with patch("dataset_generation.acceptance.integrity._SAMPLE_ID_BATCH_ROWS", 2), \
                     patch("dataset_generation.acceptance.scientific._sample") as replay, \
                     patch.object(tara_backend, "READY", True), \
                     patch.object(tara_backend, "generate_endf") as calculate, redirect_stdout(output):
                    with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                        validate_all(self.output, ["graphite"], 12, fake_expected("graphite", n_samples=5))
                    replay.assert_not_called()
                    calculate.assert_not_called()
                self.assertIn("row 2: expected 3, got", output.getvalue())

    def test_acceptance_checks_multipliers_across_batches(self):
        path = self.output / "graphite.h5"
        for coupling in ("independent", "coupled"):
            with self.subTest(coupling=coupling):
                make_file(path, ("ncrystal",), n_samples=5)
                with tables.open_file(path, "a") as info:
                    group = info.root.samples.case_000001
                    block = group.block_000000
                    block.spatial_multipliers[:, 0] = [-1., 0., 1., -.5, .5]
                    block.amplitude_multipliers[:, 0] = [1., 0., -1., .5, -.5]
                    # A shared multiplier column can represent multiple domains.
                    if coupling == "coupled":
                        for name in ("config_json", "generation_json"):
                            config = json.loads(group._v_children[name][:].tobytes())
                            config.update(variable_coupling="coupled", correlation_strategy="random_group")
                            info.remove_node(group, name)
                            info.create_array(group, name, np.frombuffer(json.dumps(config).encode(), dtype=np.uint8))
                        info.remove_node(block, "amplitude_multipliers")
                        info.remove_node(block, "boundaries_ev")
                        info.create_array(block, "boundaries_ev", np.array([[0., .01], [.01, .02]]))
                        block._v_attrs.n_domains = 2
                with patch("dataset_generation.acceptance.integrity._MULTIPLIER_BATCH_VALUES", 2), \
                     patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
                     patch.object(tara_backend, "READY", True), \
                     patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])) as mock:
                    validate_all(self.output, ["graphite"], 12, fake_expected("graphite", n_samples=5))
                    self.assertEqual(mock.call_count, 2)

    def test_acceptance_rejects_invalid_multipliers(self):
        path = self.output / "graphite.h5"
        for name in ("spatial_multipliers", "amplitude_multipliers"):
            for value in (np.nan, np.inf, -np.inf, -1.01, 1.01):
                with self.subTest(name=name, value=value):
                    make_file(path, ("ncrystal",), n_samples=5)
                    with tables.open_file(path, "a") as info:
                        block = info.root.samples.case_000001.block_000000
                        block._v_children[name][4, 0] = value
                    # The lightweight manifest still checks only the layout.
                    manifest = json.loads(write_manifest(self.output).read_text())
                    self.assertEqual(manifest["materials"][0]["n_samples"], 5)
                    output = StringIO()
                    with patch("dataset_generation.acceptance.integrity._MULTIPLIER_BATCH_VALUES", 2), \
                         patch("dataset_generation.acceptance.scientific._sample") as replay, \
                         patch.object(tara_backend, "READY", True), \
                         patch.object(tara_backend, "generate_endf") as calculate, redirect_stdout(output):
                        with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                            validate_all(self.output, ["graphite"], 12, fake_expected("graphite", n_samples=5))
                        replay.assert_not_called()
                        calculate.assert_not_called()
                    self.assertIn(f"{name} at row 4, column 0", output.getvalue())
                    self.assertIn("expected a finite value in [-1, 1]", output.getvalue())

    def test_acceptance_failure_checks_other_engines(self):
        make_file(self.output / "graphite.h5", ("njoy", "ncrystal"))
        def calculate(**kwargs):
            if kwargs["engine"] == "ncrystal":
                raise RuntimeError("synthetic calculation failure")
            return fake_endf(kwargs["workdir"])
        with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "READY", True), patch.object(tara_backend, "generate_endf", side_effect=calculate) as mock:
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                validate_all(self.output, ["graphite"], 12, fake_expected("graphite"))
            self.assertEqual(mock.call_count, 4)
        self.assertEqual(len(list(self.output.iterdir())), 1)

    def test_external_acceptance_report_success_and_overwrite_on_failure(self):
        path = self.output / "graphite.h5"
        report_dir = self.root / "validation_report"
        report = report_dir / "graphite.txt"
        engines = ("ncrystal", "njoy")
        make_file(path, engines, case_sizes=(2, 3))
        commit = "a" * 40
        with tables.open_file(path, "a") as info:
            metadata = json.loads(info.root._v_attrs.metadata_json)
            metadata.update(generator_version="0.5.0", generator_commit=commit)
            info.root._v_attrs.metadata_json = json.dumps(metadata)
        original = path.read_bytes()
        report_dir.mkdir()
        report.write_text("stale report", encoding="utf-8")
        expected = fake_expected("graphite", n_samples=5)
        with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "READY", True), \
             patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])) as calculate:
            validate_all(self.output, ["graphite"], 12, expected, report_dir=report_dir)
            text = report.read_text(encoding="utf-8")
            for message in ("Scientific acceptance report | ", "+00:00", f"Generator version: {__version__}",
                            f"generator_commit={commit}", "dataset_id=test-id", "reference preservation PASSED",
                            "5 IDs checked", "10 stored values checked", "case=1 | sample_id=1",
                            "case=2 | sample_id=3", "4/4 engine checks passed", "Overall acceptance: PASSED"):
                self.assertIn(message, text)
            for engine in engines:
                self.assertIn(f"{engine} | sample_id=0 | PASSED", text)
                sample_id = acceptance_sample_id(12, "graphite", engine, 5)
                self.assertIn(f"{engine} | sample_id={sample_id} | PASSED", text)
            self.assertNotIn("stale report", text)
            calculate.side_effect = RuntimeError("synthetic engine failure")
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                validate_all(self.output, ["graphite"], 12, expected, report_dir=report_dir)
        text = report.read_text(encoding="utf-8")
        self.assertIn("synthetic engine failure", text)
        self.assertIn("0/4 engine checks passed", text)
        self.assertIn("Overall acceptance: FAILED", text)
        self.assertNotIn("Overall acceptance: PASSED", text)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(self.output.iterdir()), [path])

    def test_external_acceptance_report_records_early_failures(self):
        path = self.output / "graphite.h5"
        report_dir = self.root / "validation_report"
        report = report_dir / "graphite.txt"
        make_file(path, ("ncrystal",))
        expected = fake_expected("graphite")
        del expected["graphite"][0]
        with patch.object(tara_backend, "READY", True), \
             patch.object(tara_backend, "generate_endf") as calculate:
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                validate_all(self.output, ["graphite"], 12, expected, report_dir=report_dir)
            calculate.assert_not_called()
        text = report.read_text(encoding="utf-8")
        self.assertIn("Missing original reference comparison target", text)
        self.assertIn("generator_commit=unknown", text)
        self.assertIn("Overall acceptance: FAILED", text)
        self.assertNotIn("reference preservation PASSED", text)
        with patch("dataset_generation.acceptance.scientific.require_backend", side_effect=RuntimeError("backend unavailable")):
            with self.assertRaisesRegex(RuntimeError, "backend unavailable"):
                validate_all(self.output, ["graphite"], 12, expected, report_dir=report_dir)
        text = report.read_text(encoding="utf-8")
        self.assertIn("Overall acceptance: FAILED", text)
        self.assertIn("backend unavailable", text)
        self.assertNotIn("Missing original reference", text)
        self.assertEqual(list(self.output.iterdir()), [path])

    def test_separate_material_reports_preserve_individual_results(self):
        for material in ("graphite", "water"):
            make_file(self.output / f"{material}.h5", ("ncrystal",))
        report_dir = self.root / "validation_report"
        report_dir.mkdir()
        previous = report_dir / "beryllium.txt"
        previous.write_text("previous acceptance", encoding="utf-8")
        expected = fake_expected("graphite", "water")
        del expected["water"][0]
        output = StringIO()
        with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "READY", True), \
             patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])), \
             redirect_stdout(output):
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                validate_all(self.output, ["graphite", "water"], 12, expected, report_dir=report_dir)
        graphite = (report_dir / "graphite.txt").read_text(encoding="utf-8")
        water = (report_dir / "water.txt").read_text(encoding="utf-8")
        self.assertIn("Material: graphite", graphite)
        self.assertIn("2/2 engine checks passed", graphite)
        self.assertIn("Overall acceptance: PASSED", graphite)
        self.assertNotIn("water |", graphite)
        self.assertIn("Material: water", water)
        self.assertIn("Missing original reference", water)
        self.assertIn("0/0 engine checks passed", water)
        self.assertIn("Overall acceptance: FAILED", water)
        self.assertNotIn("graphite |", water)
        self.assertEqual(previous.read_text(encoding="utf-8"), "previous acceptance")
        self.assertIn("Validation summary: 2/2 engine checks passed; 1 failure(s).", output.getvalue())
        self.assertEqual({p.name for p in self.output.iterdir()}, {"graphite.h5", "water.h5"})

    def test_endf_smoke_check(self):
        path = fake_endf(self.root)
        check_endf(path)
        path.write_text(path.read_text().splitlines()[0] + "\n")
        with self.assertRaises(ValueError):
            check_endf(path)
        path.write_text("not an endf file")
        with self.assertRaises(ValueError):
            check_endf(path)

    def test_replay_mismatch_blocks_endf(self):
        make_file(self.output / "graphite.h5", ("ncrystal",))
        expected = fake_expected("graphite")
        for sample_id, values in expected["graphite"].items():
            if sample_id != 0:
                values[1][1] += 1.
        with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "generate_endf") as mock:
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                validate_all(self.output, ["graphite"], 12, expected)
            mock.assert_not_called()

    def test_manifest_rejects_missing_independent_amplitude(self):
        path = self.output / "graphite.h5"
        make_file(path, ("ncrystal",))
        with tables.open_file(path, "a") as info:
            info.remove_node("/samples/case_000001/block_000000/amplitude_multipliers")
        self.assertEqual(json.loads(write_manifest(self.output).read_text()), {"materials": []})

    def test_publication_rollback(self):
        stage = self.output / ".stage"
        stage.mkdir()
        runs = []
        for material in ("graphite", "water"):
            destination = self.output / f"{material}.h5"
            if material == "graphite":
                destination.write_text("old")
            (stage / destination.name).write_text("new")
            runs.append((material, None, {}, destination))
        def fail():
            raise OSError("fixture manifest failure")
        with self.assertRaises(OSError):
            publish_all(runs, stage, fail)
        self.assertFalse((self.output / "water.h5").exists())
        self.assertEqual((self.output / "graphite.h5").read_text(), "old")

    def test_main_samples_all_before_acceptance_and_publishes_only_on_success(self):
        for material in ("graphite", "water"):
            folder = self.source / material
            folder.mkdir()
            (folder / "sample.ncmat").write_text("fixture")
        events = []
        shared = {"generator_version": __version__}
        collect_software = Mock(return_value=shared)

        def generate(settings, material, templates, staging, *, software):
            self.assertIs(software, shared)
            events.append("sample " + material)
            make_file(staging, ("ncrystal",))
            return fake_expected(material)[material]
        def acceptance(staging, materials, *args, report_dir, validation_temperature_k,
                       require_reference_thermodynamics, require_ensemble_thermodynamics,
                       require_ensemble_vdos, require_ensemble_xs):
            self.assertTrue(require_reference_thermodynamics)
            self.assertTrue(require_ensemble_thermodynamics)
            self.assertTrue(require_ensemble_vdos)
            self.assertTrue(require_ensemble_xs)
            self.assertEqual(validation_temperature_k, 293.6)
            self.assertEqual(report_dir, self.root / "validation_report")
            events.append("acceptance")
            self.assertEqual(events, ["sample graphite", "sample water", "acceptance"])
            self.assertTrue(all((staging / f"{m}.h5").exists() for m in materials))
            self.assertFalse((self.output / "water.h5").exists())
            raise RuntimeError("fixture acceptance failure")
        with patch.multiple(config, DATASET_ROOT=self.root, SOURCE_MATERIALS_ROOT=self.source, MATERIALS_ROOT=self.output,
                            SELECTED_MATERIALS=None, MATERIAL_PARAMETERS={m: config.material_parameters(**BASE) for m in ("graphite", "water")}, create=True), \
             patch.object(tara_backend, "READY", True), patch.object(tara_backend, "check_environment"), \
             patch.dict(sys.modules, {"dataset_generation.reporting.provenance":
                                      SimpleNamespace(software_metadata=collect_software)}), \
             patch.object(entry, "_check_generation_readiness"), \
             patch.object(entry, "_generate_dataset", side_effect=generate), \
             patch.object(entry, "validate_all", side_effect=acceptance), patch.object(sys, "argv", ["create_dataset.py"]):
            with self.assertRaisesRegex(RuntimeError, "fixture acceptance failure"):
                entry.main()
            collect_software.assert_called_once_with()
        self.assertEqual(list(self.output.iterdir()), [])
        for name in ("graphite", "water"):
            report = (self.root / "performance_report" / f"{name}.txt").read_text()
            self.assertIn("Run status: PUBLICATION NOT CONFIRMED", report)
            self.assertIn("fixture acceptance failure", report)
            self.assertIn("generation_total | ", report)
            self.assertIn("acceptance_all | ", report)


if __name__ == "__main__":
    unittest.main()
