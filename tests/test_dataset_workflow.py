"""Workflow tests only: synthetic spectra and fake acceptance calculations.

No test here claims to exercise actual TARA, NJOY or NCrystal.
"""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tables

import create_dataset as entry
import dataset_parameters as config
from dataset_generation import tara_backend
from dataset_generation.manifest import write_manifest
from dataset_generation.publication import publish_all
from dataset_generation.reconstruction import write_parameters, extract_parameters
from dataset_generation.validation import check_endf, validate_all


BASE = dict(material_state="solid", atom_label="C", nuclear_data_library="fixture-library")


def make_file(path, engines, schema=6):
    """Minimal real HDF5 fixture matching the compact storage contract."""
    with tables.open_file(path, "w") as info:
        info.root._v_attrs.dataset_id = "test-id"
        info.root._v_attrs.schema_version = schema
        source_formats = {"njoy": ".leapr", "ncrystal": ".ncmat"}
        sources = {source_formats[e]: {"filename": "fixture" + source_formats[e],
                    "sha256": "0" * 64, "nuclear_data_library": "fixture-library"} for e in engines}
        info.root._v_attrs.metadata_json = json.dumps(dict(
            material=path.stem, n_samples=2, reference_format=next(iter(sources))[1:],
            sources=sources, state="solid", atom_label="C", temperature_k=293.6,
            nuclear_data_library="fixture-library", auto_normalize_reference=True))
        reference = info.create_group("/", "reference")
        reference._v_attrs.sample_id = 0
        reference._v_attrs.original_starts_at_zero = True
        info.create_array(reference, "energy_ev", np.array([0., .01, .02]))
        info.create_array(reference, "density_per_ev", np.array([0., 100., 0.]))
        info.create_group("/", "samples")
        group = info.create_group("/samples", "case_000001")
        group._v_attrs.evaluation_mode = "stochastic"
        config = dict(n_samples=2, variable_coupling="independent", correlation_strategy="independent")
        for name in ("config_json", "generation_json"):
            info.create_array(group, name, np.frombuffer(json.dumps(config).encode(), dtype=np.uint8))
        block = info.create_group(group, "block_000000")
        block._v_attrs.n_domains = 1
        block._v_attrs.first_sample_id = 1
        block._v_attrs.stop_sample_id = 3
        info.create_array(block, "sample_id", np.array([1, 2], dtype=np.int64))
        info.create_array(block, "boundaries_ev", np.array([[0., .02]]))
        info.create_array(block, "spatial_multipliers", np.array([[.2], [-.3]]))
        info.create_array(block, "amplitude_multipliers", np.array([[.1], [.4]]))
        dtype = [(k, "i8") for k in ("case_id", "first_sample_id", "stop_sample_id", "n_samples")]
        info.create_table("/", "case_index", obj=np.array([(1, 1, 3, 2)], dtype=dtype))
        write_parameters(info, {engine: {"fixture": 1} for engine in engines})


def fake_spectrum(info, sample_id):
    """Test double for scientific replay; actual replay has separate tests."""
    return SimpleNamespace(energy_grid=np.array([0., .01, .02]),
                           density_values=np.array([0., 100., 0.]), original_starts_at_zero=True)


def fake_expected(*materials):
    return {material: {i: (np.array([0., .01, .02]), np.array([0., 100., 0.]))
                       for i in (1, 2)} for material in materials}


def fake_endf(workdir):
    """Synthetic record fixture, not a real nuclear-data evaluation."""
    file = workdir / "synthetic.endf"
    file.write_text("".join(" " * 66 + f"{125:4d}{7:2d}{mt:3d}{i:5d}\n"
                            for i, mt in enumerate((4, 4, 0), 1)), encoding="ascii")
    return file


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source_materials"
        self.output = self.root / "materials"
        self.source.mkdir()
        self.output.mkdir()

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
                            MATERIAL_PARAMETERS=parameters), \
             patch.object(entry, "require_backend"), \
             patch.object(sys, "argv", ["create_dataset.py", "--check-inputs"]), \
             redirect_stdout(output):
            entry.main()
        self.assertEqual(parameters, {"graphite": original})
        for name in ("beryllium", "water"):
            self.assertIn(f"Removed {name!r} from MATERIAL_PARAMETERS", output.getvalue())
        self.assertIn("Checked graphite:", output.getvalue())
        self.assertEqual(list(self.output.iterdir()), [])

    def test_explicit_selection_skips_pruned_entries_preserving_order(self):
        for name in ("graphite", "water"):
            (self.source / name).mkdir()
        parameters = {name: config.material_parameters(**BASE)
                      for name in ("graphite", "water", "missing")}
        with patch.multiple(config, SOURCE_MATERIALS_ROOT=self.source,
                            SELECTED_MATERIALS=("water", "missing", "graphite"),
                            MATERIAL_PARAMETERS=parameters), redirect_stdout(StringIO()):
            self.assertEqual(entry._selected_materials(), ("water", "graphite"))
        self.assertNotIn("missing", parameters)

    def test_empty_selection_after_pruning_is_error(self):
        parameters = {"missing": config.material_parameters(**BASE)}
        with patch.multiple(config, SOURCE_MATERIALS_ROOT=self.source,
                            SELECTED_MATERIALS="missing", MATERIAL_PARAMETERS=parameters), \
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
                                    SELECTED_MATERIALS=None, MATERIAL_PARAMETERS=parameters):
                    with self.assertRaises(ValueError):
                        entry._selected_materials()
                self.assertEqual(parameters, before)

    def test_manifest_only_does_not_prune_configurations(self):
        self.source.rmdir()
        parameters = {"missing": config.material_parameters(**BASE)}
        with patch.multiple(config, SOURCE_MATERIALS_ROOT=self.source,
                            MATERIALS_ROOT=self.output, MATERIAL_PARAMETERS=parameters), \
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
                "graphite": config.material_parameters(**BASE)}):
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

    def test_main_ambiguous_reference_raises_value_error(self):
        folder = self.source / "graphite"
        folder.mkdir()
        for suffix in ("leapr", "ncmat"):
            (folder / f"sample.{suffix}").write_text("fixture")
        with patch.object(config, "SOURCE_MATERIALS_ROOT", self.source), \
                patch.object(config, "MATERIALS_ROOT", self.output), \
                patch.object(config, "SELECTED_MATERIALS", None), \
                patch.object(config, "MATERIAL_PARAMETERS", {
                    "graphite": config.material_parameters(**BASE)}), \
                patch.object(entry, "require_backend") as backend:
            for args in ([], ["--check-inputs"]):
                with self.subTest(args=args), patch.object(sys, "argv", ["create_dataset.py", *args]):
                    with self.assertRaisesRegex(ValueError, "Both LEAPR and NCMAT.*reference_format"):
                        entry.main()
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

    def test_acceptance_one_sample_per_engine_and_material(self):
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
        with patch("dataset_generation.validation._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "READY", True), patch.object(tara_backend, "generate_endf", side_effect=calculate):
            validate_all(self.output, ["graphite", "water"], 12, fake_expected("graphite", "water"))
            first = calls[:]
            self.assertEqual(len(first), 3)
            validate_all(self.output, ["graphite", "water"], 12, fake_expected("graphite", "water"))
            self.assertEqual(first, calls[3:])
        self.assertEqual(set(x.name for x in self.output.iterdir()), {"graphite.h5", "water.h5"})
        with tables.open_file(self.output / "graphite.h5") as info:
            self.assertNotIn("validation", info.root._v_children)
            self.assertNotIn("source", info.root._v_children)

    def test_acceptance_failure_checks_other_engines(self):
        make_file(self.output / "graphite.h5", ("njoy", "ncrystal"))
        def calculate(**kwargs):
            if kwargs["engine"] == "ncrystal":
                raise RuntimeError("synthetic calculation failure")
            return fake_endf(kwargs["workdir"])
        with patch("dataset_generation.validation._sample", side_effect=fake_spectrum), \
             patch.object(tara_backend, "READY", True), patch.object(tara_backend, "generate_endf", side_effect=calculate) as mock:
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                validate_all(self.output, ["graphite"], 12, fake_expected("graphite"))
            self.assertEqual(mock.call_count, 2)
        self.assertEqual(len(list(self.output.iterdir())), 1)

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
        for energy, density in expected["graphite"].values():
            density[1] += 1.
        with patch("dataset_generation.validation._sample", side_effect=fake_spectrum), \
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
        def generate(settings, material, templates, staging):
            events.append("sample " + material)
            make_file(staging, ("ncrystal",))
            return fake_expected(material)[material]
        def acceptance(staging, materials, *args):
            events.append("acceptance")
            self.assertEqual(events, ["sample graphite", "sample water", "acceptance"])
            self.assertTrue(all((staging / f"{m}.h5").exists() for m in materials))
            self.assertFalse((self.output / "water.h5").exists())
            raise RuntimeError("fixture acceptance failure")
        with patch.multiple(config, SOURCE_MATERIALS_ROOT=self.source, MATERIALS_ROOT=self.output,
                            SELECTED_MATERIALS=None, MATERIAL_PARAMETERS={m: config.material_parameters(**BASE) for m in ("graphite", "water")}), \
             patch.object(tara_backend, "READY", True), patch.object(tara_backend, "check_environment"), \
             patch.object(entry, "_generate_dataset", side_effect=generate), \
             patch.object(entry, "validate_all", side_effect=acceptance), patch.object(sys, "argv", ["create_dataset.py"]):
            with self.assertRaisesRegex(RuntimeError, "fixture acceptance failure"):
                entry.main()
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
