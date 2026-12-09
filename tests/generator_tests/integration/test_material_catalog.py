"""Material-oriented configuration tests; no scientific engine needed."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

from dataset_generation import create_dataset as entry
from dataset_generation import dataset_parameters as config
from dataset_generation import sampling_parameters as sampling
from dataset_generation.workflow import material_catalog


class MaterialCatalogTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.graphite = self.add_material("graphite", "JEFF-4.0")
        self.beryllium = self.add_material("beryllium", "JEFF-4.0", "Be")
        patcher = patch.multiple(config, DATASET_ROOT=self.root / ".reports", SOURCE_MATERIALS_ROOT=self.root,
                                 MATERIAL_PARAMETERS={}, SELECTED_MATERIALS=None, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def add_material(self, name, library, atom="C"):
        directory = self.root / name
        directory.mkdir()
        (directory / "reference.ncmat").write_text("fixture")
        (directory / "material.toml").write_text(
            f'[material]\nmaterial_state = "solid"\natom_label = "{atom}"\n'
            f'nuclear_data_library = "{library}"\nreference_format = "ncmat"\n')
        return directory

    def test_select_names_and_order(self):
        self.assertEqual(entry._selected_materials(), ("beryllium", "graphite"))
        with patch.object(config, "SELECTED_MATERIALS", "graphite"):
            self.assertEqual(entry._selected_materials(), ("graphite",))
        with patch.object(config, "SELECTED_MATERIALS", ["graphite", "beryllium"]):
            self.assertEqual(entry._selected_materials(), ("graphite", "beryllium"))
        for selector in ("../graphite", "unknown", "JEFF-4.0/graphite", ["graphite", "graphite"]):
            with patch.object(config, "SELECTED_MATERIALS", selector), self.assertRaises(ValueError):
                entry._selected_materials()

    def test_independent_configuration_and_sources(self):
        path = self.graphite / "material.toml"
        path.write_text(path.read_text() + '''\n[sampling]
n_samples = 2000
max_energy_shift_mev = 3.0
freeze_origin = [true, false]
[sampling_provenance]
basis = "fixture evidence"
scientific_justification = "fixture rationale"
''')
        with patch.multiple(sampling, N_SAMPLES=100, MAX_ENERGY_SHIFT_MEV=5.0, FREEZE_ORIGIN=True):
            for directory in (self.graphite, self.beryllium):
                identifier = directory.name
                templates = entry._material_templates(identifier)
                self.assertEqual(templates, {".ncmat": directory / "reference.ncmat"})
                settings = entry._settings(identifier, templates)
                entry._validate_run_options(settings)
                self.assertEqual(settings.nuclear_data_library, "JEFF-4.0")
                if directory == self.graphite:
                    self.assertEqual((settings.n_samples, settings.max_energy_shift_mev, settings.freeze_origin),
                                     (2000, 3.0, (True, False)))
                    self.assertEqual(settings.sampling_configuration["overrides"]["freeze_origin"], [True, False])
                    self.assertEqual(settings.sampling_configuration["scientific_justification"], "fixture rationale")
                else:
                    self.assertEqual((settings.n_samples, settings.max_energy_shift_mev, settings.freeze_origin),
                                     (100, 5.0, True))
                    self.assertEqual(settings.sampling_configuration["type"], "default")

    def test_library_selection_independent_of_format_and_path(self):
        path = self.graphite / "material.toml"
        original = path.read_text()
        (self.graphite / "reference.leapr").write_text("fixture")
        templates = entry._material_templates("graphite")
        with self.assertRaisesRegex(ValueError, "Declare each non-reference source library"):
            entry._settings("graphite", templates)
        source_map = '\n[material.source_libraries]\nncmat = "JEFF-4.0"\nleapr = "ENDF/B-VIII"\n'
        path.write_text(original + source_map)
        jeff = entry._settings("graphite", templates)
        self.assertEqual((jeff.nuclear_data_library, jeff.reference_format), ("JEFF-4.0", "ncmat"))
        self.assertEqual(jeff.source_libraries, {"leapr": "ENDF/B-VIII", "ncmat": "JEFF-4.0"})
        path.write_text(original.replace('"JEFF-4.0"', '"ENDF/B-VIII"').replace('"ncmat"', '"leapr"') + source_map)
        endf = entry._settings("graphite", templates)
        self.assertEqual((endf.nuclear_data_library, endf.reference_format), ("ENDF/B-VIII", "leapr"))
        self.assertEqual(endf.source_libraries, jeff.source_libraries)
        path.write_text(original.replace('"ncmat"', '"leapr"') + source_map)
        with self.assertRaisesRegex(ValueError, "Reference library must match"):
            entry._settings("graphite", templates)

    def test_mixed_reference_libraries_rejected_before_backend(self):
        path = self.beryllium / "material.toml"
        path.write_text(path.read_text().replace("JEFF-4.0", "another-library"))
        output = self.root / ".output"
        for args in ([], ["--check-inputs"]):
            with patch.object(config, "MATERIALS_ROOT", output), \
                 patch.object(sys, "argv", ["create_dataset.py", *args]), \
                 patch.object(entry, "require_backend") as backend, \
                 redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as failure:
                entry.main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("one reference nuclear data library", errors.getvalue())
            backend.assert_not_called()
            self.assertFalse(output.exists())

    def test_invalid_configuration_rejected(self):
        path = self.graphite / "material.toml"
        original = path.read_text()
        templates = entry._material_templates("graphite")
        for text in (original + "\n[sampling]\nn_samples = 0\n",
                     original + "\n[sampling]\nrandom_seed = 42\n",
                     original + "\n[typo]\nvalue = 1\n", "not valid TOML"):
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, "Invalid material configuration"):
                entry._settings("graphite", templates)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "regular material configuration"):
            entry._settings("graphite", templates)
        path.symlink_to(self.beryllium / "material.toml")
        with self.assertRaisesRegex(ValueError, "regular material configuration"):
            entry._settings("graphite", templates)

    def test_unsafe_paths(self):
        link = self.root / "link"
        link.symlink_to(self.beryllium, target_is_directory=True)
        with self.assertRaises(ValueError):
            entry._selected_materials()
        link.unlink()
        for name in ("../graphite", "JEFF-4.0/graphite"):
            with self.assertRaises(ValueError):
                material_catalog.material_directory(self.root, name)

    def test_legacy_flat_configuration(self):
        (self.root / "legacy").mkdir()
        (self.root / "legacy" / "reference.ncmat").write_text("fixture")
        config.MATERIAL_PARAMETERS["legacy"] = config.material_parameters(
            material_state="solid", atom_label="C", nuclear_data_library="JEFF-4.0")
        with patch.object(config, "SELECTED_MATERIALS", ["legacy", "graphite"]):
            self.assertEqual(entry._selected_materials(), ("legacy", "graphite"))
            self.assertEqual(entry._settings("legacy", entry._material_templates("legacy")).nuclear_data_library,
                             "JEFF-4.0")

    def test_flat_publication_and_manifest(self):
        import json
        from types import SimpleNamespace
        import tables
        from tests.generator_tests.fixtures.compact import make_file, fake_expected

        output = self.root / ".output"
        identifiers = ("graphite", "beryllium")

        def generate(settings, identifier, templates, staging, *, software):
            make_file(staging, ("ncrystal",))
            with tables.open_file(staging, "a") as info:
                meta = json.loads(info.root._v_attrs.metadata_json)
                meta["nuclear_data_library"] = settings.nuclear_data_library
                meta["sources"][".ncmat"]["nuclear_data_library"] = settings.nuclear_data_library
                meta["sampling_configuration"] = settings.sampling_configuration
                info.root._v_attrs.metadata_json = json.dumps(meta)
            return fake_expected(identifier)[identifier]

        with patch.multiple(config, MATERIALS_ROOT=output, DATASET_ROOT=self.root,
                            SELECTED_MATERIALS=list(identifiers)), \
             patch.object(sys, "argv", ["create_dataset.py"]), \
             patch.object(entry, "require_backend"), \
             patch.object(entry, "_check_generation_readiness"), \
             patch.dict(sys.modules, {"dataset_generation.reporting.provenance":
                                      SimpleNamespace(software_metadata=lambda: {})}), \
             patch.object(entry, "_generate_dataset", side_effect=generate), \
             patch.object(entry, "validate_all") as validate, \
             patch.object(entry, "write_manifest", wraps=entry.write_manifest) as refresh:
            entry.main()
        self.assertEqual(validate.call_args.args[1], list(identifiers))
        refresh.assert_called_once_with(output, required_materials=identifiers)
        self.assertEqual({p.name for p in output.iterdir()},
                         {identifier + ".h5" for identifier in identifiers} | {"manifest.json"})
        entries = json.loads((output / "manifest.json").read_text())["materials"]
        self.assertEqual({e["material_id"]: e["nuclear_data_library"] for e in entries},
                         {identifier: "JEFF-4.0" for identifier in identifiers})

    @unittest.skipUnless(
        any((Path(__file__).resolve().parents[3] / "source_materials/graphite" / name).is_file()
            for name in ("graphite.toml", "material.toml")),
        "Local graphite material fixture is not installed",
    )
    def test_local_graphite_configuration(self):
        root = Path(__file__).resolve().parents[3] / "source_materials"
        with patch.object(config, "SOURCE_MATERIALS_ROOT", root):
            settings = entry._settings("graphite", entry._material_templates("graphite"))
        self.assertEqual(settings.reference_format, "ncmat")
        self.assertEqual(settings.nuclear_data_library, "JEFF-4.0")
        self.assertEqual(settings.source_libraries, {"leapr": "ENDF/B-VIII", "ncmat": "JEFF-4.0"})
        self.assertEqual(settings.sampling_configuration["type"], "default")
