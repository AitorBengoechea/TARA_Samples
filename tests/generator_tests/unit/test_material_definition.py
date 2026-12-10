"""Flat source configuration reuses existing scientific validation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from dataset_generation import dataset_parameters as parameters
from dataset_generation.workflow.material_definition import discover_definitions, load_definition
from tara_samples._shared import source_inputs


BASE = '''[material]
material_state = "solid"
atom_label = "C"
reference_format = "ncmat"
[sources.ncmat]
library = "fixture-reference"
path = "input.ncmat"
[sources.neutron_endf]
library = "fixture-neutron"
url = "https://example.invalid/carbon.endf"
sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
'''
LEAPR = '''
[sources.leapr]
library = "fixture-auxiliary"
path = "auxiliary.leapr"
'''


class MaterialDefinitionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "graphite.toml"

    def load(self, text=BASE):
        self.path.write_text(text)
        return load_definition(self.path)

    def test_no_io_until_acquisition_and_library_derivation(self):
        with patch.object(source_inputs, "_open_remote", side_effect=AssertionError("Unexpected acquisition")):
            definition = self.load(BASE + LEAPR)
        self.assertEqual(definition.material_id, "graphite")
        self.assertEqual(definition.parameters, parameters.material_parameters(
            material_state="solid", atom_label="C", nuclear_data_library="fixture-reference",
            reference_format="ncmat", source_libraries={"ncmat": "fixture-reference", "leapr": "fixture-auxiliary"}))
        self.assertEqual(definition.sources["ncmat"].path, self.root / "input.ncmat")
        self.assertFalse(definition.sources["ncmat"].path.exists())
        self.assertEqual(definition.sources["neutron_endf"].library, "fixture-neutron")

    def test_single_source_auto_reference_and_dual_source_requirement(self):
        auto = BASE.replace('reference_format = "ncmat"\n', '')
        self.assertEqual(self.load(auto).parameters["reference_format"], "ncmat")
        with self.assertRaisesRegex(ValueError, "reference_format"):
            self.load(auto + LEAPR)
        with self.assertRaisesRegex(ValueError, "reference_format"):
            self.load(BASE.replace('reference_format = "ncmat"', 'reference_format = "leapr"'))

    def test_all_existing_sampling_override_keys(self):
        definition = self.load(BASE + '''
[sampling]
n_samples = 1000
max_energy_shift_mev = 5.0
max_amplitude_shift_pct = 5.0
grid_partition_method = "manual"
manual_energy_ranges = [[0.0, 0.025], [0.045, 0.080]]
automatic_partition_prominence_pct = 1.0
domain_splitting_strategy = "fixed"
freeze_origin = [true, false]
[sampling_provenance]
basis = "fixture"
scientific_justification = "fixture rationale"
''')
        self.assertEqual(set(definition.parameters["sampling_overrides"]), parameters.SAMPLING_OVERRIDE_KEYS)
        self.assertEqual(definition.parameters["sampling_overrides"]["freeze_origin"], [True, False])
        self.assertEqual(definition.parameters["scientific_justification"], "fixture rationale")

    def test_reuse_scientific_validation(self):
        for invalid in (BASE.replace('material_state = "solid"', 'material_state = "unknown"'),
                        BASE.replace('atom_label = "C"', 'atom_label = ""'),
                        BASE.replace('[sources.ncmat]', 'temperature_k = 293.6\n[sources.ncmat]'),
                        BASE.replace('[sources.ncmat]', 'reference_temperature_k = 293.6\n[sources.ncmat]'),
                        BASE + '\n[sampling]\nn_samples = 0\n',
                        BASE + '\n[sampling]\nunknown = 3\n',
                        BASE + '\n[sampling_provenance]\nbasis = "fixture"\n'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.load(invalid)

    def test_reject_missing_or_ambiguous_source_and_unknown_keys(self):
        for invalid in (BASE.split('[sources.neutron_endf]')[0],
                        BASE.replace('path = "input.ncmat"', 'path = "input.endf"'),
                        BASE.replace('path = "input.ncmat"', 'url = "https://example.invalid/input.ncmat"'),
                        BASE.replace('[sources.ncmat]', 'nuclear_data_library = "duplicate"\n[sources.ncmat]'),
                        BASE.replace('[sources.neutron_endf]', '[sources.other]'),
                        BASE + '\n[unknown]\nkey = 1\n'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.load(invalid)

    def test_flat_discovery_excludes_template_hidden_and_legacy_directories(self):
        self.load()
        (self.root / "water.toml").write_text(BASE)
        (self.root / "material.toml").touch()
        (self.root / ".hidden.toml").touch()
        (self.root / "legacy").mkdir()
        (self.root / "legacy" / "legacy.toml").write_text(BASE)
        self.assertEqual(discover_definitions(self.root), ("graphite", "water"))
        with self.assertRaisesRegex(ValueError, "reserved"):
            load_definition(self.root / "material.toml")
        (self.root / "link.toml").symlink_to(self.path)
        with self.assertRaises(ValueError):
            discover_definitions(self.root)
        with self.assertRaises(ValueError):
            load_definition(self.root / "link.toml")

    def test_template_inert_and_documents_overrides(self):
        root = Path(__file__).resolve().parents[3]
        template = (root / "docs/dataset_generation/material_sources.toml").read_text()
        self.assertEqual(tomllib.loads(template), {"material": {}, "sampling": {}, "sampling_provenance": {}})
        sampling = template.split('[sampling]\n', 1)[1].split('[sampling_provenance]', 1)[0]
        import re
        self.assertEqual(set(re.findall(r'^# ([a-z_]+)\s*=', sampling, re.M)), parameters.SAMPLING_OVERRIDE_KEYS)


if __name__ == "__main__":
    unittest.main()
