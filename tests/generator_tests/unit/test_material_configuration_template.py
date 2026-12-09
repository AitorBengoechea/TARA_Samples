"""Check the public template and local configuration naming without TARA."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest

from dataset_generation import dataset_parameters as config
from dataset_generation.workflow import material_catalog


TEMPLATE = Path(__file__).resolve().parents[3] / "source_materials/material.toml"
REFERENCE = '''[material]
material_state = "solid"
atom_label = "C"
nuclear_data_library = "fixture"
reference_format = "ncmat"
'''


class MaterialConfigurationTemplateTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / "graphite"
        self.directory.mkdir()
        self.preferred = self.directory / "graphite.toml"
        self.legacy = self.directory / "material.toml"

    def load(self, identifier="graphite"):
        return material_catalog.load_configuration(self.root, identifier, config.material_parameters)

    def test_preferred_and_legacy_names_preserve_configuration(self):
        self.preferred.write_text(REFERENCE)
        preferred = self.load()
        self.preferred.rename(self.legacy)
        self.assertEqual(preferred, self.load())

    def test_ambiguous_names_rejected_including_dangling_symlink(self):
        self.preferred.write_text(REFERENCE)
        self.legacy.write_text(REFERENCE)
        with self.assertRaisesRegex(ValueError, "Ambiguous material configuration"):
            self.load()
        self.legacy.unlink()
        self.legacy.symlink_to(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "Ambiguous material configuration"):
            self.load()

    def test_missing_and_symlink_configuration_rejected(self):
        with self.assertRaisesRegex(ValueError, "regular material configuration"):
            self.load()
        target = self.root / "material.toml"
        target.write_text(REFERENCE)
        self.preferred.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "regular material configuration"):
            self.load()
        self.preferred.unlink()
        self.legacy.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "regular material configuration"):
            self.load()

    def test_identifier_material_and_root_template(self):
        (self.root / "material.toml").write_bytes(TEMPLATE.read_bytes())
        directory = self.root / "material"
        directory.mkdir()
        (directory / "material.toml").write_text(REFERENCE)
        self.assertEqual(material_catalog.discover(self.root), ("graphite", "material"))
        self.assertEqual(self.load("material")["atom_label"], "C")
        with self.assertRaisesRegex(ValueError, "regular material configuration"):
            self.load()

    def test_template_is_inert_and_documents_every_supported_override(self):
        content = TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(tomllib.loads(content), {
            "material": {"source_libraries": {}}, "sampling": {}, "sampling_provenance": {},
        })
        sampling = content.split("[sampling]\n", 1)[1].split("[sampling_provenance]\n", 1)[0]
        keys = set(re.findall(r"^# ([a-z_]+)\s*=", sampling, re.MULTILINE))
        self.assertEqual(keys, config.SAMPLING_OVERRIDE_KEYS)

    def test_all_documented_overrides_parse_with_real_constructor(self):
        # Activate illustrative, mutually compatible values, not a physical recommendation.
        self.preferred.write_text(REFERENCE + '''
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
        result = self.load()
        self.assertEqual(set(result["sampling_overrides"]), config.SAMPLING_OVERRIDE_KEYS)
        self.assertEqual(result["sampling_overrides"]["freeze_origin"], [True, False])
        self.assertEqual(result["scientific_justification"], "fixture rationale")
