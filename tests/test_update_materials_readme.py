import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shutil import copyfile

from scripts import update_materials_readme


README_TEMPLATE = """# TARA_Samples

### Solids

<!-- BEGIN GENERATED SOLIDS -->
<!-- END GENERATED SOLIDS -->

*Explanation of default sampling for solids.*

### Liquids

<!-- BEGIN GENERATED LIQUIDS -->
<!-- END GENERATED LIQUIDS -->

Keep this paragraph.
"""
GRAPHITE = {
    "material_id": "graphite",
    "material_state": "solid",
    "n_samples": 100000,
    "nuclear_data_library": "JEFF-4.0",
    "sampling_temperature_k": 293.6,
}


class UpdateMaterialsReadmeTests(unittest.TestCase):
    def test_only_liquids_show_temperature_and_bases_come_from_manifest(self):
        solid = {**GRAPHITE, "sampling_configuration": {"type": "default", "basis": "graphite"}}
        liquid = {
            "material_id": "water",
            "material_state": "liquid",
            "n_samples": 200,
            "sampling_temperature_k": 350.5,
            "nuclear_data_library": "ENDF/B-VIII.0",
            "sampling_configuration": {"type": "material-specific", "basis": "water"},
        }
        overridden = {
            **solid,
            "material_id": "aluminium",
            "sampling_configuration": {
                **solid["sampling_configuration"],
                "overrides": {"max_energy_shift_mev": 2},
            },
        }
        rendered = update_materials_readme.render_readme(
            README_TEMPLATE, [solid, overridden, liquid]
        )
        self.assertIn(
            "| [Graphite](materials/graphite.h5) | 100,000 | JEFF-4.0 | "
            "[Default](docs/materials.md#default-sampling) |",
            rendered,
        )
        self.assertIn("| [Aluminium](materials/aluminium.h5) | 100,000 | JEFF-4.0 | Graphite |", rendered)
        self.assertIn("| [Water](materials/water.h5) | 350.5 | 200 | ENDF/B-VIII.0 | Water |", rendered)
        self.assertNotIn("293.6", rendered)
        self.assertIn("*Explanation of default sampling for solids.*", rendered)

    def test_legacy_fixture_and_empty_liquids(self):
        rendered = update_materials_readme.render_readme(README_TEMPLATE, [GRAPHITE])
        self.assertIn("| [Graphite](materials/graphite.h5) | 100,000 | JEFF-4.0 | Unrecorded |", rendered)
        self.assertIn("No liquid datasets are currently listed.", rendered)
        self.assertTrue(rendered.endswith("Keep this paragraph.\n"))

    def test_check_reports_stale_readme_and_regeneration_preserves_line_endings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "scripts" / "update_materials_readme.py"
            manifest = root / "materials" / "manifest.json"
            script.parent.mkdir()
            manifest.parent.mkdir()
            copyfile(update_materials_readme.__file__, script)
            manifest.write_text(json.dumps({"materials": [GRAPHITE]}), encoding="utf-8")
            readme = root / "README.md"
            original = README_TEMPLATE.replace("\n", "\r\n").encode()
            readme.write_bytes(original)
            command = [sys.executable, str(script)]

            check = subprocess.run([*command, "--check"], capture_output=True, text=True)
            self.assertEqual(check.returncode, 1)
            self.assertIn("README tables are stale", check.stderr)
            self.assertEqual(readme.read_bytes(), original)
            subprocess.run(command, check=True)
            subprocess.run([*command, "--check"], check=True)
            self.assertIn(
                b"| [Graphite](materials/graphite.h5) | 100,000 | JEFF-4.0 | Unrecorded |\r\n",
                readme.read_bytes(),
            )
