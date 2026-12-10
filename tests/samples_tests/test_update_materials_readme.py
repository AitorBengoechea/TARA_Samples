import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shutil import copyfile

from tools import update_materials_readme


MATERIALS_TEMPLATE = """# Material datasets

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
            MATERIALS_TEMPLATE, [solid, overridden, liquid]
        )
        self.assertIn(
            "| [Graphite](materials/graphite.md) | JEFF-4.0 | "
            "[Default exploration (graphite-based)](#sampling-basis) | [HDF5](../materials/graphite.h5) |",
            rendered,
        )
        self.assertIn("| [Aluminium](materials/aluminium.md) | JEFF-4.0 | [Graphite](#sampling-basis) | [HDF5](../materials/aluminium.h5) |", rendered)
        self.assertIn("| [Water](materials/water.md) | 350.5 | ENDF/B-VIII.0 | [Water](#sampling-basis) | [HDF5](../materials/water.h5) |", rendered)
        self.assertNotIn("293.6", rendered)
        self.assertIn("*Explanation of default sampling for solids.*", rendered)

    def test_fixed_vdos_solids_link_directly_to_pages(self):
        solid = {**GRAPHITE, "temperature_model": "fixed_vdos"}
        rendered = update_materials_readme.render_readme(MATERIALS_TEMPLATE, [solid])
        self.assertIn("[Graphite](https://aitorbengoechea.github.io/TARA_Samples/materials/graphite.html)", rendered)
        self.assertNotIn("materials/graphite.md", rendered)
        # Never route a non-fixed model to the fixed-VDOS view.
        for model in (None, "temperature_dependent"):
            with self.subTest(model=model):
                rendered = update_materials_readme.render_readme(
                    MATERIALS_TEMPLATE, [{**solid, "temperature_model": model}])
                self.assertIn("[Graphite](materials/graphite.md)", rendered)

    def test_legacy_fixture_and_empty_liquids(self):
        rendered = update_materials_readme.render_readme(MATERIALS_TEMPLATE, [GRAPHITE])
        self.assertIn("| [Graphite](materials/graphite.md) | JEFF-4.0 | [Unrecorded](#sampling-basis) | [HDF5](../materials/graphite.h5) |", rendered)
        self.assertIn("No liquid datasets are currently listed.", rendered)
        self.assertTrue(rendered.endswith("Keep this paragraph.\n"))

    def test_check_reports_stale_catalogue_and_full_regeneration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "tools" / "update_materials_readme.py"
            manifest = root / "materials" / "manifest.json"
            script.parent.mkdir()
            manifest.parent.mkdir()
            copyfile(update_materials_readme.__file__, script)
            manifest.write_text(json.dumps({"materials": [GRAPHITE]}), encoding="utf-8")
            readme = root / "README.md"
            readme.write_text("# TARA_Samples\n", encoding="utf-8")
            catalogue = root / "docs" / "materials.md"
            catalogue.parent.mkdir()
            original = MATERIALS_TEMPLATE.replace("\n", "\r\n").encode()
            catalogue.write_bytes(original)
            command = [sys.executable, str(script)]

            check = subprocess.run([*command, "--check"], capture_output=True, text=True)
            self.assertEqual(check.returncode, 1)
            self.assertIn("Material catalogue is stale", check.stderr)
            self.assertEqual(catalogue.read_bytes(), original)
            subprocess.run(command, check=True)
            subprocess.run([*command, "--check"], check=True)
            self.assertIn(
                b"| [Graphite](materials/graphite.md) | JEFF-4.0 | [Unrecorded](#sampling-basis) | [HDF5](../materials/graphite.h5) |\n",
                catalogue.read_bytes(),
            )
            self.assertNotIn(b"Keep this paragraph", catalogue.read_bytes())
            self.assertEqual(readme.read_text(encoding="utf-8"), "# TARA_Samples\n")
