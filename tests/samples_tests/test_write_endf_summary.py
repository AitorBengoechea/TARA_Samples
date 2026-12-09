import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from tools import write_endf_summary as summary


class EndfSummaryTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "material": "graphite",
            "dataset_id": "development-fixture",
            "dataset_sha256": "a" * 64,
            "reference_library": "JEFF-4.0",
            "temperature_k": 600.0,
            "engine": "njoy",
            "runtime": {
                "tara_version": "0.1.0",
                "tara_commit": "b" * 40,
                "runtime_image": "ghcr.io/example/tara-ci@sha256:" + "c" * 64,
                "njoy_sha256": "d" * 64,
            },
            "selection_seed": 42,
            "reference": {"sample_id": 0, "export_index": 0, "file": "samples/sample_0.endf",
                          "encoded_temperature_k": 600.0},
            "samples": [
                {"sample_id": sample_id, "encoded_temperature_k": 600.0}
                for sample_id in (5, 23, 91)
            ],
            "ace_validation": {"sample_id": 5, "export_index": 1, "ace_sha256": "e" * 64,
                               "base_endf_sha256": "f" * 64},
        }
        self.catalogue = {"materials": [{"material_id": "graphite", "n_samples": 1000000}]}
        self.url = "https://github.com/example/fork/actions/runs/123/artifacts/456"
        self.logo = "https://github.com/example/fork/raw/abc/logo/logo_mod.png"

    def render(self):
        return summary.render_summary(self.manifest, self.catalogue, self.url, self.logo)

    def test_summary_uses_manifest_and_catalogue(self):
        text = self.render()
        for expected in (
            f"[⬇ Download ENDF samples]({self.url})",
            f'src="{self.logo}"',
            "| Material | Graphite |",
            "| Requested temperature | 600.0 K |",
            "| Encoded temperature(s) | 600.0 K |",
            "| Stochastic samples | 3 |",
            "| Catalogue stochastic samples | 1,000,000 |",
            "| Reference library | JEFF-4.0 |",
            "| Processing engine | NJOY |",
            "| NJOY ACE conversion (sample 1; dataset sample ID 5) | ✅ Passed |",
            "| Reference ENDF | samples/sample&#95;0.endf |",
            "4 ENDF files + report and provenance manifest",
            "Development data",
            "<details>", "</details>",
            "Selection seed: 42", "Dataset sample IDs: 5, 23, 91",
            "TARA commit: " + "b" * 40,
            "NJOY SHA-256: " + "d" * 64,
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, text)
        self.assertNotIn("293.6", text)
        self.manifest["samples"][2]["encoded_temperature_k"] = 600.001
        self.assertIn("| Encoded temperature(s) | 600.0, 600.001 K |", self.render())

    def test_dynamic_values_cannot_break_markdown(self):
        self.manifest["reference_library"] = "A|B\n<script> & [link](url)"
        text = self.render()
        self.assertIn("| Reference library | A&#124;B &#60;script&#62; &#38; "
                      "&#91;link&#93;&#40;url&#41; |", text)
        self.assertNotIn("<script>", text)

    def test_cli_reads_zip_and_appends_to_summary(self):
        # Exercise the actual CLI with a private catalogue. The published
        # graphite population is not a fixed regression-test fixture.
        for count in (5000, 1000000):
            with self.subTest(catalogue_samples=count), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                script = root / "tools/write_endf_summary.py"
                script.parent.mkdir()
                script.write_bytes((summary.ROOT / "tools/write_endf_summary.py").read_bytes())
                catalogue = {"materials": [{"material_id": "graphite", "n_samples": count}]}
                catalogue_path = root / "materials/manifest.json"
                catalogue_path.parent.mkdir()
                catalogue_path.write_text(json.dumps(catalogue), encoding="utf-8")
                archive_path = root / "samples.zip"
                summary_path = root / "summary.md"
                summary_path.write_text("Existing summary\n\n", encoding="utf-8")
                with ZipFile(archive_path, "w") as archive:
                    archive.writestr("manifest.json", json.dumps(self.manifest))
                env = {**os.environ, "ARTIFACT_URL": self.url,
                       "GITHUB_SERVER_URL": "https://github.com", "GITHUB_REPOSITORY": "example/fork",
                       "GITHUB_SHA": "abc", "GITHUB_STEP_SUMMARY": str(summary_path)}
                command = [sys.executable, str(script), str(archive_path)]
                expected = "Existing summary\n\n" + summary.render_summary(
                    self.manifest, catalogue, self.url, self.logo)
                subprocess.run(command, cwd=root, env=env, check=True, capture_output=True)
                actual = summary_path.read_text(encoding="utf-8")
                self.assertEqual(actual, expected)
                self.assertIn(f"| Catalogue stochastic samples | {count:,} |", actual)
                result = subprocess.run(command, cwd=root, env={**env, "ARTIFACT_URL": ""},
                                        capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(summary_path.read_text(encoding="utf-8"), expected)


if __name__ == "__main__":
    unittest.main()
