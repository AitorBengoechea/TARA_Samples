"""Check the package entry points used by the documentation and workflows."""

from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
COMMANDS = (
    "tara_samples.export.generate_sample_endf",
    "tara_samples.export.hosted_endf",
    "tara_samples.local.launch",
    "tara_samples.local.setup_local",
    "tara_samples.selection.filter_samples",
    "tara_samples.selection.statistical_selection",
    "tests.samples_tests.compare_endf_bundles",
    "tools.benchmark_thermodynamic_pipeline",
    "tara_samples.selection.thermodynamic_scan",
)


class ScriptEntrypointTests(unittest.TestCase):
    def test_package_commands_work_by_module_name(self):
        for module in COMMANDS:
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-B", "-m", module, "--help"],
                    cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)
