"""Check the legacy script paths and module names after relocation."""

from importlib import import_module
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ("generate_sample_endf", "hosted_endf", "launch", "setup_local",
            "statistical_selection", "thermodynamic_scan")


class ScriptEntrypointTests(unittest.TestCase):
    def test_existing_commands_work_by_path_and_module_name(self):
        with tempfile.TemporaryDirectory() as external:
            for name in COMMANDS:
                commands = (([str(ROOT / "scripts" / f"{name}.py")], external),
                            (["-m", f"scripts.{name}"], ROOT))
                for arguments, cwd in commands:
                    with self.subTest(arguments=arguments):
                        result = subprocess.run(
                            [sys.executable, "-B", *arguments, "--help"],
                            cwd=cwd, capture_output=True, text=True, timeout=30, check=False,
                        )
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn("usage:", result.stdout)

    def test_legacy_imports_reference_the_same_module_instances(self):
        pairs = (("generate_sample_endf", "export"), ("hosted_endf", "export"),
                 ("ncrystal_mf7", "export"), ("statistical_selection", "selection"),
                 ("selection_plan", "selection"), ("thermodynamic_scan", "selection"),
                 ("launch", "local"), ("application_window", "local"), ("setup_local", "local"),
                 ("parallel_tasks", "execution"), ("performance", "execution"))
        for name, category in pairs:
            with self.subTest(name=name):
                self.assertIs(import_module(f"scripts.{name}"),
                              import_module(f"tara_samples.{category}.{name}"))
