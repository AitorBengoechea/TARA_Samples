"""Software version provenance without requiring native scientific engines."""

import hashlib
import importlib.util
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dataset_generation import create_dataset as entry
from dataset_generation import dataset_parameters as config
from dataset_generation import SCHEMA_VERSION, __version__


class ProvenanceTests(unittest.TestCase):
    def _load_provenance(self):
        """Load provenance without requiring scientific imports."""
        # Load the actual provenance code in isolation, replacing only its
        # scientific imports. No fake modules remain in the test environment.
        spec = importlib.util.find_spec("dataset_generation.reporting.provenance")
        provenance = importlib.util.module_from_spec(spec)
        dependencies = {
            "core.config": SimpleNamespace(TaraConfig=object),
            "input_output.leapr.core": SimpleNamespace(LeaprFile=object),
            "dataset_generation.sampling_engine.cases": SimpleNamespace(origin_settings=lambda settings: (True,)),
        }
        with patch.dict(sys.modules, dependencies):
            spec.loader.exec_module(provenance)
        return provenance

    def test_generator_version_in_metadata(self):
        """Record the software version independently of the storage schema."""
        provenance = self._load_provenance()

        parameters = config.material_parameters(
            material_state="solid", atom_label="C", nuclear_data_library="fixture-library",
            reference_format="ncmat")
        source = Path("fixture.ncmat")
        with patch.object(config, "MATERIAL_PARAMETERS", {"fixture": parameters}, create=True):
            settings = entry._settings("fixture", {".ncmat": source})
        with patch.object(provenance, "_tara_installation", return_value={"tara_version": "test-tara"}), \
             patch.object(provenance, "version", return_value="test-dependency"), \
             patch.object(provenance, "_generator_commit", return_value="a" * 40):
            for dirty in (False, True, None):
                with self.subTest(dirty=dirty), \
                     patch.object(provenance, "_generator_dirty", return_value=dirty):
                    metadata = provenance.metadata(settings, "fixture", source, b"fixture", None, None)
                    self.assertIs(metadata["generator_dirty"], dirty)

        self.assertEqual(__version__, "0.6.1")
        self.assertEqual(SCHEMA_VERSION, 6)
        self.assertEqual(metadata["generator_version"], __version__)
        self.assertEqual(metadata["tara_version"], "test-tara")
        self.assertEqual(metadata["temperature_model"], "fixed_vdos")
        self.assertEqual(metadata["random_seed"], settings.random_seed)
        self.assertEqual(metadata["sampling_configuration"], settings.sampling_configuration)
        self.assertIsNot(metadata["sampling_configuration"], settings.sampling_configuration)
        self.assertIs(type(metadata["random_seed"]), int)
        self.assertNotIn("temperature_k", metadata)
        self.assertIsNone(metadata["selected_leapr_temperature_k"])
        self.assertEqual(metadata["generator_commit"], "a" * 40)

    def test_shared_software_provenance_preserves_material_metadata(self):
        """Collect once, reuse across materials without sharing mutable metadata."""
        provenance = self._load_provenance()
        parameters = config.material_parameters(
            material_state="solid", atom_label="C", nuclear_data_library="fixture-library",
            reference_format="ncmat")
        source = Path("fixture.ncmat")
        with patch.object(config, "MATERIAL_PARAMETERS", {"fixture": parameters}, create=True):
            settings = entry._settings("fixture", {".ncmat": source})
        installation = {"tara_version": "test-tara", "tara_python_source_hashes": {"core/a.py": "hash"}}
        with patch.object(provenance, "_tara_installation", return_value=installation) as tara, \
             patch.object(provenance, "version", return_value="test-dependency") as dependency, \
             patch.object(provenance, "_generator_commit", return_value="a" * 40) as commit, \
             patch.object(provenance, "_generator_dirty", return_value=False) as dirty:
            shared = provenance.software_metadata()
            first = provenance.metadata(settings, "first", Path("first.ncmat"), b"first", None, None,
                                        software=shared)
            second = provenance.metadata(settings, "second", Path("second.ncmat"), b"second", None, None,
                                         software=shared)
            tara.assert_called_once_with()
            commit.assert_called_once_with()
            dirty.assert_called_once_with()
            self.assertEqual(dependency.call_count, 5)
        for key, value in shared.items():
            self.assertEqual(first[key], value)
            self.assertEqual(second[key], value)
        self.assertEqual(first["material"], "first")
        self.assertEqual(second["material"], "second")
        self.assertEqual(first["source_sha256"], hashlib.sha256(b"first").hexdigest())
        self.assertEqual(second["source_sha256"], hashlib.sha256(b"second").hexdigest())
        first["dependencies"]["numpy"] = "changed"
        first["tara_python_source_hashes"]["core/a.py"] = "changed"
        self.assertEqual(second["dependencies"]["numpy"], "test-dependency")
        self.assertEqual(second["tara_python_source_hashes"]["core/a.py"], "hash")
        self.assertEqual(shared["tara_python_source_hashes"]["core/a.py"], "hash")

    def test_generator_fingerprint_includes_nested_modules(self):
        """A nested implementation is part of the production source manifest."""
        provenance = self._load_provenance()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = [root / name for name in ("dataset_generation/create_dataset.py", "dataset_generation/dataset_parameters.py",
                "dataset_generation/sampling_parameters.py", "dataset_generation/__init__.py",
                "dataset_generation/reporting/provenance.py", "dataset_generation/analysis/fixture.py",
                "tara_samples/__init__.py", "tara_samples/_shared/fixture.py",
                "tara_samples/local/ui.py")]
            files.extend(root / name for name in provenance.XS_ADAPTER_SOURCE_PATHS)
            for i, path in enumerate(files):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"# fixture {i}\n")
            with patch.object(provenance, "__file__", str(files[4])):
                first = provenance._generator_sha256()
                for path in (files[0], files[1], files[2], files[5], files[6], files[7], *files[9:]):
                    path.write_text("# changed executed implementation\n")
                    changed = provenance._generator_sha256()
                    self.assertNotEqual(changed, first)
                    first = changed
                files[8].write_text("# changed unrelated UI\n")
                self.assertEqual(provenance._generator_sha256(), first)

    def test_generator_commit_from_checkout(self):
        """Identify the actual repository HEAD independently of cwd."""
        provenance = self._load_provenance()
        root = Path(provenance.__file__).resolve().parents[2]
        if not (root / ".git").exists():
            self.skipTest("Generator source is not a Git checkout")
        try:
            expected = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "--verify", "HEAD^{commit}"],
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("Git HEAD is unavailable")
        self.assertEqual(provenance._generator_commit(), expected)

    def test_generator_commit_without_git(self):
        """Exported sources and failed Git commands have unknown revisions."""
        provenance = self._load_provenance()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(provenance, "__file__", str(root / "dataset_generation/reporting/provenance.py")):
                self.assertIsNone(provenance._generator_commit())
                (root / ".git").mkdir()
                for error in (FileNotFoundError(), subprocess.CalledProcessError(1, "git"),
                              subprocess.TimeoutExpired("git", 5)):
                    with self.subTest(error=type(error).__name__), \
                         patch.object(provenance.subprocess, "run", side_effect=error):
                        self.assertIsNone(provenance._generator_commit())

    def test_generator_dirty_from_checkout(self):
        """Distinguish clean, ignored, untracked, unstaged and staged files."""
        provenance = self._load_provenance()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                subprocess.run(["git", "-C", str(root), *args], check=True,
                               capture_output=True, text=True, timeout=5)

            try:
                git("init", "--quiet")
            except FileNotFoundError:
                self.skipTest("Git executable is unavailable")
            (root / ".gitignore").write_text("*.patch\n/materials/\n__pycache__/\n")
            source = root / "source.py"
            source.write_text("original\n")
            git("add", ".gitignore", "source.py")
            git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                "-c", "commit.gpgsign=false", "-c", f"core.hooksPath={root / '.git/no-hooks'}",
                "commit", "--quiet", "-m", "Test baseline")
            with patch.object(provenance, "__file__", str(root / "dataset_generation/reporting/provenance.py")):
                self.assertIs(provenance._generator_dirty(), False)
                (root / "local.patch").touch()
                for name in ("materials", "__pycache__"):
                    (root / name).mkdir()
                    (root / name / "generated").touch()
                self.assertIs(provenance._generator_dirty(), False)
                untracked = root / "new.py"
                untracked.touch()
                self.assertIs(provenance._generator_dirty(), True)
                untracked.unlink()
                source.write_text("modified\n")
                self.assertIs(provenance._generator_dirty(), True)
                git("add", "source.py")
                self.assertIs(provenance._generator_dirty(), True)
                git("restore", "--staged", "--worktree", "source.py")
                self.assertIs(provenance._generator_dirty(), False)

    def test_generator_dirty_without_git(self):
        """Report unknown status for exports and failed Git queries."""
        provenance = self._load_provenance()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(provenance, "__file__", str(root / "dataset_generation/reporting/provenance.py")):
                self.assertIsNone(provenance._generator_dirty())
                (root / ".git").mkdir()
                for error in (FileNotFoundError(), subprocess.CalledProcessError(1, "git"),
                              subprocess.TimeoutExpired("git", 5)):
                    with self.subTest(error=type(error).__name__), \
                         patch.object(provenance.subprocess, "run", side_effect=error):
                        self.assertIsNone(provenance._generator_dirty())
