"""Protect historical public files from both generator write entry points."""

import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset_generation.workflow import production


class OutputPathsTests(unittest.TestCase):
    """Use disposable public assets and real path resolution."""

    def setUp(self):
        """Create a protected collection and a separate generator root."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.public = self.root / "repository" / "materials"
        self.public.mkdir(parents=True)
        (self.public / "graphite.h5").write_bytes(b"historical dataset")
        (self.public / "manifest.json").write_bytes(b"historical catalogue")
        self.before = self.public_hashes()
        self.addCleanup(lambda: self.assertEqual(self.public_hashes(), self.before))
        self.generator = self.root / "private"
        self.generator.mkdir()

    def public_hashes(self):
        """Capture the protected paths and bytes."""
        return {p.relative_to(self.public).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.public.rglob("*") if p.is_file()}

    def invoke(self, output_root, *args):
        """Use the production CLI with a patched generator root and public anchor."""
        with (patch.object(production.dataset, "DATASET_ROOT", self.generator),
              patch.object(production.dataset, "PUBLIC_MATERIALS_ROOT", self.public),
              patch.object(production.dataset, "MATERIALS_ROOT", output_root),
              patch.object(production, "_selected_materials", return_value=("graphite",)),
              patch("sys.argv", ["create_dataset.py", *args])):
            production.main()

    def assert_rejected(self, output_root, *args):
        """Require rejection before touching the native runtime or public files."""
        with patch.object(production, "require_backend") as native:
            if args == ("--manifest-only",):
                with self.assertRaisesRegex(ValueError, "public materials collection"):
                    self.invoke(output_root, *args)
            else:
                error = io.StringIO()
                with contextlib.redirect_stderr(error):
                    with self.assertRaises(SystemExit) as caught:
                        self.invoke(output_root, *args)
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("public materials collection", error.getvalue())
            native.assert_not_called()
        self.assertEqual(self.public_hashes(), self.before)

    def test_direct_and_aliased_roots_fail_before_any_write(self):
        """Protect the collection and absent descendants through real aliases."""
        alias = self.root / "alias"
        alias.symlink_to(self.public, target_is_directory=True)
        for directory in (self.public, self.public / "nested", alias, alias / "new"):
            for args in ((), ("--manifest-only",), ("--check-inputs",)):
                with self.subTest(directory=directory, args=args):
                    self.assert_rejected(directory, *args)
        self.assertFalse((self.public / "nested").exists())
        self.assertFalse((self.public / "new").exists())

    def test_final_dataset_and_catalogue_aliases_are_rejected(self):
        """Check final names even when the enclosing directory is safe."""
        output_root = self.generator / "generated"
        output_root.mkdir()
        dataset = output_root / "graphite.h5"
        dataset.symlink_to(self.public / "graphite.h5")
        self.assert_rejected(output_root)
        dataset.unlink()
        (output_root / "manifest.json").symlink_to(self.public / "manifest.json")
        self.assert_rejected(output_root, "--manifest-only")
        self.assert_rejected(output_root)

    def test_safe_fresh_and_parent_roots_can_refresh_catalogues(self):
        """Create an empty catalogue outside the protected collection."""
        outside = self.root / "outside"
        outside.mkdir()
        alias = self.root / "outside-link"
        alias.symlink_to(outside, target_is_directory=True)
        for output_root in (alias / "fresh" / "nested", self.public.parent):
            with self.subTest(output_root=output_root):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.invoke(output_root, "--manifest-only")
                self.assertEqual((output_root / "manifest.json").read_text(),
                                 '{\n  "materials": []\n}\n')

    def test_report_alias_is_rejected_before_sampling(self):
        """Reject a report directory alias that would write into public materials."""
        (self.generator / "validation_report").symlink_to(self.public, target_is_directory=True)
        self.assert_rejected(self.generator / "generated")
