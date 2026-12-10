"""Offline identity tests; no installed native engine is needed."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tara_samples._shared import runtime_provenance as provenance


class RuntimeIdentityTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.managed = self.root / ".tara-local"
        self.njoy = self.managed / "njoy-build/njoy"
        self.njoy.parent.mkdir(parents=True)
        self.njoy.write_bytes(b"managed executable")
        self.digest = hashlib.sha256(self.njoy.read_bytes()).hexdigest()
        self.receipt = self.managed / "installed.json"
        self.record = {"njoy_release": "2016.78", "njoy_commit": "a" * 40,
                       "njoy_sha256": self.digest}
        self.receipt.write_text(json.dumps(self.record))
        context = patch.object(provenance, "ROOT", self.root)
        context.start()
        self.addCleanup(context.stop)

    def test_verified_managed_build(self):
        self.assertEqual(provenance.njoy_identity(self.njoy), self.record)

    def test_external_binary_has_no_inferred_version(self):
        external = self.root / "external-njoy"
        external.write_bytes(self.njoy.read_bytes())
        self.assertEqual(provenance.njoy_identity(external), {"njoy_sha256": self.digest})

    def test_changed_binary_does_not_inherit_receipt(self):
        self.njoy.write_bytes(b"replacement")
        actual = hashlib.sha256(b"replacement").hexdigest()
        self.assertEqual(provenance.njoy_identity(self.njoy), {"njoy_sha256": actual})

    def test_missing_or_unusable_receipt(self):
        for value in ("{}", "null", "{", json.dumps({**self.record, "njoy_commit": "bad"})):
            with self.subTest(value=value):
                self.receipt.write_text(value)
                self.assertEqual(provenance.njoy_identity(self.njoy), {"njoy_sha256": self.digest})
        self.receipt.unlink()
        self.assertEqual(provenance.njoy_identity(self.njoy), {"njoy_sha256": self.digest})

    def test_missing_executable_fails(self):
        self.njoy.unlink()
        with self.assertRaises(FileNotFoundError):
            provenance.njoy_identity(self.njoy)

    def test_imported_ncrystal_version(self):
        with patch.dict(sys.modules, {"NCrystal": SimpleNamespace(__version__="4.4.6")}):
            self.assertEqual(provenance.ncrystal_identity(), {"ncrystal_version": "4.4.6"})
        with patch.dict(sys.modules, {"NCrystal": SimpleNamespace(__version__="")}):
            with self.assertRaisesRegex(ValueError, "executing NCrystal"):
                provenance.ncrystal_identity()


if __name__ == "__main__":
    unittest.main()
