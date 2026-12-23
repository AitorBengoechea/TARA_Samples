"""Private source snapshots and fixture receipt regressions; no native dependencies."""
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from tools import polyatomic_fixture as fixture


class PolyatomicFixtureTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.workspace = self.root / "fixture"
        self.njoy = self.root / "njoy"
        self.identity = {"generator_sha256": "generator-a", "tara_commit": fixture.TARA_COMMIT}
        self.addCleanup(patch.stopall)
        patch.object(fixture, "_identity", side_effect=lambda _: dict(self.identity)).start()
        self.generate = patch.object(fixture, "_generate").start()
        patch.object(fixture, "_inspect", return_value={"datasets": {"test": "digest"}}).start()
        # Git queries are mocked only at the external call boundary. Actual files,
        # TOML, hash bindings, receipt validation and temporary paths are exercised.
        def git(command, **kwargs):
            if command[-1] == "HEAD":
                return fixture.TARA_COMMIT
            return command[-1].encode()
        self.git = patch.object(fixture.subprocess, "check_output", side_effect=git).start()

    def test_snapshot_and_receipt_reuse(self):
        fixture.generate(self.workspace, self.njoy, self.root)
        run = fixture.verify(self.workspace, self.njoy)
        for material, (atom, neutron, count, _) in fixture.CASES.items():
            definition = tomllib.loads((run / "definitions" / f"{material}.toml").read_text())
            self.assertEqual(definition["material"]["atom_label"], atom)
            self.assertEqual(definition["sampling"]["n_samples"], count)
            self.assertEqual(definition["sampling"]["freeze_origin"], [True, False] if atom == "H" else True)
            self.assertEqual(definition["sources"]["ncmat"]["sha256"], fixture.digest(run / "inputs" / fixture.PE))
            self.assertEqual(definition["sources"]["neutron_endf"]["sha256"], fixture.digest(run / "inputs" / neutron))
            self.assertNotIn("leapr", definition["sources"])
        self.assertEqual(self.generate.call_count, 1)
        self.assertTrue(all(fixture.TARA_COMMIT in c.args[0][-1] for c in self.git.call_args_list[1:]))

    def test_source_and_runtime_changes_rejected(self):
        fixture.generate(self.workspace, self.njoy, self.root)
        run = fixture.verify(self.workspace, self.njoy)
        self.identity["generator_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "Stale fixture"):
            fixture.verify(self.workspace, self.njoy)
        self.identity["generator_sha256"] = "generator-a"
        (run / "inputs" / fixture.PE).write_text("different")
        with self.assertRaisesRegex(ValueError, "Stale fixture"):
            fixture.verify(self.workspace, self.njoy)

    def test_failure_invalidates_prior_receipt(self):
        fixture.generate(self.workspace, self.njoy, self.root)
        self.generate.side_effect = RuntimeError("native failure")
        with self.assertRaisesRegex(RuntimeError, "native failure"):
            fixture.generate(self.workspace, self.njoy, self.root)
        with self.assertRaisesRegex(ValueError, "Generate the private"):
            fixture.verify(self.workspace, self.njoy)

    def test_wrong_checkout_fails_before_generation(self):
        self.git.side_effect = None
        self.git.return_value = "wrong"
        with self.assertRaisesRegex(ValueError, "checkout must be at"):
            fixture.generate(self.workspace, self.njoy, self.root)
        self.generate.assert_not_called()

    def test_unrelated_receipt_preserved(self):
        self.workspace.mkdir()
        path = self.workspace / "fixture.json"
        path.write_text(json.dumps({"schema_version": 1, "run": "run-graphite"}))
        original = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "unrelated"):
            fixture.generate(self.workspace, self.njoy, self.root)
        self.assertEqual(path.read_bytes(), original)
        self.generate.assert_not_called()
