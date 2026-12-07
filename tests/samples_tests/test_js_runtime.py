"""Offline contracts for the managed JavaScript test runner."""

import hashlib
import io
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from tests.samples_tests import run_js_tests as runner


class ManagedJavaScriptTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name)
        self.stem = f"node-v{runner.NODE_VERSION}-linux-x64"
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:xz") as archive:
            info = tarfile.TarInfo(f"{self.stem}/bin/node")
            payload = b"test executable"
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        self.payload = data.getvalue()
        digest = hashlib.sha256(self.payload).hexdigest()
        for control in (patch.object(runner.sys, "platform", "linux"),
                        patch.object(runner.platform, "machine", return_value="x86_64"),
                        patch.dict(runner.ARCHIVES, {"x86_64": ("x64", digest)}, clear=True)):
            control.start()
            self.addCleanup(control.stop)

    def test_verified_download_and_offline_reuse(self):
        with patch.object(runner, "urlopen", return_value=io.BytesIO(self.payload)) as download:
            archive, stem = runner._archive(self.cache)
            self.assertEqual(stem, self.stem)
            self.assertEqual(archive.read_bytes(), self.payload)
            self.assertEqual(runner._archive(self.cache), (archive, stem))
            download.assert_called_once()
            self.assertTrue(download.call_args.args[0].startswith("https://nodejs.org/dist/"))

    def test_bad_download_and_corrupt_cache_fail_closed(self):
        with patch.object(runner, "urlopen", return_value=io.BytesIO(b"wrong")):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                runner._archive(self.cache)
        self.assertEqual(list(self.cache.iterdir()), [])
        (self.cache / f"{self.stem}.tar.xz").write_bytes(b"corrupt")
        with patch.object(runner, "urlopen") as download:
            with self.assertRaisesRegex(ValueError, "cache SHA-256 mismatch"):
                runner._archive(self.cache)
            download.assert_not_called()

    def test_exact_binary_and_test_exit_status(self):
        calls = []

        def process(command, **kwargs):
            binary = Path(command[0])
            self.assertEqual(binary.read_bytes(), b"test executable")
            self.assertTrue(binary.is_relative_to(self.cache))
            self.assertNotIn("NODE_OPTIONS", kwargs["env"])
            calls.append(command[1:])
            return subprocess.CompletedProcess(command, 0 if command[1] == "--version" else 7,
                                               stdout=f"v{runner.NODE_VERSION}\n")

        with (patch.object(runner, "urlopen", return_value=io.BytesIO(self.payload)),
              patch.object(runner.subprocess, "run", side_effect=process),
              patch.dict(runner.os.environ, {"NODE_OPTIONS": "--invalid"})):
            self.assertEqual(runner.run(self.cache), 7)
        self.assertEqual(calls, [["--version"], ["--test", "tests/samples_tests/test_request_backend.mjs"]])
        self.assertEqual(len(list(self.cache.iterdir())), 1)

    def test_unsupported_platform_fails_without_network(self):
        with (patch.object(runner.platform, "machine", return_value="unsupported"),
              patch.object(runner, "urlopen") as download):
            with self.assertRaisesRegex(RuntimeError, "support Linux/WSL"):
                runner._archive(self.cache)
            download.assert_not_called()

    def test_default_does_not_create_incomplete_scientific_runtime(self):
        default = self.cache / ".tara-local" / "test-runtime"
        with (patch.object(runner, "CACHE", default),
              patch.object(runner.sys, "argv", ["run_js_tests"]),
              patch.object(runner, "run") as execute,
              patch("sys.stderr", new=io.StringIO()),
              self.assertRaises(SystemExit) as failure):
            runner.main()
        self.assertEqual(failure.exception.code, 1)
        execute.assert_not_called()
        self.assertFalse(default.parent.exists())

    def test_explicit_ci_cache_does_not_need_scientific_runtime(self):
        with (patch.object(runner.sys, "argv", ["run_js_tests", "--cache", str(self.cache)]),
              patch.object(runner, "run", return_value=0) as execute):
            self.assertEqual(runner.main(), 0)
        execute.assert_called_once_with(self.cache.resolve())
