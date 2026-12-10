"""Temporary acquisition, content identity and safe failure, without network I/O."""
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.request import Request

from tara_samples._shared import source_inputs as inputs


PAYLOAD = b"synthetic scientific source bytes\n"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
URL = "https://example.invalid/evaluation.ncmat"


class Response(BytesIO):
    def __init__(self, content=PAYLOAD, url=URL):
        super().__init__(content)
        self.url = url

    def geturl(self):
        return self.url


class SourceInputsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.original = self.root / "evaluation.ncmat"
        self.original.write_bytes(PAYLOAD)

    def local(self, **changes):
        return inputs.parse_source({"library": "Fixture library", "path": str(self.original), **changes},
                                   base_dir=self.root)

    def remote(self, **changes):
        return inputs.parse_source({"library": "Fixture library", "url": URL, "sha256": DIGEST, **changes},
                                   base_dir=self.root)

    def assert_clean(self):
        self.assertEqual(list(self.workspace.iterdir()), [])
        self.assertEqual(self.original.read_bytes(), PAYLOAD)

    def test_relative_local_paths_and_observed_identity(self):
        spec = inputs.parse_source({"library": "Fixture", "path": self.original.name}, base_dir=self.root)
        self.assertEqual(spec.path, self.original)
        with patch.object(inputs, "_open_remote", side_effect=AssertionError("offline acquisition used network")):
            with inputs.acquire_sources({"ncmat": spec}, parent=self.workspace) as acquired:
                item = acquired["ncmat"]
                self.assertNotEqual(item.path, self.original)
                self.assertEqual(item.path.read_bytes(), PAYLOAD)
                self.assertEqual(item.provenance(), {"filename": self.original.name,
                    "nuclear_data_library": "Fixture", "sha256": DIGEST, "acquisition": "local"})
                self.assertNotIn(str(self.root), str(item.provenance()))
                saved = item.path
        self.assertFalse(saved.exists())
        self.assert_clean()

    def test_remote_and_local_snapshot_bytes_identical(self):
        with patch.object(inputs, "_open_remote", return_value=Response()) as fetch:
            with inputs.acquire_sources({"ncmat": self.remote(sha256=DIGEST.upper()),
                                        "neutron_endf": self.local()}, parent=self.workspace) as result:
                remote, local = result["ncmat"], result["neutron_endf"]
                self.assertEqual(remote.path.read_bytes(), local.path.read_bytes())
                self.assertEqual(remote.sha256, local.sha256)
                self.assertNotEqual(remote.path.parent, local.path.parent)
                self.assertEqual(remote.provenance()["url"], URL)
                self.assertEqual(remote.provenance()["acquisition"], "remote")
                self.assertNotIn("path", remote.provenance())
                fetch.assert_called_once_with(URL, inputs.DEFAULT_TIMEOUT)
        self.assert_clean()

    def test_partial_acquisition_cleanup_on_wrong_remote_digest(self):
        with patch.object(inputs, "_open_remote", return_value=Response(b"different")):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                with inputs.acquire_sources({"ncmat": self.local(), "neutron_endf": self.remote()},
                                            parent=self.workspace):
                    self.fail("Yielded inconsistent inputs")
        self.assert_clean()

    def test_wrong_local_digest(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            with inputs.acquire_sources({"ncmat": self.local(sha256="0" * 64)}, parent=self.workspace):
                self.fail("Yielded inconsistent local input")
        self.assert_clean()

    def test_caller_exception_cleans_all_snapshots(self):
        with self.assertRaisesRegex(RuntimeError, "scientific failure"):
            with inputs.acquire_sources({"ncmat": self.local()}, parent=self.workspace):
                raise RuntimeError("scientific failure")
        self.assert_clean()

    def test_remote_exception_and_empty_response_clean_up(self):
        for response, error in ((OSError("network unavailable"), OSError), (Response(b""), ValueError)):
            with self.subTest(error=error):
                with patch.object(inputs, "_open_remote", side_effect=response if isinstance(response, Exception) else None,
                                  return_value=response):
                    with self.assertRaises(error):
                        with inputs.acquire_sources({"ncmat": self.local(), "neutron_endf": self.remote()},
                                                    parent=self.workspace):
                            self.fail("Yielded failed acquisition")
                self.assert_clean()

    def test_size_limit_for_both_modes(self):
        for spec in (self.local(), self.remote()):
            with patch.object(inputs, "_open_remote", return_value=Response()):
                with self.assertRaisesRegex(ValueError, "byte limit"):
                    with inputs.acquire_sources({"ncmat": spec}, parent=self.workspace, max_bytes=1):
                        self.fail("Yielded oversized input")
            self.assert_clean()

    def test_reject_unsafe_local_types(self):
        link = self.root / "link.ncmat"
        link.symlink_to(self.original)
        empty = self.root / "empty.ncmat"
        empty.touch()
        for path, error in ((link, ValueError), (self.root, ValueError), (empty, ValueError),
                            (self.root / "missing.ncmat", FileNotFoundError)):
            with self.subTest(path=path):
                with self.assertRaises(error):
                    with inputs.acquire_sources({"ncmat": self.local(path=str(path))}, parent=self.workspace):
                        self.fail("Yielded invalid local input")
                self.assert_clean()

    def test_strict_declarations_and_filename_safety(self):
        for changes in ({"sha256": None}, {"sha256": "bad"}, {"path": "also-local"},
                        {"filename": "../escape"}, {"filename": ".."}, {"filename": "a\\b"},
                        {"library": ""}, {"unknown": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.remote(**changes)
        for url in ("http://example.invalid/file", "file:///etc/passwd", "https://a:b@example.invalid/file",
                    "https://example.invalid/file?secret=x", "https://example.invalid/file#frag",
                    "https://example.invalid:8000/file", "https://example.invalid/a%2Fb"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                self.remote(url=url)
        with self.assertRaises(ValueError):
            self.local(path="")

    def test_downgrade_redirect_rejected(self):
        handler = inputs._HTTPSRedirect()
        with self.assertRaises(ValueError):
            handler.redirect_request(Request(URL), None, 302, "Found", {}, "http://example.invalid/file")
        with patch.object(inputs, "_open_remote", return_value=Response(url="http://example.invalid/file")):
            with self.assertRaises(ValueError):
                with inputs.acquire_sources({"ncmat": self.remote()}, parent=self.workspace):
                    self.fail("Yielded non-HTTPS response")
        self.assert_clean()

    def test_reject_bad_roles_and_limits_before_io(self):
        for sources, options in (({"../outside": self.local()}, {}), ({}, {}),
                                 ({"ncmat": self.local()}, {"timeout": float("nan")}),
                                 ({"ncmat": self.local()}, {"max_bytes": 0})):
            with self.subTest(sources=sources, options=options), self.assertRaises(ValueError):
                with inputs.acquire_sources(sources, parent=self.workspace, **options):
                    self.fail("Yielded invalid request")
        self.assert_clean()


if __name__ == "__main__":
    unittest.main()
