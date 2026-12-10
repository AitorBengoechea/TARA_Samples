"""Selective ZIP extraction using actual ZIP bytes and controlled HTTP responses."""
from dataclasses import replace
from io import BytesIO
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.request import Request

from tara_samples._shared import source_inputs as inputs
from .test_archive_source_inputs import digest, zip_bytes, MEMBER, PAYLOAD, URL


class Response(BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status = status
        self.headers = headers

    def geturl(self):
        return URL


class RangeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = zip_bytes([("large-unrelated", random.Random(42).randbytes(1024 * 1024)),
                                  (MEMBER, PAYLOAD)])
        self.spec = inputs.parse_source({"library": "fixture", "url": URL,
            "sha256": digest(PAYLOAD), "archive_member": MEMBER,
            "archive_sha256": digest(self.archive), "zip_ranges": True}, base_dir=self.root)
        self.requests = []

    def remote(self, request, timeout):
        if isinstance(request, str):
            self.requests.append(None)
            return Response(self.archive, 200, {})
        self.assertIsInstance(request, Request)
        self.assertEqual(request.get_header("Accept-encoding"), "identity")
        first, last = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        self.requests.append((first, last))
        if len(self.requests) > 1:
            self.assertEqual(request.get_header("If-range"), '"fixture"')
        return Response(self.archive[first:last + 1], 206, {
            "Content-Range": f"bytes {first}-{last}/{len(self.archive)}", "ETag": '"fixture"'})

    def test_selective_transfer_and_cleanup(self):
        with patch.object(inputs, "_open_remote", side_effect=self.remote):
            with inputs.acquire_sources({"leapr": self.spec}, parent=self.root) as sources:
                self.assertEqual(sources["leapr"].path.read_bytes(), PAYLOAD)
                self.assertTrue(sources["leapr"].provenance()["zip_ranges"])
                self.assertEqual(list(sources["leapr"].path.parent.iterdir()), [sources["leapr"].path])
        self.assertNotIn(None, self.requests)
        self.assertLess(sum(last - first + 1 for first, last in self.requests), len(self.archive) // 2)
        self.assertFalse(list(self.root.iterdir()))

    def test_unsupported_ranges_fall_back_to_full_digest_check(self):
        with patch.object(inputs, "_open_remote", side_effect=lambda *a: Response(self.archive, 200, {})) as remote:
            with inputs.acquire_sources({"leapr": self.spec}, parent=self.root) as sources:
                self.assertEqual(sources["leapr"].path.read_bytes(), PAYLOAD)
            self.assertEqual(remote.call_count, 2)
            with self.assertRaisesRegex(ValueError, "Archive SHA-256 mismatch"):
                with inputs.acquire_sources({"leapr": replace(self.spec, archive_sha256="0" * 64)}, parent=self.root):
                    self.fail("Unverified archive accepted")
        self.assertFalse(list(self.root.iterdir()))

    def test_member_digest_is_independent_of_archive_digest(self):
        with patch.object(inputs, "_open_remote", side_effect=self.remote):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for leapr"):
                with inputs.acquire_sources({"leapr": replace(self.spec, sha256="0" * 64)}, parent=self.root):
                    self.fail("Wrong member accepted")
        self.assertNotIn(None, self.requests)
        self.assertFalse(list(self.root.iterdir()))

    def test_invalid_partial_response_does_not_trigger_full_download(self):
        for change in ("size", "range", "etag", "encoding", "short", "status"):
            self.requests.clear()
            def invalid(request, timeout):
                result = self.remote(request, timeout)
                if len(self.requests) > 1:
                    if change == "size":
                        result.headers["Content-Range"] = result.headers["Content-Range"].split("/")[0] + f"/{len(self.archive)+1}"
                    elif change == "range":
                        result.headers["Content-Range"] = f"bytes 0-0/{len(self.archive)}"
                    elif change == "etag":
                        result.headers["ETag"] = '"changed"'
                    elif change == "encoding":
                        result.headers["Content-Encoding"] = "gzip"
                    elif change == "short":
                        result.truncate(0)
                    else:
                        result.status = 200
                return result
            with self.subTest(change=change), patch.object(inputs, "_open_remote", side_effect=invalid):
                with self.assertRaises(ValueError):
                    with inputs.acquire_sources({"leapr": self.spec}, parent=self.root):
                        self.fail("Invalid range accepted")
            self.assertNotIn(None, self.requests)
            self.assertFalse(list(self.root.iterdir()))

    def test_range_archive_size_bound(self):
        with patch.object(inputs, "_open_remote", side_effect=self.remote):
            with self.assertRaisesRegex(ValueError, "byte limit"):
                with inputs.acquire_sources({"leapr": self.spec}, parent=self.root, max_bytes=1024):
                    self.fail("Oversized archive accepted")
        self.assertFalse(list(self.root.iterdir()))

    def test_ranges_require_an_archive(self):
        with self.assertRaisesRegex(ValueError, "ZIP ranges require"):
            replace(self.spec, archive_member=None, archive_sha256=None)
