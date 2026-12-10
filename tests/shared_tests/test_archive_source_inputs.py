"""Exercise exact member acquisition using real ZIP and TAR byte streams."""
import hashlib
from io import BytesIO
from pathlib import Path
import stat
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings
import zipfile

from tara_samples._shared import source_inputs as inputs

PAYLOAD = b"fixture nuclear evaluation\n"
MEMBER = "library/graphite.leapr"
URL = "https://example.invalid/library.zip"


def digest(value):
    return hashlib.sha256(value).hexdigest()


class Response(BytesIO):
    def geturl(self):
        return URL


def zip_bytes(entries):
    stream = BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        warnings.simplefilter("ignore", UserWarning)  # intentional duplicate fixture
        for name, value in entries:
            archive.writestr(name, value)
    return stream.getvalue()


def tar_bytes(entries, mode="w:gz"):
    stream = BytesIO()
    with tarfile.open(fileobj=stream, mode=mode) as archive:
        for name, value in entries:
            item = name if isinstance(name, tarfile.TarInfo) else tarfile.TarInfo(name)
            item.size = len(value)
            archive.addfile(item, BytesIO(value))
    return stream.getvalue()


class ArchiveSourceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def spec(self, archive, **changes):
        table = {"library": "fixture", "url": URL, "sha256": digest(PAYLOAD),
                 "archive_member": MEMBER, "archive_sha256": digest(archive), **changes}
        return inputs.parse_source(table, base_dir=self.root)

    def verify(self, archive, **changes):
        spec = self.spec(archive, **changes)
        with patch.object(inputs, "_open_remote", return_value=Response(archive)) as network:
            with inputs.acquire_sources({"leapr": spec}, parent=self.root) as acquired:
                item = acquired["leapr"]
                self.assertEqual(item.path.read_bytes(), PAYLOAD)
                self.assertEqual(item.sha256, digest(PAYLOAD))
                self.assertEqual(item.provenance(), {
                    "filename": spec.filename, "nuclear_data_library": "fixture",
                    "acquisition": "remote", "sha256": digest(PAYLOAD), "url": URL,
                    "archive_member": spec.archive_member, "archive_sha256": digest(archive)})
                self.assertEqual(list(item.path.parent.iterdir()), [item.path])
                saved = item.path
            network.assert_called_once_with(URL, inputs.DEFAULT_TIMEOUT)
        self.assertFalse(saved.exists())
        self.assertEqual(list(self.root.iterdir()), [])

    def reject(self, archive, message, *, max_bytes=inputs.DEFAULT_MAX_BYTES, **changes):
        spec = self.spec(archive, **changes)
        with patch.object(inputs, "_open_remote", return_value=Response(archive)):
            with self.assertRaisesRegex(ValueError, message):
                with inputs.acquire_sources({"leapr": spec}, parent=self.root, max_bytes=max_bytes):
                    self.fail("Invalid archive was accepted")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_zip_extracts_only_exact_member_and_discards_archive(self):
        data = zip_bytes([(MEMBER, PAYLOAD), ("other/graphite.leapr", b"wrong"), ("../../escape", b"ignored")])
        self.verify(data)
        self.verify(data, filename="renamed.leapr", archive_sha256=digest(data).upper())

    def test_tar_variants_and_literal_dot_prefix(self):
        for mode in ("w", "w:gz", "w:bz2", "w:xz"):
            with self.subTest(mode=mode):
                self.verify(tar_bytes([("./" + MEMBER, PAYLOAD), ("../../escape", b"ignored")], mode),
                            archive_member="./" + MEMBER)

    def test_archive_digest_checked_before_reading_members(self):
        data = zip_bytes([(MEMBER, PAYLOAD)])
        with patch.object(inputs, "_extract_zip", side_effect=AssertionError("archive read before checksum")):
            self.reject(data, "Archive SHA-256 mismatch", archive_sha256="0" * 64)

    def test_member_digest_checked_independently(self):
        self.reject(zip_bytes([(MEMBER, b"other")]), "SHA-256 mismatch for leapr")

    def test_missing_and_duplicate_members_rejected_for_both_formats(self):
        for pack in (zip_bytes, tar_bytes):
            with self.subTest(pack=pack):
                self.reject(pack([("elsewhere/graphite.leapr", PAYLOAD)]), "exactly once")
                self.reject(pack([(MEMBER, PAYLOAD), (MEMBER, PAYLOAD)]), "exactly once")

    def test_links_and_special_member_types_rejected(self):
        item = zipfile.ZipInfo(MEMBER)
        item.create_system = 3
        item.external_attr = (stat.S_IFLNK | 0o777) << 16
        self.reject(zip_bytes([(item, b"outside")]), "regular file")
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.DIRTYPE):
            item = tarfile.TarInfo(MEMBER)
            item.type = kind
            item.linkname = "elsewhere"
            self.reject(tar_bytes([(item, b"")]), "regular file")

    def test_archive_and_extracted_size_limits(self):
        small = zip_bytes([(MEMBER, PAYLOAD)])
        self.reject(small, "byte limit", max_bytes=len(small) - 1)
        large = zip_bytes([(MEMBER, b"x" * 8192)])
        self.reject(large, "byte limit", max_bytes=len(large))
        large = tar_bytes([(MEMBER, b"x" * 8192)])
        self.reject(large, "byte limit|scan limit", max_bytes=len(large))

    def test_tar_scan_limit_bounds_unselected_payload(self):
        data = tar_bytes([("unselected", b"x" * 8192), (MEMBER, PAYLOAD)])
        self.reject(data, "scan limit", max_bytes=len(data))

    def test_malformed_and_empty_archive_member(self):
        self.reject(b"not an archive", "Cannot read")
        for pack in (zip_bytes, tar_bytes):
            self.reject(pack([(MEMBER, b"")]), "empty")

    def test_declaration_requires_paired_fields_and_safe_exact_path(self):
        data = zip_bytes([(MEMBER, PAYLOAD)])
        for changes in ({"archive_member": None}, {"archive_sha256": None},
                        {"archive_sha256": "bad"}, {"sha256": None},
                        *({"archive_member": name} for name in ("../escape", "/absolute", "a/../b", "a//b", "C:/foo", "a\\b", "a/", "a/./b"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.spec(data, **changes)
        with self.assertRaisesRegex(ValueError, "remote URL"):
            inputs.parse_source({"library": "fixture", "path": "local.leapr",
                                 "archive_member": MEMBER, "archive_sha256": digest(data)}, base_dir=self.root)

    def test_failure_after_extraction_removes_snapshot(self):
        archive = zip_bytes([(MEMBER, PAYLOAD)])
        with patch.object(inputs, "_open_remote", return_value=Response(archive)):
            with self.assertRaisesRegex(RuntimeError, "scientific failure"):
                with inputs.acquire_sources({"leapr": self.spec(archive)}, parent=self.root):
                    raise RuntimeError("scientific failure")
        self.assertEqual(list(self.root.iterdir()), [])
