import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from tara_samples.selection.filter_samples import filter_samples


class FilterSamplesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "dataset"
        self.source.mkdir()
        for index in range(5):
            (self.source / f"sample-{index}.dat").write_bytes(bytes([index]))
        (self.source / ".hidden").touch()
        (self.source / "nested").mkdir()
        (self.source / "nested" / "sample.dat").touch()
        self.output = self.root / "subset.zip"

    def test_seeded_selection_preserves_files(self):
        second = self.root / "repeat.zip"
        filter_samples(self.source, 3, self.output, seed=42)
        filter_samples(self.source, 3, second, seed=42)
        with ZipFile(self.output) as archive, ZipFile(second) as repeated:
            names = archive.namelist()
            self.assertEqual(len(set(names)), 3)
            self.assertEqual(names, repeated.namelist())
            for name in names:
                self.assertTrue(name.startswith("sample-"))
                self.assertEqual(archive.read(name), (self.source / name).read_bytes())

    def test_rejects_invalid_counts_without_writing(self):
        for count in (0, 6):
            with self.subTest(count=count), self.assertRaises(ValueError):
                filter_samples(self.source, count, self.output)
        self.assertFalse(self.output.exists())

    def test_does_not_replace_existing_output(self):
        self.output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            filter_samples(self.source, 1, self.output)
        self.assertEqual(self.output.read_bytes(), b"existing")
