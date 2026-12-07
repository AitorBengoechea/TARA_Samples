"""Exercise catalogue publication and rollback with synthetic compact HDF5."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dataset_generation.persistence import manifest, publication
from tests.generator_tests.fixtures.compact import make_file


class PublicationTransactionTests(unittest.TestCase):
    """Check selected publication on successful and ordinary failure paths."""

    def setUp(self):
        """Stage a replacement and a new material over a valid publication."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.staging = self.output / ".stage"
        self.staging.mkdir()
        self.graphite = self.output / "graphite.h5"
        self.water = self.output / "water.h5"
        self.runs = [(path.stem, None, {}, path) for path in (self.graphite, self.water)]
        make_file(self.graphite, ("njoy",), n_samples=2)
        make_file(self.staging / self.graphite.name, ("njoy",), n_samples=3)
        make_file(self.staging / self.water.name, ("njoy",), n_samples=4)
        self.original_graphite = self.graphite.read_bytes()
        self.catalogue = manifest.write_manifest(self.output)
        self.original_catalogue = self.catalogue.read_bytes()

    def _publish(self):
        """Run the selected-material transaction with a real catalogue refresh."""
        selected = tuple(run[0] for run in self.runs)
        publication.publish_all(self.runs, self.staging, lambda: manifest.write_manifest(
            self.output, required_materials=selected))

    def _assert_rolled_back(self, *, had_catalogue: bool = True):
        """Check the prior bytes, prior absence, and temporary-file cleanup.

        Parameters
        ----------
        had_catalogue : bool, optional
            Whether the original publication included a catalogue file.
        """
        self.assertEqual(self.graphite.read_bytes(), self.original_graphite)
        self.assertFalse(self.water.exists())
        if had_catalogue:
            self.assertEqual(self.catalogue.read_bytes(), self.original_catalogue)
        else:
            self.assertFalse(self.catalogue.exists())
        self.assertFalse(list(self.output.glob(".manifest-*.tmp")))
        self.assertFalse(list(self.output.glob(".publication-recovery-*")))

    def test_selected_read_failure_restores_old_files_and_catalogue(self):
        """Fail closed when an already-replaced selected HDF5 cannot be read."""
        def fail_inspection(path, material):
            """Inject the error after both selected datasets reach their destinations."""
            self.assertTrue(self.water.is_file())
            self.assertNotEqual(self.graphite.read_bytes(), self.original_graphite)
            raise OSError("selected read failure")

        with patch.object(manifest, "_dataset_summary", side_effect=fail_inspection):
            with self.assertRaisesRegex(RuntimeError, "selected material graphite: selected read failure"):
                self._publish()
        self._assert_rolled_back()

    def test_missing_selected_entry_keeps_absent_catalogue(self):
        """Catch a selected file missed by enumeration and preserve prior absence."""
        self.catalogue.unlink()
        with patch.object(Path, "glob", return_value=[self.graphite]):
            with self.assertRaisesRegex(RuntimeError, "Missing selected materials in catalogue: water"):
                self._publish()
        self._assert_rolled_back(had_catalogue=False)

    def test_serialization_failure_preserves_previous_catalogue(self):
        """Discard partial JSON and restore datasets after serialization failure."""
        def fail_serialization(catalog, stream, **kwargs):
            """Leave partial content in the temporary catalogue before failing."""
            stream.write('{"materials": [')
            raise ValueError("serialization failure")

        with patch.object(manifest.json, "dump", side_effect=fail_serialization):
            with self.assertRaisesRegex(ValueError, "serialization failure"):
                self._publish()
        self._assert_rolled_back()

    def test_catalogue_replace_failure_preserves_previous_state(self):
        """Restore datasets if the atomic catalogue replacement fails."""
        replace = os.replace

        def fail_catalogue_replace(source, destination):
            """Fail at the final catalogue replacement only."""
            if destination == self.catalogue:
                raise OSError("catalogue replacement failure")
            replace(source, destination)

        with patch.object(manifest.os, "replace", side_effect=fail_catalogue_replace):
            with self.assertRaisesRegex(OSError, "catalogue replacement failure"):
                self._publish()
        self._assert_rolled_back()

    def test_partial_dataset_replacement_rolls_back(self):
        """Restore the first file when the second dataset cannot be replaced."""
        replace = os.replace

        def fail_second_replace(source, destination):
            """Reject the new material after the first replacement succeeds."""
            if destination == self.water:
                raise OSError("second dataset replacement failure")
            replace(source, destination)

        with patch.object(publication.os, "replace", side_effect=fail_second_replace):
            with self.assertRaisesRegex(OSError, "second dataset replacement failure"):
                self._publish()
        self._assert_rolled_back()

    def test_unrelated_read_failure_does_not_prevent_publication(self):
        """Publish both selected materials and keep the unreadable file untouched."""
        unrelated = self.output / "legacy.h5"
        unrelated.write_bytes(b"unrelated legacy bytes")
        with patch.object(Path, "unlink", side_effect=OSError("unexpected post-commit unlink")):
            self._publish()

        entries = json.loads(self.catalogue.read_text())["materials"]
        self.assertEqual([(entry["material_id"], entry["n_samples"]) for entry in entries],
                         [("graphite", 3), ("water", 4)])
        self.assertEqual(unrelated.read_bytes(), b"unrelated legacy bytes")
        self.assertFalse(list(self.output.glob(".manifest-*.tmp")))
        self.assertFalse(list(self.output.glob(".publication-recovery-*")))

    def test_failed_restore_preserves_backup_and_restores_other_files(self):
        """Attempt every restoration and keep failed backups outside staging."""
        silicon = self.output / "silicon.h5"
        make_file(silicon, ("njoy",), n_samples=2)
        original_silicon = silicon.read_bytes()
        make_file(self.staging / silicon.name, ("njoy",), n_samples=5)
        self.runs.append(("silicon", None, {}, silicon))
        original_catalogue = manifest.write_manifest(self.output).read_bytes()
        replace = os.replace

        def fail_silicon_restore(source, destination):
            """Fail only when restoring silicon from its recovery hard link."""
            if destination == silicon and source != self.staging / silicon.name:
                raise OSError("silicon restoration failure")
            replace(source, destination)

        with (patch.object(manifest, "_dataset_summary", side_effect=OSError("publication read failure")),
              patch.object(publication.os, "replace", side_effect=fail_silicon_restore)):
            with self.assertRaisesRegex(RuntimeError, "Publication rollback failed.*silicon restoration failure") as caught:
                self._publish()
        self.assertIn("publication read failure", str(caught.exception.__cause__))
        self.staging.rmdir()
        recovery, = self.output.glob(".publication-recovery-*")
        self.assertIn(str(recovery), str(caught.exception))
        self.assertEqual((recovery / silicon.name).read_bytes(), original_silicon)
        self.assertEqual(self.graphite.read_bytes(), self.original_graphite)
        self.assertFalse(self.water.exists())
        self.assertEqual(self.catalogue.read_bytes(), original_catalogue)
