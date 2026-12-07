import errno
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dataset_generation.persistence.ensemble_property_store import EnsemblePropertyStore
from dataset_generation.analysis.ensemble_statistics import (
    histogram_ensemble, summarize_ensemble,
)


class EnsemblePropertyStoreTests(unittest.TestCase):
    def test_append_order_capacity_and_exact_values(self):
        with tempfile.TemporaryDirectory() as directory:
            first = np.arange(60, dtype=np.float64).reshape(2, 30) / 7
            second = -first[:1].copy()
            before = first.copy()
            with EnsemblePropertyStore(5, 30, directory) as store:
                self.assertEqual(store.values.shape, (0, 30))
                self.assertEqual(store.capacity_bytes, 1200)
                self.assertEqual(next(Path(directory).iterdir()).stat().st_size, 1200)
                store.append(first)
                store.append(np.empty((0, 30)))
                store.append(second)
                self.assertEqual(store.count, 3)
                self.assertEqual(store.values.dtype, np.float64)
                self.assertEqual(store.values.strides, (8, 40))
                self.assertTrue(store.values[:, 0].flags.c_contiguous)
                self.assertFalse(store.values.flags.writeable)
                np.testing.assert_array_equal(store.values, np.vstack([first, second]))
                np.testing.assert_array_equal(first, before)
                with self.assertRaises(ValueError):
                    store.values[0, 0] = 123
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_invalid_batches_do_not_change_count_or_previous_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            with EnsemblePropertyStore(2, 2, directory) as store:
                store.append([[1., 2.]])
                for batch in ([1., 2.], [[1.]], [[1., np.nan]],
                              [[np.inf, 2.]], [[1j, 2]], [["1", "2"]],
                              [[True, False]], [[3., 4.], [5., 6.]]):
                    with self.subTest(batch=batch), self.assertRaises(ValueError):
                        store.append(batch)
                    self.assertEqual(store.count, 1)
                    np.testing.assert_array_equal(store.values, [[1., 2.]])
                store.append([[3, 4]])
                np.testing.assert_array_equal(store.values, [[1., 2.], [3., 4.]])

    def test_cleanup_on_exception_and_single_use(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EnsemblePropertyStore(2, 2, directory)
            with self.assertRaises(RuntimeError):
                store.append([[1., 2.]])
            with self.assertRaisesRegex(ValueError, "scientific failure"):
                with store:
                    store.append([[1., 2.]])
                    raise ValueError("scientific failure")
            self.assertEqual(list(Path(directory).iterdir()), [])
            with self.assertRaises(RuntimeError):
                _ = store.values
            with self.assertRaises(RuntimeError):
                with store:
                    pass
            store.close()

    def test_independent_stores(self):
        with tempfile.TemporaryDirectory() as directory:
            with EnsemblePropertyStore(2, 2, directory) as first:
                first.append([[1., 2.]])
                with EnsemblePropertyStore(2, 2, directory) as second:
                    second.append([[3., 4.]])
                    self.assertEqual(len(list(Path(directory).iterdir())), 2)
                    np.testing.assert_array_equal(first.values, [[1., 2.]])
                    np.testing.assert_array_equal(second.values, [[3., 4.]])
                self.assertEqual(len(list(Path(directory).iterdir())), 1)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_capacity_validation_and_insufficient_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            for rows, cols in [(0, 2), (-1, 2), (1.5, 2), (True, 2), (2, 0),
                               (2, False), (2**63, 30)]:
                with self.subTest(rows=rows, cols=cols), self.assertRaises(ValueError):
                    EnsemblePropertyStore(rows, cols, directory)
            with patch("dataset_generation.persistence.ensemble_property_store.shutil.disk_usage") as usage:
                usage.return_value.free = 31
                with self.assertRaisesRegex(OSError, "needs 32 bytes"):
                    with EnsemblePropertyStore(2, 2, directory):
                        pass
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_allocation_failure_cleans_up(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("dataset_generation.persistence.ensemble_property_store._allocate_file",
                       side_effect=OSError(errno.ENOSPC, "disk full")):
                with self.assertRaisesRegex(OSError, "Cannot reserve 32 bytes"):
                    with EnsemblePropertyStore(2, 2, directory):
                        pass
            self.assertEqual(list(Path(directory).iterdir()), [])
            with patch("dataset_generation.persistence.ensemble_property_store.np.memmap",
                       side_effect=ValueError("mapping failure")):
                with self.assertRaisesRegex(ValueError, "mapping failure"):
                    with EnsemblePropertyStore(2, 2, directory):
                        pass
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_allocation_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("dataset_generation.persistence.ensemble_property_store.os.posix_fallocate",
                       side_effect=OSError(errno.EOPNOTSUPP, "unsupported"), create=True):
                with EnsemblePropertyStore(20000, 30, directory) as store:
                    self.assertEqual(next(Path(directory).iterdir()).stat().st_size,
                                     store.capacity_bytes)
                    store.append(np.ones((2, 30)))
                    np.testing.assert_array_equal(store.values, np.ones((2, 30)))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_statistics_and_histograms_match_in_memory_population(self):
        rng = np.random.default_rng(42)
        data = rng.normal(size=(1000, 30))
        reference = np.linspace(-1, 1, 30)
        reference[0] = 0
        with tempfile.TemporaryDirectory() as directory:
            with EnsemblePropertyStore(1100, 30, directory) as store:
                for start in range(0, len(data), 64):
                    store.append(data[start:start+64])
                actual = summarize_ensemble(store.values, reference)
                expected = summarize_ensemble(data, reference)
                self.assertEqual(actual, expected)
                actual_hist = histogram_ensemble(store.values, reference)
                expected_hist = histogram_ensemble(data, reference)
                for a, b in zip(actual_hist, expected_hist):
                    self.assertEqual(a.keys(), b.keys())
                    for key in a:
                        if isinstance(a[key], np.ndarray):
                            np.testing.assert_array_equal(a[key], b[key])
                        else:
                            self.assertEqual(a[key], b[key])
            self.assertEqual(list(Path(directory).iterdir()), [])

    @unittest.skipUnless(os.name == "posix", "POSIX unlink semantics required")
    def test_borrowed_view_does_not_force_unsafe_unmapping(self):
        with tempfile.TemporaryDirectory() as directory:
            with EnsemblePropertyStore(2, 2, directory) as store:
                store.append([[1., 2.]])
                view = store.values
            self.assertEqual(list(Path(directory).iterdir()), [])
            # Although callers should release borrowed views before closing,
            # accidental retention must not cause a dangling memory pointer.
            np.testing.assert_array_equal(view, [[1., 2.]])
            del view


if __name__ == "__main__":
    unittest.main()
