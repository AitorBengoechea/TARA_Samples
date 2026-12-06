import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import stats

from dataset_generation.analysis.ensemble_statistics import (
    PERCENTILE_LEVELS,
    DEFAULT_HISTOGRAM_BINS,
    histogram_property,
    histogram_ensemble,
    summarize_ensemble,
    summarize_property,
)


class EnsembleStatisticsTests(unittest.TestCase):
    def test_population_moments_and_empirical_percentiles(self):
        result = summarize_property([1., 2., 3., 4.], 2.)
        physical = result["physical"]
        relative = result["relative_percent"]
        self.assertEqual(physical["count"], 4)
        self.assertEqual(physical["mean"], 2.5)
        self.assertAlmostEqual(physical["variance"], 1.25)
        self.assertAlmostEqual(physical["standard_deviation"], np.sqrt(1.25))
        self.assertAlmostEqual(physical["skewness"], 0.)
        self.assertAlmostEqual(physical["excess_kurtosis"], -1.36)
        self.assertEqual(physical["minimum"], 1.)
        self.assertEqual(physical["maximum"], 4.)
        self.assertEqual(physical["median"], 2.5)
        self.assertEqual(physical["percentile_levels"], list(PERCENTILE_LEVELS))
        np.testing.assert_allclose(physical["percentiles"],
                                   np.percentile([1., 2., 3., 4.], PERCENTILE_LEVELS))
        self.assertEqual(relative["mean"], 25.)
        self.assertAlmostEqual(relative["variance"], 3125.)
        self.assertEqual(relative["minimum"], -50.)
        self.assertEqual(relative["maximum"], 100.)

    def test_asymmetric_population_matches_scipy(self):
        values = np.array([0., 0., 3.])
        result = summarize_property(values, 1.)["physical"]
        self.assertAlmostEqual(result["skewness"], 1 / np.sqrt(2))
        self.assertAlmostEqual(result["excess_kurtosis"], -1.5)
        rng = np.random.default_rng(42)
        values = rng.lognormal(size=10003)
        result = summarize_property(values, 1.)["physical"]
        self.assertAlmostEqual(result["mean"], np.mean(values), places=12)
        self.assertAlmostEqual(result["standard_deviation"], np.std(values), places=12)
        self.assertAlmostEqual(result["variance"], np.var(values), places=12)
        self.assertAlmostEqual(result["skewness"], stats.skew(values, bias=True), places=12)
        self.assertAlmostEqual(result["excess_kurtosis"],
                               stats.kurtosis(values, fisher=True, bias=True), places=11)

    def test_negative_reference_preserves_deviation_direction(self):
        result = summarize_property([-0.2, -0.1, 0.0], -0.1)
        relative = result["relative_percent"]
        self.assertAlmostEqual(relative["minimum"], -100.)
        self.assertAlmostEqual(relative["maximum"], 100.)
        self.assertAlmostEqual(relative["median"], 0.)

    def test_zero_reference_has_no_percentage_distribution(self):
        for reference in (0., -0.):
            result = summarize_property([-1., 2.], reference)
            self.assertIsNone(result["relative_percent"])
            self.assertEqual(result["physical"]["mean"], 0.5)

    def test_small_nonzero_reference_is_not_thresholded(self):
        result = summarize_property([0., 2e-15], 1e-15)
        relative = result["relative_percent"]
        self.assertAlmostEqual(relative["minimum"], -100.)
        self.assertAlmostEqual(relative["maximum"], 100.)

    def test_constant_and_singleton_populations(self):
        for values in ([0.1], [0.1] * 1001):
            result = summarize_property(values, 0.1)
            for key, expected in (("physical", 0.1), ("relative_percent", 0.)):
                summary = result[key]
                self.assertEqual(summary["mean"], expected)
                self.assertEqual(summary["standard_deviation"], 0.)
                self.assertEqual(summary["variance"], 0.)
                self.assertIsNone(summary["skewness"])
                self.assertIsNone(summary["excess_kurtosis"])
                self.assertEqual(summary["percentiles"], [expected] * 13)
            json.dumps(result, allow_nan=False)

    def test_large_common_baseline_preserves_dispersion(self):
        values = np.array([1e16, 1e16 + 2.])
        summary = summarize_property(values, 1e16)["physical"]
        self.assertEqual(summary["variance"], 1.)
        self.assertEqual(summary["standard_deviation"], 1.)
        self.assertEqual(summary["skewness"], 0.)
        self.assertEqual(summary["excess_kurtosis"], -2.)

    def test_column_order_and_memmap_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "values.dat"
            values = np.memmap(path, dtype=np.float64, mode="w+", shape=(4, 3))
            expected = np.array([[1., -2., 3.], [2., -1., 6.],
                                 [3., 0., 9.], [4., 1., 12.]])
            values[:] = expected
            values.flush()
            del values
            values = np.memmap(path, dtype=np.float64, mode="r", shape=(4, 3))
            refs = np.array([2., -1., 0.])
            result = summarize_ensemble(values, refs)
            self.assertEqual(result, [summarize_property(expected[:, i], refs[i])
                                      for i in range(3)])
            np.testing.assert_array_equal(values, expected)
            np.testing.assert_array_equal(refs, [2., -1., 0.])
            json.dumps(result, allow_nan=False)
            del values

    def test_invalid_values_rejected(self):
        for values in ([], [1., np.nan], [np.inf], [1 + 0j], [True],
                       ["1"], [[1., 2.]], 1.):
            with self.subTest(values=values), self.assertRaises(ValueError):
                summarize_property(values, 1.)
        for reference in (np.nan, np.inf, [1.], 1j, True, "1"):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                summarize_property([1., 2.], reference)

    def test_invalid_matrix_rejected(self):
        for values, reference in ((np.empty((0, 2)), [1., 2.]),
                                  (np.empty((2, 0)), []),
                                  ([[1., 2.]], [1.]),
                                  ([[1., np.nan]], [1., 2.]),
                                  ([1., 2.], [1., 2.])):
            with self.subTest(values=values), self.assertRaises(ValueError):
                summarize_ensemble(values, reference)

    def test_unrepresentable_stats_rejected(self):
        with self.assertRaises(ValueError):
            summarize_property([1., 2.], 1e-310)
        with self.assertRaises(ValueError):
            summarize_property([-1e200, 1e200], 1.)


class EnsembleHistogramTests(unittest.TestCase):
    def test_default_resolution_and_full_range(self):
        rng = np.random.default_rng(42)
        values = np.r_[rng.normal(size=10001), -25., 35.]
        result = histogram_property(values, 2.)
        edges = np.asarray(result["physical_bin_edges"])
        counts = result["counts"]
        self.assertEqual(DEFAULT_HISTOGRAM_BINS, 200)
        self.assertEqual(result["n_bins"], 200)
        self.assertEqual(result["requested_n_bins"], 200)
        self.assertEqual(edges.shape, (201,))
        self.assertEqual(edges[0], -25.)
        self.assertEqual(edges[-1], 35.)
        np.testing.assert_allclose(np.diff(edges), 60. / 200)
        np.testing.assert_array_equal(counts, np.histogram(values, edges)[0])
        self.assertEqual(sum(counts), values.size)
        self.assertEqual(result["count"], values.size)
        self.assertFalse(result["degenerate"])
        self.assertTrue(all(isinstance(x, int) for x in counts))
        json.dumps(result, allow_nan=False)

    def test_bin_boundary_assignment_and_inclusive_maximum(self):
        result = histogram_property([0., 0.5, 1., 1., 1.5, 2.], 1., n_bins=2)
        self.assertEqual(result["physical_bin_edges"], [0., 1., 2.])
        self.assertEqual(result["counts"], [2, 4])
        self.assertEqual(result["relative_percent_bin_edges"], [-100., 0., 100.])

    def test_relative_edges_share_physical_counts(self):
        values = [-4., -3., -2., -1., 0.]
        result = histogram_property(values, -2., n_bins=4)
        self.assertEqual(result["relative_percent_bin_edges"], [-100., -50., 0., 50., 100.])
        self.assertEqual(result["counts"], [1, 1, 1, 2])
        for ref in (0., -0.):
            physical = histogram_property(values, ref, n_bins=4)
            self.assertIsNone(physical["relative_percent_bin_edges"])
            self.assertEqual(physical["counts"], result["counts"])

    def test_near_zero_nonzero_reference(self):
        result = histogram_property([0., 1e-15, 2e-15], 1e-15, n_bins=2)
        np.testing.assert_allclose(result["relative_percent_bin_edges"], [-100., 0., 100.])
        self.assertEqual(result["counts"], [1, 2])

    def test_constant_and_singleton_are_point_masses(self):
        for values in ([3.], [3.] * 1000):
            result = histogram_property(values, 2.)
            self.assertTrue(result["degenerate"])
            self.assertEqual(result["requested_n_bins"], 200)
            self.assertEqual(result["n_bins"], 1)
            self.assertEqual(result["physical_bin_edges"], [3., 3.])
            self.assertEqual(result["relative_percent_bin_edges"], [50., 50.])
            self.assertEqual(result["counts"], [len(values)])
            self.assertEqual(result["count"], len(values))
            json.dumps(result, allow_nan=False)
        self.assertIsNone(histogram_property([0.], 0.)["relative_percent_bin_edges"])

    def test_memmap_and_column_order(self):
        expected = np.array([[1., -2., 3.], [2., -1., 3.], [3., 0., 3.]])
        refs = np.array([2., -1., 0.])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "histogram.dat"
            values = np.memmap(path, dtype=np.float64, mode="w+", shape=expected.shape)
            values[:] = expected
            values.flush()
            del values
            values = np.memmap(path, dtype=np.float64, mode="r", shape=expected.shape)
            result = histogram_ensemble(values, refs, n_bins=4)
            self.assertEqual(result, [histogram_property(expected[:, i], refs[i], n_bins=4)
                                      for i in range(3)])
            np.testing.assert_array_equal(values, expected)
            np.testing.assert_array_equal(refs, [2., -1., 0.])
            del values

    def test_invalid_inputs(self):
        for values in ([], [np.nan], [np.inf], [1j], [True], ["1"], [[1.]], 1.):
            with self.subTest(values=values), self.assertRaises(ValueError):
                histogram_property(values, 1.)
        for ref in (np.nan, np.inf, [1.], 1j, True, "1"):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                histogram_property([1., 2.], ref)
        for n_bins in (0, -1, 2., True, np.bool_(True), "2"):
            with self.subTest(n_bins=n_bins), self.assertRaises(ValueError):
                histogram_property([1., 2.], 1., n_bins=n_bins)
        for values, refs in ((np.empty((0, 2)), [1., 2.]),
                             (np.empty((2, 0)), []), ([[1., 2.]], [1.]),
                             ([[1., np.nan]], [1., 2.]), ([1., 2.], [1., 2.])):
            with self.subTest(values=values), self.assertRaises(ValueError):
                histogram_ensemble(values, refs)

    def test_unrepresentable_edges_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "Physical histogram edges"):
            histogram_property([1e16, 1e16 + 2.], 1e16)
        with self.assertRaisesRegex(ValueError, "Relative histogram edges"):
            histogram_property([1., 2.], 1e20)
        with self.assertRaisesRegex(ValueError, "cannot be represented"):
            histogram_property([1., 2.], 1e-310)


if __name__ == "__main__":
    unittest.main()
