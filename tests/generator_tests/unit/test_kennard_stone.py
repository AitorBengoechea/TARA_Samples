"""Regression tests for scalable XS coverage selection without native engines."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import pdist, squareform

from dataset_generation.analysis import kennard_stone as ks
from dataset_generation.analysis.thermodynamic_definitions import PROPERTY_COLUMNS, TEMPERATURES_K
from dataset_generation.persistence.ensemble_property_store import EnsemblePropertyStore


def _properties(count=47):
    """Return deterministic synthetic property rows with distinct scales."""
    rng = np.random.default_rng(314)
    return rng.normal(size=(count, len(PROPERTY_COLUMNS))) * np.geomspace(
        1e-8, 1e8, len(PROPERTY_COLUMNS))


def _dense_control(values, temperature, count):
    """Compute the approved initialization and greedy rule with dense distances."""
    columns = [i for i, (_, t, _) in enumerate(PROPERTY_COLUMNS)
               if t is None or t == temperature]
    matrix = values[:, columns].astype(np.float64)
    standard = matrix.std(axis=0, ddof=0)
    active = np.any(matrix != matrix[:1], axis=0)
    scaled = np.zeros_like(matrix)
    scaled[:, active] = ((matrix[:, active] - matrix[:, active].mean(axis=0))
                         / standard[active])
    centroid = scaled.mean(axis=0)
    first = int(np.argmax(np.sum((scaled - centroid) ** 2, axis=1)))
    distances = squareform(pdist(scaled, metric="sqeuclidean"))
    selected = [first]
    while len(selected) < count:
        nearest = distances[:, selected].min(axis=1)
        nearest[selected] = -np.inf
        selected.append(int(np.argmax(nearest)))
    return np.sort(np.array(selected, dtype=np.int64)) + 1


class KennardStoneTests(unittest.TestCase):
    def test_existing_feature_column_order(self):
        for position, temperature in enumerate(TEMPERATURES_K):
            self.assertEqual(ks.feature_indices(temperature),
                             tuple(range(6)) + tuple(range(6 + 6 * position, 12 + 6 * position)))
        with self.assertRaisesRegex(ValueError, "characterization temperatures"):
            ks.feature_indices(298.0)

    def test_all_four_temperatures_match_dense_greedy_control(self):
        values = _properties()
        values[:, 2] = 1e20
        before = values.copy()
        result = ks.select_xs_sample_ids(values, 11)
        expected = np.stack([_dense_control(values, t, 11) for t in TEMPERATURES_K])
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(values, before)

    def test_temperature_specific_columns_do_not_affect_other_temperatures(self):
        values = _properties()
        first = ks.select_xs_sample_ids(values, 9)
        changed = values.copy()
        changed[:, 12:18] = np.random.default_rng(62).normal(size=(len(values), 6))
        second = ks.select_xs_sample_ids(changed, 9)
        np.testing.assert_array_equal(first[[0, 2, 3]], second[[0, 2, 3]])
        self.assertFalse(np.array_equal(first[1], second[1]))

    def test_feature_units_and_offsets_do_not_change_selection(self):
        values = _properties()
        scales = np.geomspace(1e-3, 1e3, len(PROPERTY_COLUMNS))
        offsets = np.geomspace(1e-7, 1e7, len(PROPERTY_COLUMNS))
        changed = (values + offsets) * scales
        np.testing.assert_array_equal(ks.select_xs_sample_ids(values, 12),
                                      ks.select_xs_sample_ids(changed, 12))

    def test_determinism_nested_selection_and_original_ids(self):
        values = _properties()
        small = ks.select_xs_sample_ids(values, 4)
        large = ks.select_xs_sample_ids(values, 14)
        np.testing.assert_array_equal(small, ks.select_xs_sample_ids(values, 4))
        for subset, extended in zip(small, large, strict=True):
            self.assertTrue(set(subset) <= set(extended))
            self.assertTrue(np.all(np.diff(extended) > 0))
            self.assertGreaterEqual(int(extended.min()), 1)
            self.assertLessEqual(int(extended.max()), len(values))

    def test_constant_and_tied_populations_choose_lowest_ids(self):
        values = np.full((9, len(PROPERTY_COLUMNS)), 1e150)
        result = ks.select_xs_sample_ids(values, 4)
        np.testing.assert_array_equal(result, np.tile(np.arange(1, 5), (4, 1)))
        values[:, 0] = [0, 0, 2, 2, 1, 1, 1, 1, 1]
        np.testing.assert_array_equal(ks.select_xs_sample_ids(values, 3),
                                      np.tile([1, 3, 5], (4, 1)))

    def test_singleton_and_requested_count_above_population(self):
        values = _properties(3)
        np.testing.assert_array_equal(ks.select_xs_sample_ids(values[:1], 50),
                                      np.ones((4, 1), dtype=np.int64))
        np.testing.assert_array_equal(ks.select_xs_sample_ids(values, 50),
                                      np.tile([1, 2, 3], (4, 1)))
        self.assertEqual(ks.select_xs_sample_ids(values, 1).shape, (4, 1))

    def test_large_and_subnormal_nonconstant_features(self):
        for extremes in ([-np.finfo(float).max, 0, np.finfo(float).max],
                         [0, np.nextafter(0.0, 1.0), 2 * np.nextafter(0.0, 1.0)]):
            with self.subTest(extremes=extremes):
                values = np.zeros((3, len(PROPERTY_COLUMNS)))
                values[:, 0] = extremes
                np.testing.assert_array_equal(ks.select_xs_sample_ids(values, 2),
                                              np.tile([1, 3], (4, 1)))

    def test_real_property_store_alignment_and_no_mutation(self):
        values = _properties()
        with tempfile.TemporaryDirectory() as directory:
            with EnsemblePropertyStore(len(values), len(PROPERTY_COLUMNS), directory) as store:
                store.append(values[:17])
                store.append(values[17:])
                view = store.values
                self.assertFalse(view.flags.writeable)
                np.testing.assert_array_equal(ks.select_xs_sample_ids(view, 11),
                                              ks.select_xs_sample_ids(values, 11))
                np.testing.assert_array_equal(view, values)
                del view

    def test_only_one_distance_per_candidate_is_evaluated_at_a_time(self):
        values = _properties()
        original = ks.cdist

        def checked(left, right, metric, *, out):
            self.assertEqual(left.shape, (len(values), 12))
            self.assertEqual(right.shape, (1, 12))
            self.assertEqual(out.shape, (len(values), 1))
            self.assertEqual(metric, "sqeuclidean")
            return original(left, right, metric, out=out)

        with patch.object(ks, "cdist", side_effect=checked) as distance:
            ks.select_xs_sample_ids(values, 8)
        self.assertEqual(distance.call_count, len(TEMPERATURES_K) * 8)

    def test_invalid_property_matrix_or_count_is_rejected(self):
        values = _properties()
        for count in (True, np.bool_(False), 0, -1, 1.5, "2"):
            with self.subTest(count=count), self.assertRaises(ValueError):
                ks.select_xs_sample_ids(values, count)
        for invalid in (values[:0], values[:, :-1], values.ravel(),
                        values.astype(complex), values.astype(object),
                        values.astype(np.float32), values.astype(np.int64)):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                ks.select_xs_sample_ids(invalid, 3)
        for bad in (np.nan, np.inf, -np.inf):
            invalid = values.copy()
            invalid[-1, -1] = bad
            for count in (3, len(values)):
                with self.subTest(bad=bad, count=count), self.assertRaisesRegex(ValueError, "finite"):
                    ks.select_xs_sample_ids(invalid, count)
