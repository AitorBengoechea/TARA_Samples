"""Independent tests of the streaming thermodynamic uniqueness index."""
import unittest

import numpy as np

from dataset_generation.sampling_engine.duplicate_index import ThermodynamicDuplicateIndex
from dataset_generation.analysis.duplicate_descriptors import PROPERTY_NAMES, RELATIVE_TOLERANCE


class ThermodynamicDuplicateIndexTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.array([1., 2., 3., 4., 5., -6., 7., 8., 9., 10.])
        self.index = ThermodynamicDuplicateIndex()

    def test_reference_and_all_ten_properties(self):
        self.assertEqual(len(PROPERTY_NAMES), 10)
        self.assertTrue(self.index.add_if_unique(self.reference))
        self.assertFalse(self.index.add_if_unique(self.reference.copy()))
        self.assertFalse(self.index.add_if_unique(self.reference * (1 + 0.9e-8)))
        for column in range(10):
            changed = self.reference.copy()
            changed[column] *= 1 + 1.1e-8
            self.assertTrue(self.index.add_if_unique(changed), msg=f"column {column}")
            self.assertFalse(self.index.add_if_unique(changed))
        self.assertEqual(len(self.index), 11)

    def test_relative_boundary_symmetry_and_nontransitivity(self):
        a = self.reference.copy()
        b = a * (1 + 0.75e-8)
        c = a * (1 + 1.5e-8)
        self.assertTrue(self.index.add_if_unique(a))
        self.assertFalse(self.index.add_if_unique(b))
        self.assertTrue(self.index.add_if_unique(c))
        reverse = ThermodynamicDuplicateIndex()
        self.assertTrue(reverse.add_if_unique(b))
        self.assertFalse(reverse.add_if_unique(a))
        self.assertFalse(reverse.add_if_unique(c))
        self.assertEqual(len(reverse), 1)

    def test_zero_sign_and_extreme_scales(self):
        a = np.array([0., -0., 1e-300, -1e-300, 1e300, -1e300,
                      np.nextafter(0., 1.), -1., 1., 1.])
        self.assertTrue(self.index.add_if_unique(a))
        b = a.copy()
        b[:2] = [-0., 0.]
        b[2:6] *= 1 + 0.5e-8
        self.assertFalse(self.index.add_if_unique(b))
        for column, value in [(0, 1e-300), (3, 1e-300), (6, np.nextafter(a[6], 1.)), (7, 1.)]:
            changed = a.copy()
            changed[column] = value
            self.assertTrue(self.index.add_if_unique(changed))
        self.assertEqual(len(self.index), 5)

    def test_invalid_values_do_not_change_index(self):
        self.assertTrue(self.index.add_if_unique(self.reference))
        for invalid in [np.ones(9), np.ones((1, 10)), np.ones(10, dtype=complex),
                        np.full(10, np.nan), np.full(10, np.inf)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.index.add_if_unique(invalid)
        self.assertEqual(len(self.index), 1)

    def test_tree_merges_and_tolerance_boundaries_against_brute_force(self):
        rng = np.random.default_rng(42)
        # Nine coordinates are constant: an index on only the first
        # property would have to compare all previously accepted vectors.
        base = np.tile(self.reference, (700, 1))
        base[:, -1] *= 1 + np.arange(len(base)) * 4e-8
        candidates = [row for row in base]
        for i in rng.integers(0, len(base), size=400):
            changed = base[i].copy()
            changed[-1] *= 1 + rng.choice([-1, 1]) * rng.choice([.5e-8, .999e-8, 1.001e-8, 1.5e-8])
            candidates.append(changed)
        rng.shuffle(candidates)
        accepted = []
        for candidate in candidates:
            if accepted:
                rows = np.asarray(accepted)
                equal = np.all(np.abs(rows - candidate) <= RELATIVE_TOLERANCE *
                               np.maximum(np.abs(rows), np.abs(candidate)), axis=1)
                expected = not np.any(equal)
            else:
                expected = True
            self.assertEqual(self.index.add_if_unique(candidate), expected)
            if expected:
                accepted.append(candidate.copy())
        self.assertGreater(len(accepted), 512)
        self.assertEqual(len(self.index), len(accepted))
        self.assertGreaterEqual(sum(block is not None for block in self.index._blocks), 1)
        for candidate in accepted[::17]:
            self.assertFalse(self.index.add_if_unique(candidate))

    def test_batch_nontransitivity_and_existing_reference(self):
        a = self.reference.copy()
        b = a * (1 + 0.75e-8)
        c = a * (1 + 1.5e-8)
        self.assertTrue(self.index.add_if_unique(a))
        np.testing.assert_array_equal(self.index.add_batch_if_unique([b, c, c, a]),
                                      [False, True, False, False])
        self.assertEqual(len(self.index), 2)
        self.assertFalse(self.index.add_if_unique(c))
        other = ThermodynamicDuplicateIndex()
        np.testing.assert_array_equal(other.add_batch_if_unique([b, a, c]),
                                      [True, False, False])

    def test_batch_matches_scalar_across_chunks_and_tree_merges(self):
        rng = np.random.default_rng(42)
        base = np.tile(self.reference, (1100, 1))
        base[:, -1] *= 1 + np.arange(len(base)) * 4e-8
        nearby = base[rng.integers(len(base), size=700)].copy()
        nearby[:, -1] *= 1 + rng.choice([-1, 1], len(nearby)) * rng.choice(
            [0., .5e-8, .999e-8, 1.001e-8, 1.5e-8], len(nearby))
        rows = np.concatenate((base, nearby))
        rng.shuffle(rows)
        scalar = ThermodynamicDuplicateIndex()
        scalar.add_if_unique(self.reference)
        expected = np.array([scalar.add_if_unique(row) for row in rows])
        for batch_size in (1, 64, 127, 128, 512, 1024, len(rows)):
            with self.subTest(batch_size=batch_size):
                index = ThermodynamicDuplicateIndex()
                index.add_if_unique(self.reference)
                result = np.concatenate([index.add_batch_if_unique(rows[i:i+batch_size])
                                         for i in range(0, len(rows), batch_size)])
                np.testing.assert_array_equal(result, expected)
                self.assertEqual(len(index), len(scalar))
                for row in rows[expected][::37]:
                    self.assertFalse(index.add_if_unique(row))

    def test_batch_invalid_input_and_extreme_values(self):
        a = np.array([0., -0., 1e-300, -1e-300, 1e300, -1e300,
                      np.nextafter(0., 1.), -1., 1., 1.])
        b = a.copy()
        b[:2] = [-0., 0.]
        b[2:6] *= 1 + .5e-8
        c = a.copy()
        c[6] = np.nextafter(a[6], 1.)
        d = a.copy()
        d[3] = abs(d[3])
        np.testing.assert_array_equal(self.index.add_batch_if_unique([a, b, c, d]),
                                      [True, False, True, True])
        for invalid in [np.ones(10), np.ones((2, 9)), np.ones((2, 10), dtype=complex),
                        np.vstack([np.ones(10), np.full(10, np.nan)]),
                        np.full((2, 10), np.inf)]:
            with self.assertRaises(ValueError):
                self.index.add_batch_if_unique(invalid)
            self.assertEqual(len(self.index), 3)
        self.assertEqual(self.index.add_batch_if_unique(np.empty((0, 10))).shape, (0,))
        a[:] = 0.
        self.assertFalse(self.index.add_if_unique(b))

    def test_input_copy_and_independent_materials(self):
        self.assertTrue(self.index.add_if_unique(self.reference))
        before = self.reference.copy()
        self.reference[:] = 0.
        self.assertFalse(self.index.add_if_unique(before))
        other_material = ThermodynamicDuplicateIndex()
        self.assertTrue(other_material.add_if_unique(before))


if __name__ == "__main__":
    unittest.main()
