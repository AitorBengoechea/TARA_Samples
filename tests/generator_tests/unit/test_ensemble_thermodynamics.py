"""Batch adapter regression tests; native numerical tests require TARA."""
import importlib.util
import unittest
from unittest.mock import Mock, patch

import numpy as np

from dataset_generation.analysis import physical_thermodynamics as physical
from dataset_generation.analysis import duplicate_descriptors as duplicate
from dataset_generation.analysis.ensemble_thermodynamics import (
    EnsembleThermodynamicCalculator, PROPERTY_COLUMNS,
)

from tests.generator_tests.fixtures.ensemble import fixture, flatten, mock_descriptors, fake_physics


class EnsembleThermodynamicsTests(unittest.TestCase):
    def setUp(self):
        self.physics = fake_physics()
        patcher = patch.object(physical, '_tara_thermodynamics', return_value=(self.physics, '1.1.10'))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_column_order_and_reference_adapter_equivalence(self):
        self.assertEqual(len(PROPERTY_COLUMNS), 30)
        self.assertEqual(PROPERTY_COLUMNS[:6], tuple((p[0], None, p[1]) for p in physical.INDEPENDENT_PROPERTIES))
        self.assertEqual(PROPERTY_COLUMNS[6:], tuple((p[0], t, p[1]) for t in physical.TEMPERATURES_K for p in physical.DEPENDENT_PROPERTIES))
        e, d, n = fixture()
        out = EnsembleThermodynamicCalculator(mass_amu=12.011).evaluate(e, d, n, duplicate_descriptors=mock_descriptors(e, d, n))
        self.assertEqual(out.shape, (4, 30))
        self.assertEqual(out.dtype, np.float64)
        for i, length in enumerate(n):
            reference = physical.characterize_reference(e[:length], d[i, :length], mass_amu=12.011, atom_label='C')
            np.testing.assert_allclose(out[i], flatten(reference), rtol=1e-14, atol=1e-10)
        self.physics._with_debye_tail.assert_not_called()

    def test_cache_reuse_grid_change_and_owned_grid(self):
        e, d, n = fixture()
        calc = EnsembleThermodynamicCalculator(mass_amu=12.011)
        expected = calc.evaluate(e, d, n, duplicate_descriptors=mock_descriptors(e, d, n))
        calls = self.physics.ThermodynamicBatchCalculator.call_args_list
        self.assertEqual([len(c.kwargs['properties']) for c in calls], [6, 6, 6])
        self.assertEqual([c.args[1] for c in calls], list(physical.TEMPERATURES_K[1:]))
        self.assertTrue(all(c.kwargs['mass_amu'] == 12.011 for c in calls))
        actual = np.vstack([calc.evaluate(e.copy(), d[:2], n[:2], duplicate_descriptors=mock_descriptors(e, d[:2], n[:2])), calc.evaluate(e, d[2:], n[2:], duplicate_descriptors=mock_descriptors(e, d[2:], n[2:]))])
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(self.physics.ThermodynamicBatchCalculator.call_count, 3)
        original = e.copy()
        e *= 2
        calc.evaluate(e, d/2, n, duplicate_descriptors=mock_descriptors(e, d/2, n))
        self.assertEqual(self.physics.ThermodynamicBatchCalculator.call_count, 6)
        np.testing.assert_array_equal(calls[0].args[0], original)
        calc.evaluate(original, d, n, duplicate_descriptors=mock_descriptors(original, d, n))
        self.assertEqual(self.physics.ThermodynamicBatchCalculator.call_count, 9)

    def test_positive_origin_uses_exact_p16_preparation(self):
        e, d, n = fixture(True)
        calc = EnsembleThermodynamicCalculator(mass_amu=12.011)
        actual = calc.evaluate(e, d, n, duplicate_descriptors=mock_descriptors(e, d, n))
        self.assertEqual(self.physics._with_debye_tail.call_count, len(n))
        self.assertEqual(self.physics.ThermodynamicBatchCalculator.call_count, 4)
        for i, length in enumerate(n):
            expected = flatten(physical.characterize_reference(e[:length], d[i, :length], mass_amu=12.011, atom_label='C'))
            np.testing.assert_array_equal(actual[i], expected)

    def test_padding_and_input_preservation(self):
        for positive in (False, True):
            e, d, n = fixture(positive)
            original = e.copy(), d.copy(), n.copy()
            calc = EnsembleThermodynamicCalculator(mass_amu=12.011)
            expected = calc.evaluate(e, d, n, duplicate_descriptors=mock_descriptors(e, d, n))
            np.testing.assert_array_equal(e, original[0])
            np.testing.assert_array_equal(d, original[1])
            np.testing.assert_array_equal(n, original[2])
            for i, length in enumerate(n):
                d[i, length:] = np.inf
            np.testing.assert_array_equal(calc.evaluate(e, d, n, duplicate_descriptors=mock_descriptors(e, d, n)), expected)

    def test_empty_batch(self):
        e, d, n = fixture()
        calc = EnsembleThermodynamicCalculator(mass_amu=12.011)
        self.assertEqual(calc.evaluate(e, d[:0], n[:0], duplicate_descriptors=np.empty((0,10))).shape, (0, 30))
        self.physics.ThermodynamicBatchCalculator.assert_not_called()

    def test_invalid_inputs(self):
        e, d, n = fixture()
        for mass in (True, 0, -1, np.inf, np.nan):
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                EnsembleThermodynamicCalculator(mass_amu=mass)
        calc = EnsembleThermodynamicCalculator(mass_amu=12.011)
        bad = d.copy(); bad[0, 3] = -1.
        nonfinite = d.copy(); nonfinite[0, 4] = np.inf
        for args in ((e, d*2, n), (e, bad, n), (e, nonfinite, n), (e, d, n.astype(float)),
                     (e, d, [1, 61, 83, 73]), (e, d, [98, 61, 83, 73]),
                     (e, d, n[:2]), (e[::-1], d, n), (e-1, d, n), (e, d+0j, n),
                     (e, d[:, :-1], n)):
            with self.subTest(args_shapes=[np.shape(a) for a in args]), self.assertRaises(ValueError):
                calc.evaluate(*args, duplicate_descriptors=np.ones((4,10)))
        self.physics.ThermodynamicBatchCalculator.assert_not_called()

    def test_invalid_native_results(self):
        e, d, n = fixture()
        native = Mock()
        self.physics.ThermodynamicBatchCalculator.side_effect = None
        self.physics.ThermodynamicBatchCalculator.return_value = native
        calc = EnsembleThermodynamicCalculator(mass_amu=12.011)
        for result in (np.zeros((4, 11)), np.full((4, 12), np.nan)):
            native.evaluate.return_value = result
            with self.assertRaisesRegex(ValueError, 'native ensemble'):
                calc.evaluate(e, d, n, duplicate_descriptors=mock_descriptors(e, d, n))


    def test_reuses_descriptors_and_derives_physical_identities(self):
        e, d, n = fixture()
        calc = EnsembleThermodynamicCalculator(mass_amu=20.)
        descriptors = np.arange(1., 41.).reshape(4, 10) / 100.
        # Include near-zero free energy and a negative free energy.
        descriptors[0, 8] = 293.6 * descriptors[0, 7] * (1. + 1e-14)
        descriptors[1, 8] = 0.1 * descriptors[1, 7]
        baseline = np.vstack([flatten(physical.characterize_reference(
            e[:length], row[:length], mass_amu=20., atom_label='C'))
            for row, length in zip(d, n)])
        self.physics.ThermodynamicBatchCalculator.reset_mock()
        result = calc.evaluate(e, d, n, duplicate_descriptors=descriptors)
        factors = np.array([p[2] for p in (physical.INDEPENDENT_PROPERTIES
                                          + physical.DEPENDENT_PROPERTIES[:4])])
        factors[9] *= duplicate.MSD_MASS_AMU / 20.
        np.testing.assert_allclose(result[:, :10], descriptors * factors, rtol=1e-14)
        expected_f = (descriptors[:, 8] - 293.6 * descriptors[:, 7]) * factors[8]
        np.testing.assert_allclose(result[:, 10], expected_f, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(result[:, 11], result[:, 8]*1000/(3*physical.R), rtol=1e-14)
        np.testing.assert_array_equal(result[:, 12:], baseline[:, 12:])
        self.assertGreater(result[0, 10], 0.)
        self.assertLess(result[1, 10], 0.)
        calls = self.physics.ThermodynamicBatchCalculator.call_args_list
        self.assertEqual([c.args[1] for c in calls], [600., 900., 1200.])
        self.assertEqual([len(c.kwargs['properties']) for c in calls], [6, 6, 6])
        split = np.vstack([calc.evaluate(e, d[i:i+1], n[i:i+1],
                                          duplicate_descriptors=descriptors[i:i+1])
                           for i in range(len(n))])
        np.testing.assert_array_equal(split, result)
        self.assertEqual(self.physics.ThermodynamicBatchCalculator.call_count, 3)

    def test_positive_origin_ignores_descriptors_and_uses_native_calculation(self):
        e, d, n = fixture(True)
        calc = EnsembleThermodynamicCalculator(mass_amu=12.011)
        baseline = calc.evaluate(e, d, n, duplicate_descriptors=np.zeros((4, 10)))
        result = calc.evaluate(e, d, n, duplicate_descriptors=np.full((4, 10), 123.))
        np.testing.assert_array_equal(result, baseline)
        self.assertEqual(self.physics.ThermodynamicBatchCalculator.call_count, 4)

    def test_invalid_reuse_inputs_and_empty_batch(self):
        e, d, n = fixture()
        calc = EnsembleThermodynamicCalculator(mass_amu=12.011)
        for descriptors in (np.ones((4, 9)), np.ones((3, 10)),
                            np.full((4, 10), np.nan), np.ones((4, 10), complex)):
            with self.assertRaises(ValueError):
                calc.evaluate(e, d, n, duplicate_descriptors=descriptors)
        with self.assertRaises(TypeError):
            calc.evaluate(e, d, n)
        with self.assertRaises(TypeError):
            calc.evaluate(e, d, n, strategy='A', duplicate_descriptors=np.ones((4, 10)))
        with patch.object(duplicate, 'VALIDATION_TEMPERATURE_K', 300.):
            with self.assertRaisesRegex(ValueError, 'different temperature'):
                calc.evaluate(e, d, n, duplicate_descriptors=np.ones((4, 10)))
        self.assertEqual(calc.evaluate(e, d[:0], n[:0],
                                       duplicate_descriptors=np.empty((0, 10))).shape, (0, 30))
        self.physics.ThermodynamicBatchCalculator.assert_not_called()
