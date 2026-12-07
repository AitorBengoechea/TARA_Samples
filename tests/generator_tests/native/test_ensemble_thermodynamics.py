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


@unittest.skipIf(importlib.util.find_spec('analyzer') is None, 'TARA analyzer is not installed')
class NativeEnsembleThermodynamicsTests(unittest.TestCase):
    def test_native_reference_equivalence_batch_size_and_threads(self):
        from numba import get_num_threads, set_num_threads
        initial_threads = get_num_threads()
        try:
            for positive in (False, True):
                e, d, n = fixture(positive)
                for i, length in enumerate(n):
                    # Match the P13 normalized physical arrays exactly.
                    d[i, :length] *= 1.0 / np.trapezoid(d[i, :length], e[:length])
                descriptors = np.vstack([duplicate.thermodynamic_properties(
                    e[:length], row[:length]) for row, length in zip(d, n)])
                for mass in (12.011, 24.022):
                    with self.subTest(positive=positive, mass=mass):
                        set_num_threads(1)
                        calc = EnsembleThermodynamicCalculator(mass_amu=mass)
                        out = calc.evaluate(e, d, n, duplicate_descriptors=descriptors)
                        expected = np.vstack([flatten(physical.characterize_reference(
                            e[:length], row[:length], mass_amu=mass, atom_label='C',
                        )) for row, length in zip(d, n)])
                        np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
                        set_num_threads(initial_threads)
                        selected = np.array([3, 0, 2])
                        split = np.vstack([calc.evaluate(e, d[i:i+1], n[i:i+1],
                            duplicate_descriptors=descriptors[i:i+1]) for i in selected])
                        np.testing.assert_allclose(split, expected[selected], rtol=1e-12, atol=1e-12)
        finally:
            set_num_threads(initial_threads)
