"""Thermodynamic adapter contract and direct native TARA comparisons."""
import importlib.util
import unittest
from unittest.mock import Mock, patch

import numpy as np

from dataset_generation.analysis import duplicate_descriptors as adapter


from tests.generator_tests.fixtures.thermodynamics import fixture


def mocked_physics():
    physics = Mock()
    physics.calc_zero_point_energy_numba.return_value = 1.
    physics.calc_phonon_moment_numba.side_effect = lambda density, energy, n: float(n + 5)
    physics.calc_log_moment_numba.return_value = 6.
    physics.calc_cv_numba.return_value = 7.
    physics.calc_entropy_numba.return_value = 8.
    physics.calc_internal_energy_numba.return_value = 9.
    physics.calc_msd_numba.return_value = 10.
    return physics


@unittest.skipIf(importlib.util.find_spec("analyzer") is None, "TARA analyzer is not installed")
class NativeThermodynamicTests(unittest.TestCase):
    def test_native_values_and_shape_sensitivity(self):
        from analyzer.physics import thermodynamics as native
        for positive_origin in (False, True):
            with self.subTest(positive_origin=positive_origin):
                energy, density = fixture(positive_origin)
                original_energy, original_density = energy.copy(), density.copy()
                values = adapter.thermodynamic_properties(energy, density)
                d, e = native._with_debye_tail(density, energy)
                expected = [native.calc_zero_point_energy_numba(d, e),
                            *(native.calc_phonon_moment_numba(d, e, n) for n in (-2, -1, 1, 2)),
                            native.calc_log_moment_numba(d, e), native.calc_cv_numba(d, e, 293.6),
                            native.calc_entropy_numba(d, e, 293.6),
                            native.calc_internal_energy_numba(d, e, 293.6),
                            native.calc_msd_numba(d, e, 293.6, 1.)]
                np.testing.assert_array_equal(values, expected)
                np.testing.assert_array_equal(values, adapter.thermodynamic_properties(energy, density))
                np.testing.assert_array_equal(energy, original_energy)
                np.testing.assert_array_equal(density, original_density)
                changed = density * (1. + energy / energy[-1])
                changed /= np.trapezoid(changed, energy)
                self.assertFalse(np.allclose(values, adapter.thermodynamic_properties(energy, changed),
                                             rtol=adapter.RELATIVE_TOLERANCE, atol=0.))
