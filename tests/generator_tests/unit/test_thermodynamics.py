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


class ThermodynamicAdapterTests(unittest.TestCase):
    def test_property_order_and_fixed_temperature(self):
        energy, density = fixture()
        original = energy.copy(), density.copy()
        physics = mocked_physics()
        with patch.object(adapter, "_tara_thermodynamics", return_value=physics):
            result = adapter.thermodynamic_properties(energy, density)
        np.testing.assert_array_equal(result, [1., 3., 4., 6., 7., 6., 7., 8., 9., 10.])
        self.assertEqual(result.dtype, np.dtype("float64"))
        self.assertEqual(len(adapter.PROPERTY_NAMES), 10)
        self.assertEqual(adapter.RELATIVE_TOLERANCE, 1e-8)
        self.assertEqual([call.args[2] for call in physics.calc_phonon_moment_numba.call_args_list],
                         [-2, -1, 1, 2])
        for name in ("calc_cv_numba", "calc_entropy_numba", "calc_internal_energy_numba", "calc_msd_numba"):
            self.assertEqual(getattr(physics, name).call_args.args[2], 293.6)
        self.assertEqual(physics.calc_msd_numba.call_args.args[3], 1.)
        physics._with_debye_tail.assert_not_called()
        np.testing.assert_array_equal(energy, original[0])
        np.testing.assert_array_equal(density, original[1])

    def test_positive_origin_uses_tara_continuation(self):
        energy, density = fixture(True)
        physics = mocked_physics()
        extended_energy = np.r_[0., energy]
        extended_density = np.r_[0., density]
        physics._with_debye_tail.return_value = extended_density, extended_energy
        with patch.object(adapter, "_tara_thermodynamics", return_value=physics):
            adapter.thermodynamic_properties(energy, density)
        physics._with_debye_tail.assert_called_once()
        for name in ("calc_zero_point_energy_numba", "calc_phonon_moment_numba", "calc_log_moment_numba",
                     "calc_cv_numba", "calc_entropy_numba", "calc_internal_energy_numba", "calc_msd_numba"):
            args = getattr(physics, name).call_args.args
            self.assertIs(args[0], extended_density)
            self.assertIs(args[1], extended_energy)

    def test_invalid_inputs_and_nonfinite_properties(self):
        with patch.object(adapter, "_tara_thermodynamics") as loader:
            for energy, density in (([0.], [1.]), ([0., 0.], [0., 1.]),
                                    ([-1., 1.], [0., 1.]), ([0., 1.], [0., -1.]),
                                    ([0., 1.], [0., 0.]), ([0., 1.], [0., np.nan]),
                                    ([0., np.inf], [0., 1.]), ([0., 1.], [0., 1j]),
                                    ([0., 1.], [[0., 1.]])):
                with self.subTest(energy=energy, density=density), self.assertRaises(ValueError):
                    adapter.thermodynamic_properties(energy, density)
            loader.assert_not_called()
        physics = mocked_physics()
        physics.calc_entropy_numba.return_value = np.nan
        with patch.object(adapter, "_tara_thermodynamics", return_value=physics):
            with self.assertRaisesRegex(ValueError, "entropy"):
                adapter.thermodynamic_properties(*fixture())
