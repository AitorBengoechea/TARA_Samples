"""Physical characterization adapter tests and native TARA validation."""
import importlib.util
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.constants import Avogadro, Boltzmann, elementary_charge

from dataset_generation.analysis import physical_thermodynamics as adapter


from tests.generator_tests.fixtures.thermodynamics import fixture, mock_physics


@unittest.skipIf(importlib.util.find_spec("analyzer") is None, "TARA analyzer is not installed")
class NativeCharacterizationTests(unittest.TestCase):
    def test_physical_identities_and_scalar_equivalence(self):
        from analyzer.physics import thermodynamics as native
        for positive_origin in (False, True):
            with self.subTest(positive_origin=positive_origin):
                e, d = fixture(positive_origin)
                original_e, original_d = e.copy(), d.copy()
                r = adapter.characterize_reference(e, d, mass_amu=12.011, atom_label="C")
                if positive_origin:
                    d, e = native._with_debye_tail(d, e)
                    d = d / np.trapezoid(d, e)
                ind = r["temperature_independent"]["values"]
                dep = np.asarray(r["temperature_dependent"]["values"])
                expected_ind = [native.calc_zero_point_energy_numba(d, e),
                                *(native.calc_phonon_moment_numba(d, e, n) for n in (-2, -1, 1, 2)),
                                native.calc_log_moment_numba(d, e)]
                np.testing.assert_allclose(ind, np.asarray(expected_ind)*[x[2] for x in adapter.INDEPENDENT_PROPERTIES], rtol=1e-12, atol=1e-14)
                self.assertAlmostEqual(ind[0], 1.5*ind[3], places=10)
                for t, row in zip(r["temperatures_k"], dep):
                    expected = [native.calc_cv_numba(d, e, t), native.calc_entropy_numba(d, e, t),
                                native.calc_internal_energy_numba(d, e, t), native.calc_msd_numba(d, e, t, 12.011),
                                native.calc_free_energy_numba(d, e, t), native.calc_teff_numba(d, e, t)]
                    np.testing.assert_allclose(row, np.asarray(expected)*[x[2] for x in adapter.DEPENDENT_PROPERTIES], rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(row[4], row[2]-t*row[1]/1000., rtol=1e-10, atol=1e-10)
                    np.testing.assert_allclose(row[5], row[2]*1000/(3*adapter.R), rtol=1e-7)
                    h = 0.01
                    derivative = 3*adapter.EV_TO_J_MOL*(native.calc_internal_energy_numba(d, e, t+h)-native.calc_internal_energy_numba(d, e, t-h))/(2*h)
                    np.testing.assert_allclose(row[0], derivative, rtol=1e-7)
                other = adapter.characterize_reference(original_e, original_d, mass_amu=24.022, atom_label="C")
                np.testing.assert_allclose(np.asarray(other["temperature_dependent"]["values"])[:, 3]*2, dep[:, 3], rtol=1e-12)
                hot = adapter._evaluate(native, e, d, 1e7, 12.011, adapter.DEPENDENT_PROPERTIES[:1])
                np.testing.assert_allclose(hot[0], 3*adapter.R, rtol=1e-7)
