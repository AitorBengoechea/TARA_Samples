"""Physical characterization adapter tests and native TARA validation."""
import importlib.util
import json
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.constants import Avogadro, Boltzmann, elementary_charge

from dataset_generation.analysis import physical_thermodynamics as adapter


from tests.generator_tests.fixtures.thermodynamics import fixture, mock_physics


class CharacterizationTests(unittest.TestCase):
    def test_installed_version_is_reported_without_a_fixed_allowlist(self):
        analyzer = ModuleType("analyzer")
        analyzer.__path__ = []
        physics = ModuleType("analyzer.physics")
        physics.thermodynamics = mock_physics()
        adapter._tara_thermodynamics.cache_clear()
        self.addCleanup(adapter._tara_thermodynamics.cache_clear)
        with (patch.dict(sys.modules, {"analyzer": analyzer, "analyzer.physics": physics}),
              patch.object(adapter, "version", return_value="1.1.16")):
            energy, density = fixture()
            result = adapter.characterize_reference(energy, density, mass_amu=12.011, atom_label="C")
            self.assertEqual(result["tara_version"], "1.1.16")

    def test_all_properties_and_conversion_factors(self):
        physics = mock_physics()
        energy, density = fixture()
        original = energy.copy(), density.copy()
        with patch.object(adapter, "_tara_thermodynamics", return_value=(physics, "1.1.10")):
            result = adapter.characterize_reference(energy, density, mass_amu=12.011, atom_label="C")
        independent = result["temperature_independent"]
        dependent = result["temperature_dependent"]
        self.assertEqual(independent["properties"], ["zero_point_energy", "moment_-2", "moment_-1", "moment_1", "moment_2", "log_moment"])
        self.assertEqual(dependent["properties"], ["cv", "entropy", "internal_energy", "msd", "free_energy", "teff"])
        np.testing.assert_array_equal(independent["values"], [3000., 1e-6, 1e-3, 1e3, 1e6, 1e3])
        evmol = elementary_charge * Avogadro
        np.testing.assert_allclose(dependent["values"], np.tile([3*Boltzmann*Avogadro, 3*evmol, 3*evmol/1000, 1., 3*evmol/1000, 1.], (4, 1)), rtol=1e-15)
        self.assertEqual(result["temperatures_k"], [293.6, 600., 900., 1200.])
        calls = physics.ThermodynamicBatchCalculator.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertEqual([len(c.kwargs["properties"]) for c in calls], [12, 6, 6, 6])
        self.assertEqual([c.args[1] for c in calls], result["temperatures_k"])
        self.assertTrue(all(c.kwargs["mass_amu"] == 12.011 for c in calls))
        physics._with_debye_tail.assert_not_called()
        self.assertEqual(result["sample_id"], 0)
        self.assertEqual(result["msd_convention"], "one_dimensional")
        self.assertFalse(result["debye_continuation_applied"])
        json.dumps(result, allow_nan=False)
        np.testing.assert_array_equal(energy, original[0])
        np.testing.assert_array_equal(density, original[1])

    def test_positive_origin_normalizes_extended_grid(self):
        energy, density = fixture(True)
        physics = mock_physics()
        extended_e = np.r_[0., energy]
        extended_d = np.r_[0., density]
        physics._with_debye_tail.return_value = extended_d, extended_e
        e, d, continued, area = adapter._physical_arrays(energy, density, physics)
        self.assertTrue(continued)
        self.assertGreater(area, 1.)
        np.testing.assert_array_equal(e, extended_e)
        self.assertAlmostEqual(np.trapezoid(d, e), 1.)
        np.testing.assert_array_equal(extended_d, np.r_[0., density])
        physics._with_debye_tail.assert_called_once()

    def test_invalid_input_and_native_outputs(self):
        physics = mock_physics()
        energy, density = fixture()
        with patch.object(adapter, "_tara_thermodynamics", return_value=(physics, "1.1.10")):
            for mass in (0., -1., np.nan, np.inf, True):
                with self.subTest(mass=mass), self.assertRaises(ValueError):
                    adapter.characterize_reference(energy, density, mass_amu=mass, atom_label="C")
            for e, d in ((energy, 2*density), ([0., 0.], [1., 1.]), ([0., 1.], [1., np.nan]), ([0., 1.], [-1., 1.]), ([0., 1.], [1., 1j])):
                with self.subTest(e=e), self.assertRaises(ValueError):
                    adapter.characterize_reference(e, d, mass_amu=12.011, atom_label="C")
            physics.ThermodynamicBatchCalculator.assert_not_called()
            calc = Mock()
            calc.evaluate.return_value = np.full((1, 12), np.nan)
            physics.ThermodynamicBatchCalculator.side_effect = None
            physics.ThermodynamicBatchCalculator.return_value = calc
            with self.assertRaisesRegex(ValueError, "native thermodynamic"):
                adapter.characterize_reference(energy, density, mass_amu=12.011, atom_label="C")
