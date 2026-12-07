"""Shared standardized VDOS and mock physical thermodynamics fixtures."""
import numpy as np
from unittest.mock import Mock, patch
from dataset_generation.analysis import physical_thermodynamics as adapter


def fixture(positive_origin=False):
    energy = np.linspace(.001 if positive_origin else 0., .1, 101)
    density = energy**2 * np.exp(-energy / .02)
    density /= np.trapezoid(density, energy)
    return energy, density


def mock_physics():
    physics = Mock()
    def factory(energy, temperature, *, mass_amu, properties):
        calc = Mock()
        calc.evaluate.return_value = np.ones((1, len(properties)))
        return calc
    physics.ThermodynamicBatchCalculator.side_effect = factory
    return physics


def result_fixture():
    e, d = fixture()
    with patch.object(adapter, "_tara_thermodynamics", return_value=(mock_physics(), "1.1.10")):
        result = adapter.characterize_reference(e, d, mass_amu=12.011, atom_label="C")
    return dict(result, mass_source="ncmat_resolved_atomdata", reference_format="ncmat")
