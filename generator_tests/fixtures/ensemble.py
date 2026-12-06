"""Shared batch thermodynamic test data and simulated calculations."""
import numpy as np
from unittest.mock import Mock
from dataset_generation.analysis import physical_thermodynamics as physical
from dataset_generation.analysis import duplicate_descriptors as duplicate

def fixture(positive_origin=False):
    # Nonuniform common grid with different physical endpoints and ignored padding.
    grid = np.linspace(0.0, 1.0, 97)**1.4 * 0.16
    if positive_origin:
        grid += 0.001
    lengths = np.array([97, 61, 83, 73], dtype=np.int64)
    density = np.full((len(lengths), grid.size), np.nan)
    for i, n in enumerate(lengths):
        e = grid[:n]
        d = e**2 * np.exp(-e/(0.019 + i*0.004))
        density[i, :n] = d * (1.0/np.trapezoid(d, e))
    return grid, density, lengths


def flatten(reference):
    return np.r_[reference['temperature_independent']['values'],
                 np.asarray(reference['temperature_dependent']['values']).ravel()]


def mock_descriptors(e, d, n, mass=12.011):
    out = []
    for row, length in zip(d, n):
        value = np.trapezoid(row[:length] * (1.0 + e[:length]), e[:length])
        raw = value * np.arange(1., 11.) * physical.TEMPERATURES_K[0] / mass
        raw[9] *= mass / duplicate.MSD_MASS_AMU
        out.append(raw)
    return np.asarray(out).reshape(-1, 10)


def fake_physics():
    """Exercise layout, scale and physical supports, not scientific equations."""
    physics = Mock()
    identifiers = [p[0] for p in physical.INDEPENDENT_PROPERTIES + physical.DEPENDENT_PROPERTIES]

    def factory(grid, temperature, *, mass_amu, properties):
        def evaluate(matrix, lengths):
            assert matrix.shape[1] == grid.size
            result = []
            for row, n in zip(matrix, lengths):
                e, d = grid[:n], row[:n]
                # Nontrivial row and property dependence; no physical claims.
                value = np.trapezoid(d * (1.0 + e), e)
                native = {p: value * (identifiers.index(p)+1) * temperature / mass_amu
                          for p in identifiers}
                native['free_energy'] = native['internal_energy'] - temperature * native['entropy']
                native['teff'] = native['internal_energy'] * physical.EV_TO_J_MOL / physical.R
                result.append([native[p] for p in properties])
            return np.asarray(result)
        calc = Mock()
        calc.evaluate.side_effect = evaluate
        return calc

    def tail(density, energy):
        return np.r_[0., density[0]*0.25, density], np.r_[0., energy[0]/2, energy]

    physics.ThermodynamicBatchCalculator.side_effect = factory
    physics._with_debye_tail.side_effect = tail
    return physics
