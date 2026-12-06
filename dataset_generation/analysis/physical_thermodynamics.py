"""Physical thermodynamic characterization, separate from duplicate detection.

Quantities refer to the sampled atomic species under the harmonic,
fixed-VDOS approximation, not the complete compound. The input must be
an appropriately averaged atomic VDOS, normalized to unity.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.metadata import version
import math

import numpy as np
from scipy.constants import Avogadro, Boltzmann, elementary_charge

from dataset_generation.analysis.thermodynamic_definitions import (
    SUPPORTED_TARA_VERSIONS, TEMPERATURES_K, AREA_ATOL, EV_TO_J_MOL, R,
    INDEPENDENT_PROPERTIES, DEPENDENT_PROPERTIES,
)

@lru_cache(maxsize=1)
def _tara_thermodynamics():
    """Resolve the reviewed TARA implementation only on demand."""
    try:
        from analyzer.physics import thermodynamics
        installed = version("tara")
    except ImportError as exc:
        raise RuntimeError("TARA thermodynamic analysis is required.") from exc
    if installed not in SUPPORTED_TARA_VERSIONS:
        raise RuntimeError(
            f"TARA {installed} has not been audited for physical thermodynamic "
            f"unit conversions (supported: {', '.join(SUPPORTED_TARA_VERSIONS)})."
        )
    if not callable(getattr(thermodynamics, "ThermodynamicBatchCalculator", None)):
        raise RuntimeError("TARA native batch thermodynamics is required.")
    return thermodynamics, installed


def _physical_arrays(energy_ev, density_per_ev, physics):
    """Validate the standardized VDOS without changing its stored arrays.

    TARA's positive-origin continuation preserves the tabulated density
    scale, so normalize the *extended* spectrum, not merely the original
    tabulated portion. Zero-origin unit-normalized input is left unchanged.
    """
    energy = np.asarray(energy_ev)
    density = np.asarray(density_per_ev)
    if (energy.ndim != 1 or energy.size < 2 or density.shape != energy.shape
            or energy.dtype.kind not in "fiu" or density.dtype.kind not in "fiu"):
        raise ValueError("Expected matching real one-dimensional VDOS arrays.")
    energy = np.ascontiguousarray(energy, dtype=np.float64)
    density = np.ascontiguousarray(density, dtype=np.float64)
    if (not np.isfinite(energy).all() or not np.isfinite(density).all()
            or energy[0] < 0 or np.any(np.diff(energy) <= 0)
            or np.any(density < 0)):
        raise ValueError("Invalid physical VDOS grid or density.")
    area = float(np.trapezoid(density, energy))
    if not math.isclose(area, 1.0, abs_tol=AREA_ATOL, rel_tol=0.0):
        raise ValueError("Reference VDOS must have a unit integral before characterization.")
    continued = bool(energy[0] > 0.0)
    if continued:
        # TARA owns the low-energy model; do not duplicate it here.
        density, energy = physics._with_debye_tail(density, energy)
        area = float(np.trapezoid(density, energy))
        if not math.isfinite(area) or area <= 0.0:
            raise ValueError("Invalid VDOS integral after TARA Debye continuation.")
        density = density * (1.0 / area)
    return energy, density, continued, area


def _evaluate(physics, energy, density, temperature_k, mass_amu, definitions):
    names = tuple(item[0] for item in definitions)
    calculator = physics.ThermodynamicBatchCalculator(
        energy, temperature_k, mass_amu=mass_amu, properties=names,
    )
    values = np.asarray(calculator.evaluate(
        density[None, :], np.array([energy.size], dtype=np.int64),
    ), dtype=np.float64)
    if values.shape != (1, len(definitions)) or not np.isfinite(values).all():
        raise ValueError("Invalid native thermodynamic characterization result.")
    values = values[0] * np.array([item[2] for item in definitions], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite converted thermodynamic properties.")
    return values


def characterize_reference(energy_ev, density_per_ev, *, mass_amu, atom_label):
    """Calculate all 30 publication values of one fixed-VDOS solid reference.

    Parameters are the exact standardized reference arrays, the actual
    selected reference species mass in amu and its label. There is no
    default mass. Returns a JSON-compatible result with physical units,
    four temperatures and explicit column definitions. The caller must
    resolve the mass from the selected reference, not an auxiliary source.
    No data is written and no sampling or duplicate detection is performed.
    """
    if isinstance(mass_amu, (bool, np.bool_)):
        raise ValueError("An actual finite positive atomic mass is required.")
    mass_amu = float(mass_amu)
    if not math.isfinite(mass_amu) or mass_amu <= 0.0:
        raise ValueError("An actual finite positive atomic mass is required.")
    if not isinstance(atom_label, str) or not atom_label.strip():
        raise ValueError("A sampled atomic species label is required.")
    physics, tara_version = _tara_thermodynamics()
    energy, density, continued, area = _physical_arrays(energy_ev, density_per_ev, physics)

    # Combine the first temperature with independent properties: five
    # separate calculations are unnecessary, and TARA can share integrals.
    first = _evaluate(physics, energy, density, TEMPERATURES_K[0], mass_amu,
                      INDEPENDENT_PROPERTIES + DEPENDENT_PROPERTIES)
    split = len(INDEPENDENT_PROPERTIES)
    dependent = [first[split:].tolist()]
    for temperature in TEMPERATURES_K[1:]:
        dependent.append(_evaluate(physics, energy, density, temperature, mass_amu,
                                   DEPENDENT_PROPERTIES).tolist())
    return {
        "sample_id": 0,
        "atom_label": atom_label,
        "mass_amu": mass_amu,
        "tara_version": tara_version,
        "model": "harmonic_fixed_vdos",
        "vdos_basis": "unit_normalized_direction_averaged_sampled_atomic_species",
        "molar_basis": "mole_of_sampled_atoms",
        "msd_convention": "one_dimensional",
        "debye_continuation_applied": continued,
        "integration_area_before_normalization": area,
        "temperatures_k": list(TEMPERATURES_K),
        "temperature_independent": {
            "properties": [item[0] for item in INDEPENDENT_PROPERTIES],
            "units": [item[1] for item in INDEPENDENT_PROPERTIES],
            "values": first[:split].tolist(),
        },
        "temperature_dependent": {
            "properties": [item[0] for item in DEPENDENT_PROPERTIES],
            "units": [item[1] for item in DEPENDENT_PROPERTIES],
            "values": dependent,
        },
    }
