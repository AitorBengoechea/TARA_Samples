"""Thermodynamic descriptors of a solid VDOS for uniqueness validation.

This adapter delegates physics to TARA. It does not compare samples, change
sampling temperatures, or write any descriptor values to the dataset.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

VALIDATION_TEMPERATURE_K = 293.6
RELATIVE_TOLERANCE = 1e-8
# Comparison is within one material, so a fixed mass scale is sufficient.
MSD_MASS_AMU = 1.0
PROPERTY_NAMES = (
    "zero_point_energy", "moment_minus_2", "moment_minus_1", "moment_1",
    "moment_2", "logarithmic_moment", "heat_capacity", "entropy",
    "internal_energy", "mean_square_displacement",
)


@lru_cache(maxsize=1)
def _tara_thermodynamics():
    """Resolve TARA only when thermodynamic validation is requested."""
    try:
        from analyzer.physics import thermodynamics
    except ImportError as exc:
        raise RuntimeError("TARA thermodynamic analysis is required.") from exc
    required = (
        "_with_debye_tail", "calc_zero_point_energy_numba",
        "calc_phonon_moment_numba", "calc_log_moment_numba", "calc_cv_numba",
        "calc_entropy_numba", "calc_internal_energy_numba", "calc_msd_numba",
    )
    if not all(callable(getattr(thermodynamics, name, None)) for name in required):
        raise RuntimeError("Incompatible TARA thermodynamics API.")
    return thermodynamics


def thermodynamic_properties(energy_ev, density_per_ev) -> np.ndarray:
    """Return ten float64 descriptors in PROPERTY_NAMES order.

    Input is the physical, standardized VDOS of one sample (without padding).
    It is not renormalized or modified here. TARA supplies its own Debye
    continuation for positive-origin grids. All thermal calculations use
    293.6 K; MSD is evaluated at a common 1 amu scale because only relative
    within-material equality is needed. Values are native TARA outputs,
    not intended for reporting as material-specific thermodynamic results.
    """
    energy = np.asarray(energy_ev)
    density = np.asarray(density_per_ev)
    if (energy.ndim != 1 or energy.size < 2 or density.shape != energy.shape
            or np.iscomplexobj(energy) or np.iscomplexobj(density)):
        raise ValueError("Thermodynamics requires matching real one-dimensional VDOS arrays.")
    energy = np.ascontiguousarray(energy, dtype=np.float64)
    density = np.ascontiguousarray(density, dtype=np.float64)
    if (not np.isfinite(energy).all() or not np.isfinite(density).all()
            or energy[0] < 0 or np.any(np.diff(energy) <= 0)
            or np.any(density < 0) or not np.any(density > 0)):
        raise ValueError("Thermodynamics requires a finite nonnegative VDOS on a strictly increasing grid.")
    physics = _tara_thermodynamics()
    if energy[0] > 0:
        density, energy = physics._with_debye_tail(density, energy)
    temperature = VALIDATION_TEMPERATURE_K
    result = np.array([
        physics.calc_zero_point_energy_numba(density, energy),
        *(physics.calc_phonon_moment_numba(density, energy, n) for n in (-2, -1, 1, 2)),
        physics.calc_log_moment_numba(density, energy),
        physics.calc_cv_numba(density, energy, temperature),
        physics.calc_entropy_numba(density, energy, temperature),
        physics.calc_internal_energy_numba(density, energy, temperature),
        physics.calc_msd_numba(density, energy, temperature, MSD_MASS_AMU),
    ], dtype=np.float64)
    if not np.isfinite(result).all():
        invalid = [name for name, value in zip(PROPERTY_NAMES, result) if not np.isfinite(value)]
        raise ValueError(f"Non-finite thermodynamic properties: {', '.join(invalid)}.")
    return result
