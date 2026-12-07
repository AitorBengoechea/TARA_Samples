"""Physical thermodynamics for standardized, fixed-VDOS solid batches.

Reuse P13 descriptors and derive room-temperature free energy and effective
temperature. Calculate remaining values natively. Positive-origin rows
require full native evaluation for consistent Debye continuation.
"""
from __future__ import annotations

import math

import numpy as np

from tara_samples._shared.thermodynamics import checked_native_values

from dataset_generation.analysis import physical_thermodynamics as physical
from dataset_generation.analysis import duplicate_descriptors as duplicate

from dataset_generation.analysis.thermodynamic_definitions import PROPERTY_COLUMNS

_INDEPENDENT_NAMES = frozenset(p[0] for p in physical.INDEPENDENT_PROPERTIES)

# P13 names differ from the audited native names for these descriptors.
_DESCRIPTOR_TO_NATIVE = {
    "moment_minus_2": "moment_-2",
    "moment_minus_1": "moment_-1",
    "logarithmic_moment": "log_moment",
    "heat_capacity": "cv",
    "mean_square_displacement": "msd",
}


class EnsembleThermodynamicCalculator:
    """Evaluate a batch of standardized spectra, preserving input row order.

    Use one instance per material (actual selected-reference mass in amu).
    Up to four native calculators are cached for the most recent physical
    grid and preparation mode; changing either replaces the cache.
    Instances are intended for sequential use; native kernels handle threads.

    Input densities must already have unit trapezoidal area over their own
    physical support, as required by characterize_reference. Zero-origin
    rows are not renormalized. Positive-origin rows use P16's continuation
    and normalization of the extended spectrum. Padding is not physical data.
    The caller selects accepted samples before evaluation.
    """

    def __init__(self, *, mass_amu):
        if isinstance(mass_amu, (bool, np.bool_)):
            raise ValueError("An actual finite positive atomic mass is required.")
        mass_amu = float(mass_amu)
        if not math.isfinite(mass_amu) or mass_amu <= 0.0:
            raise ValueError("An actual finite positive atomic mass is required.")
        self._mass_amu = mass_amu
        self._physics, self.tara_version = physical._tara_thermodynamics()
        self._grid = None
        self._calculators = ()
        self._reuse = None

    def _prepare_calculators(self, energy, reuse):
        if (self._reuse == reuse and self._grid is not None
                and np.array_equal(self._grid, energy)):
            return self._calculators
        # Own the grid: a later caller mutation must not hide a cache miss.
        grid = energy.copy()
        first = physical.INDEPENDENT_PROPERTIES + physical.DEPENDENT_PROPERTIES
        if reuse:
            first = ()
        definitions = (first, *(physical.DEPENDENT_PROPERTIES
                                for _ in physical.TEMPERATURES_K[1:]))
        calculators = tuple(
            (self._physics.ThermodynamicBatchCalculator(
                grid, temperature, mass_amu=self._mass_amu,
                properties=tuple(item[0] for item in props),
            ), np.array([item[2] for item in props], dtype=np.float64),
             tuple(PROPERTY_COLUMNS.index((name, None if name in _INDEPENDENT_NAMES
                                          else temperature, unit))
                   for name, unit, _ in props))
            for temperature, props in zip(physical.TEMPERATURES_K, definitions)
            if props
        )
        self._grid, self._calculators, self._reuse = grid, calculators, reuse
        return calculators

    def evaluate(self, energy_grid, density_matrix, sample_lengths, *,
                 duplicate_descriptors):
        """Return float64 values of shape (n_rows, 30) in PROPERTY_COLUMNS order.

        Each spectrum occupies density_matrix[i, :sample_lengths[i]] on
        the common energy grid. Arbitrary right padding is ignored. The
        complete shared grid must have finite increasing nonnegative values.
        No input arrays are modified. An empty batch returns (0, 30).

        The caller MUST supply descriptors in duplicate.PROPERTY_NAMES order,
        from precisely the same zero-origin normalized physical rows (not
        from a separately prepared spectrum). No attempt is made to infer or
        verify row identity from descriptor values. Room-temperature F and
        Teff are derived from U and S. Positive-origin inputs use full native
        evaluation internally, since P13 and P16 continuation/normalization
        need not be equivalent. There is no selectable calculation strategy.
        """
        energy = np.asarray(energy_grid)
        density = np.asarray(density_matrix)
        lengths = np.asarray(sample_lengths)
        if (energy.ndim != 1 or energy.size < 2 or energy.dtype.kind not in "fiu"
                or density.ndim != 2 or density.shape[1] != energy.size
                or density.dtype.kind not in "fiu"):
            raise ValueError("Expected a real shared grid and a matching density matrix.")
        if (lengths.shape != (density.shape[0],) or lengths.dtype.kind not in "iu"
                or np.any(lengths < 2) or np.any(lengths > energy.size)):
            raise ValueError("Invalid physical sample lengths.")
        energy = np.ascontiguousarray(energy, dtype=np.float64)
        if (not np.isfinite(energy).all() or energy[0] < 0.0
                or np.any(np.diff(energy) <= 0.0)):
            raise ValueError("Invalid physical VDOS grid.")
        density = np.ascontiguousarray(density, dtype=np.float64)
        lengths = np.ascontiguousarray(lengths, dtype=np.int64)
        if duplicate.VALIDATION_TEMPERATURE_K != physical.TEMPERATURES_K[0]:
            raise ValueError("Duplicate descriptors use a different temperature.")
        descriptors = np.asarray(duplicate_descriptors)
        if (descriptors.shape != (lengths.size, len(duplicate.PROPERTY_NAMES))
                or descriptors.dtype.kind not in "fiu"):
            raise ValueError("Expected aligned real duplicate descriptors in P13 order.")
        descriptors = np.asarray(descriptors, dtype=np.float64)
        if not np.isfinite(descriptors).all():
            raise ValueError("Non-finite duplicate descriptors.")
        result = np.empty((lengths.size, len(PROPERTY_COLUMNS)), dtype=np.float64)
        if not lengths.size:
            return result

        reuse = energy[0] == 0.0
        if not reuse:
            # Never reuse descriptors from a differently normalized tail.
            energy, density, lengths = self._continue_positive_origin(energy, density, lengths)
        else:
            # Validate just the physical support. In particular, do not
            # integrate the interval from the physical endpoint to padding.
            for row, n in zip(density, lengths):
                values = row[:n]
                if not np.isfinite(values).all() or np.any(values < 0.0):
                    raise ValueError("Invalid physical VDOS density.")
                area = float(np.trapezoid(values, energy[:n]))
                if not math.isclose(area, 1.0, rel_tol=0.0, abs_tol=physical.AREA_ATOL):
                    raise ValueError("Each VDOS must have a unit integral before characterization.")

        if reuse:
            self._reuse_descriptors(result, descriptors)
        for calculator, factors, columns in self._prepare_calculators(energy, reuse):
            native = checked_native_values(
                calculator.evaluate(density, lengths), (lengths.size, factors.size),
                invalid="Invalid native ensemble thermodynamic result.",
            )
            result[:, columns] = native * factors
        if not np.isfinite(result).all():
            raise ValueError("Non-finite converted ensemble thermodynamic properties.")
        return result

    def _reuse_descriptors(self, result, descriptors):
        """Convert the unchanged P13 descriptors using the P16 definitions."""
        definitions = physical.INDEPENDENT_PROPERTIES + physical.DEPENDENT_PROPERTIES
        lookup = {name: (i, factor) for i, (name, _, factor) in enumerate(definitions)}
        converted = set()
        for j, descriptor_name in enumerate(duplicate.PROPERTY_NAMES):
            name = _DESCRIPTOR_TO_NATIVE.get(descriptor_name, descriptor_name)
            if name not in lookup or name in ("free_energy", "teff") or name in converted:
                raise ValueError("Incompatible duplicate descriptor definitions.")
            column, factor = lookup[name]
            if name == "msd":
                factor *= duplicate.MSD_MASS_AMU / self._mass_amu
            result[:, column] = descriptors[:, j] * factor
            converted.add(name)
        if converted != set(lookup) - {"free_energy", "teff"}:
            raise ValueError("Incomplete duplicate descriptor definitions.")
        # U and F are kJ/mol, S is J/(mol*K). R is J/(mol*K).
        u = result[:, lookup["internal_energy"][0]]
        entropy = result[:, lookup["entropy"][0]]
        result[:, lookup["free_energy"][0]] = (
            u - physical.TEMPERATURES_K[0] * entropy / 1000.0
        )
        result[:, lookup["teff"][0]] = u * 1000.0 / (3.0 * physical.R)

    def _continue_positive_origin(self, energy, density, lengths):
        """Reuse P16/TARA's exact tail preparation; retain a shared grid.

        The TARA tail depends on the common first energy and each row's
        first density. The longest physical row determines the shared
        extended grid; all other rows must be exact prefixes of it.
        """
        longest = int(np.argmax(lengths))
        n = int(lengths[longest])
        grid, values, _, _ = physical._physical_arrays(
            energy[:n], density[longest, :n], self._physics,
        )
        extended = np.zeros((lengths.size, grid.size), dtype=np.float64)
        extended_lengths = np.empty(lengths.size, dtype=np.int64)
        extended[longest] = values
        extended_lengths[longest] = grid.size
        for i, n in enumerate(lengths):
            if i == longest:
                continue
            e, d, _, _ = physical._physical_arrays(
                energy[:n], density[i, :n], self._physics,
            )
            if not np.array_equal(e, grid[:e.size]):
                raise ValueError("Debye-continued spectra do not share an energy grid.")
            extended[i, :e.size] = d
            extended_lengths[i] = e.size
        return grid, extended, extended_lengths
