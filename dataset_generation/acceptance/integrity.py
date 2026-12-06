"""Numerical reference, sample and multiplier integrity checks."""
from __future__ import annotations
import math

import numpy as np
import tables
from dataset_generation.persistence.traversal import iter_sample_blocks

_SAMPLE_ID_BATCH_ROWS = 65_536
_MULTIPLIER_BATCH_VALUES = 65_536


def validate_reference(energy, density) -> float:
    """Check the standardized physical VDOS without modifying its arrays.

    Unit area is required for production, even when automatic normalization
    is disabled. Use TARA's trapezoidal integration and absolute tolerance.
    """
    energy, density = np.asarray(energy), np.asarray(density)
    if (energy.ndim != 1 or energy.size < 2 or energy.shape != density.shape
            or np.iscomplexobj(energy) or np.iscomplexobj(density)):
        raise ValueError("Reference VDOS requires matching real one-dimensional arrays with at least two points.")
    if (not np.isfinite(energy).all() or not np.isfinite(density).all()
            or energy[0] != 0 or np.any(np.diff(energy) <= 0)
            or np.any(density < 0) or not np.any(density > 0)):
        raise ValueError("Reference VDOS requires finite values, a strictly increasing zero-origin grid, "
                         "and nonnegative, nonzero density.")
    area = float(np.trapezoid(density, energy))
    if not math.isfinite(area) or not math.isclose(area, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Reference VDOS must have unit integrated area (got {area:.16g}).")
    return area


def _check_sample_ids(info: tables.File) -> None:
    """Verify every stochastic ID against the structurally validated block range.

    Parameters
    ----------
    info : tables.File
        Open material file already checked by ``_dataset_summary``.

    Raises
    ------
    ValueError
        If a stored ID differs from its expected sequential position.
    """
    # PyTables child dictionaries hold only a weak reference to the parent.
    # Keep the samples group alive and iterate lazily, even if the node cache
    # evicts it while traversing a large number of cases.
    for block in iter_sample_blocks(info):
        first = int(block._v_attrs.first_sample_id)
        ids = block.sample_id
        for start in range(0, ids.shape[0], _SAMPLE_ID_BATCH_ROWS):
            stop = min(start + _SAMPLE_ID_BATCH_ROWS, ids.shape[0])
            expected = np.arange(first + start, first + stop, dtype=np.int64)
            actual = ids[start:stop]
            if not np.array_equal(actual, expected):
                offset = int(np.flatnonzero(actual != expected)[0])
                raise ValueError(
                    f"Invalid stochastic sample ID in {ids._v_pathname} "
                    f"at row {start + offset}: expected {expected[offset]}, got {actual[offset]}."
                )


def _check_multipliers(info: tables.File) -> int:
    """Verify all stored dimensionless multipliers in bounded row batches.

    Parameters
    ----------
    info : tables.File
        Open material file already checked by ``_dataset_summary``.

    Returns
    -------
    int
        Number of stored scalar multipliers successfully checked.

    Raises
    ------
    ValueError
        If a multiplier is non-finite or outside the inclusive interval [-1, 1].
    """
    count = 0
    for block in iter_sample_blocks(info):
        for name in ("spatial_multipliers", "amplitude_multipliers"):
            if name not in block._v_children:
                continue  # Coupled cases omit redundant amplitude multipliers.
            array = block._v_children[name]
            batch_rows = max(1, _MULTIPLIER_BATCH_VALUES // array.shape[1])
            for start in range(0, array.shape[0], batch_rows):
                values = array[start:start + batch_rows]
                invalid = ~np.isfinite(values) | (values < -1.0) | (values > 1.0)
                if invalid.any():
                    row, column = np.unravel_index(invalid.argmax(), invalid.shape)
                    raise ValueError(
                        f"Invalid stochastic multiplier in {array._v_pathname} "
                        f"at row {start + row}, column {column}: {values[row, column]}; "
                        "expected a finite value in [-1, 1]."
                    )
                count += values.size
    return count


def _check_reference(info: tables.File, expected: tuple) -> None:
    """Require exact preservation of the original standardized reference.

    Parameters
    ----------
    info : tables.File
        Open material file already checked by ``_dataset_summary``.
    expected : tuple
        Original energy array, density array and energy-origin flag.

    Raises
    ------
    ValueError
        If any stored reference value differs from the original.
    """
    energy, density, origin = expected
    reference = info.root.reference
    if not np.array_equal(reference.energy_ev[:], energy):
        raise ValueError("Reference sample_id=0: energy_ev differs from original.")
    if not np.array_equal(reference.density_per_ev[:], density):
        raise ValueError("Reference sample_id=0: density_per_ev differs from original.")
    if reference._v_attrs.original_starts_at_zero != origin:
        raise ValueError("Reference sample_id=0: original_starts_at_zero differs from original.")


def _compare_sample(spectrum, expected):
    """Require equal physical support and strict numerical agreement with generation."""
    energy, density = expected
    if spectrum.energy_grid.shape != energy.shape or spectrum.density_values.shape != density.shape:
        raise ValueError("Reconstructed spectrum has a different physical support length.")
    np.testing.assert_allclose(spectrum.energy_grid, energy, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(spectrum.density_values, density, rtol=1e-12, atol=1e-12)
