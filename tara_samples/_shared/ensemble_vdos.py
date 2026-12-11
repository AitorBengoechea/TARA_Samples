"""Read the optional schema-6 accepted-population VDOS summary.

This is a data contract, not a spectrum reconstruction or selection algorithm.
The reference is associated with the summary but is not a population member.
"""
from __future__ import annotations

import numpy as np
import tables


GRID_RTOL = 1e-10
GRID_ATOL = 1e-12
FIELDS = ("energy_ev", "mean_per_ev", "std_per_ev", "min_per_ev", "max_per_ev")
CONVENTIONS = dict(
    population="all_accepted_stochastic_samples", sample_weighting="equal",
    reference_included=False, rejected_duplicates_included=False,
    variance_convention="population_ddof_0",
    aggregation_method="centered_batch_moment_merge",
    support_treatment="zero_outside_physical_support", grid_alignment="shared_prefix",
    grid_rtol=GRID_RTOL, grid_atol=GRID_ATOL,
    density_representation="normalized_physical_vdos", reference_sample_id=0,
)


def population_count(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not 0 < value <= np.iinfo(np.int64).max):
        raise ValueError("Invalid VDOS accepted population count.")
    return int(value)


def check_grid(grid):
    if (grid.dtype != np.float64 or grid.ndim != 1 or grid.size < 2
            or not np.isfinite(grid).all() or grid[0] < 0
            or np.any(grid[1:] <= grid[:-1])):
        raise ValueError("Invalid VDOS energy grid.")


def validate_arrays(arrays, reference_grid, count):
    """Check shape, precision, support and nonnegative empirical statistics."""
    count = population_count(count)
    if set(arrays) != set(FIELDS):
        raise ValueError("Incomplete VDOS statistical arrays.")
    grid = arrays["energy_ev"]
    check_grid(grid)
    check_grid(reference_grid)
    if (len(grid) < len(reference_grid)
            or not np.array_equal(grid[:len(reference_grid)], reference_grid)):
        raise ValueError("VDOS summary grid does not preserve the reference prefix.")
    for key in FIELDS[1:]:
        values = arrays[key]
        if (values.dtype != np.float64 or values.shape != grid.shape
                or not np.isfinite(values).all() or np.any(values < 0)):
            raise ValueError(f"Invalid VDOS statistical array: {key}.")
    lo, hi = arrays["min_per_ev"], arrays["max_per_ev"]
    mean, std = arrays["mean_per_ev"], arrays["std_per_ev"]
    # A mean is bounded by the extrema, allowing float64 reduction rounding.
    # Population SD cannot exceed half the range (Popoviciu's inequality).
    # Constant points and singleton populations have exact zero spread.
    tolerance = 64 * np.finfo(np.float64).eps * hi
    if (np.any(lo > hi) or np.any(lo - mean > tolerance)
            or np.any(mean - hi > tolerance)
            or np.any(std - (hi - lo) / 2 > tolerance)):
        raise ValueError("Inconsistent VDOS extrema or population moments.")
    constant = lo == hi
    if np.any(std[constant] != 0) or np.any(mean[constant] != lo[constant]):
        raise ValueError("Inconsistent constant VDOS statistics.")
    if count == 1 and not np.all(constant):
        raise ValueError("Inconsistent singleton VDOS statistics.")
    if not np.any(arrays["mean_per_ev"] > 0):
        raise ValueError("Empty VDOS mean density.")


def read_ensemble_vdos(dataset, *, accepted_samples=None):
    """Return validated float64 arrays and the accepted-population count.

    Call only for a present group. This never reconstructs spectra or treats
    an absent historical characterization as zero density.
    """
    try:
        root = dataset.get_node("/ensemble/vdos")
        reference = dataset.root.reference
        if not isinstance(root, tables.Group) or set(root._v_children) != set(FIELDS):
            raise ValueError("Invalid ensemble VDOS group layout.")
        count = population_count(root._v_attrs.accepted_samples)
        if accepted_samples is not None and count != population_count(accepted_samples):
            raise ValueError("Ensemble VDOS population mismatch.")
        if (not dataset.root._v_attrs.dataset_id
                or root._v_attrs.source_dataset_id != dataset.root._v_attrs.dataset_id
                or reference._v_attrs.sample_id != 0):
            raise ValueError("Invalid ensemble VDOS source identity.")
        for name, value in CONVENTIONS.items():
            if root._v_attrs[name] != value:
                raise ValueError(f"Invalid ensemble VDOS convention: {name}.")
        arrays = {}
        for key in FIELDS:
            node = root._f_get_child(key)
            unit = "eV" if key == "energy_ev" else "eV^-1"
            if (not isinstance(node, tables.Array) or node.dtype != np.float64
                    or len(node.shape) != 1 or node._v_attrs.unit != unit):
                raise ValueError(f"Invalid ensemble VDOS dataset: {key}.")
            arrays[key] = node.read()
        validate_arrays(arrays, reference.energy_ev[:], count)
    except (tables.NoSuchNodeError, AttributeError, KeyError) as error:
        raise ValueError("Missing ensemble VDOS storage or metadata.") from error
    return {"accepted_samples": count, **arrays}


def read_optional_ensemble_vdos(dataset, metadata, *, accepted_samples, required=False):
    """Enforce group/flag consistency; unchanged historical files may omit both."""
    present = "/ensemble/vdos" in dataset
    flag = metadata.get("has_ensemble_vdos", False)
    if type(flag) is not bool or flag != present:
        raise ValueError("Inconsistent ensemble VDOS metadata flag or group.")
    if not present:
        if required and metadata.get("state") == "solid":
            raise ValueError("Missing required ensemble VDOS group.")
        return None
    if metadata.get("state") != "solid":
        raise ValueError("Unexpected ensemble VDOS for a non-solid material.")
    return read_ensemble_vdos(dataset, accepted_samples=accepted_samples)
