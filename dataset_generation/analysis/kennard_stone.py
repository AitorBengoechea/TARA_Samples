"""Deterministic, linear-storage coverage selection for XS characterization."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from dataset_generation.analysis.thermodynamic_definitions import (
    PROPERTY_COLUMNS,
    TEMPERATURES_K,
)


def feature_indices(temperature_k: float) -> tuple[int, ...]:
    """Return the ordered thermodynamic columns for one XS temperature.

    Parameters
    ----------
    temperature_k : float
        One of the existing characterization temperatures in kelvin.

    Returns
    -------
    tuple of int
        Indices of the temperature-independent columns followed by the
        temperature-dependent columns at the requested temperature.
    """
    if temperature_k not in TEMPERATURES_K:
        raise ValueError("Select one of the thermodynamic characterization temperatures.")
    return tuple(index for index, (_, temperature, _) in enumerate(PROPERTY_COLUMNS)
                 if temperature is None or temperature == temperature_k)


def _validate_input(properties, n_samples):
    """Validate the aligned stochastic property matrix and requested count."""
    values = np.asarray(properties)
    if (values.ndim != 2 or values.shape[1] != len(PROPERTY_COLUMNS)
            or not values.shape[0] or values.dtype.kind != "f"
            or values.dtype.itemsize != 8):
        raise ValueError("Expected a nonempty float64 matrix with the thermodynamic property columns.")
    if (isinstance(n_samples, (bool, np.bool_))
            or not isinstance(n_samples, (int, np.integer)) or n_samples < 1):
        raise ValueError("XS selection count must be a positive integer.")
    return values, min(int(n_samples), len(values))


def _standardize_column(column):
    """Standardize an owned float64 column in place; constants become zero.

    Use equal feature weighting and population standard deviation (ddof=0).
    Scaling about the midpoint first avoids overflow or underflow from
    squaring properties with very different physical magnitudes.
    """
    if not np.isfinite(column).all():
        raise ValueError("XS selection properties must be finite.")
    lower, upper = float(column.min()), float(column.max())
    if lower == upper:
        column.fill(0.0)
        return
    column -= lower / 2.0 + upper / 2.0
    maximum = max(abs(float(column.min())), abs(float(column.max())))
    column /= maximum
    column -= column.mean(dtype=np.float64)
    deviation = column.std(dtype=np.float64, ddof=0)
    if not np.isfinite(deviation) or deviation <= 0.0:
        raise ValueError("Could not standardize a nonconstant XS selection property.")
    column /= deviation


def _standardized_features(values, indices):
    """Copy and standardize only the columns for one temperature.

    Parameters
    ----------
    values : ndarray
        Aligned accepted rows, including all physical thermodynamic columns.
    indices : tuple of int
        Columns included in the temperature-specific selection.

    Returns
    -------
    ndarray
        C-contiguous float64 matrix of shape (accepted_count, feature_count).
        The original property store is not modified.
    """
    matrix = np.empty((len(values), len(indices)), dtype=np.float64)
    # Copy one property at a time, including noncontiguous/memmapped stores.
    for output, source in enumerate(indices):
        column = matrix[:, output]
        column[:] = values[:, source]
        _standardize_column(column)
    return matrix


def _greedy_positions(features, count):
    """Select ordered row positions by approximate-pair Kennard–Stone.

    Parameters
    ----------
    features : ndarray
        Standardized C-contiguous float64 rows.
    count : int
        Positive number of distinct rows to select, at most the row count.

    Returns
    -------
    ndarray
        Zero-based positions in greedy selection order.

    Notes
    -----
    The first point is farthest from the standardized centroid; the second
    is farthest from the first. This is a deterministic approximation to the
    classical globally farthest pair, not an exact diameter calculation.
    Every subsequent point maximizes its distance to the nearest selected
    point. Squared Euclidean distances preserve the same greedy ordering.
    Two length-N distance buffers replace a full N-by-N matrix.
    """
    distances = np.empty((len(features), 1), dtype=np.float64)
    nearest = np.empty(len(features), dtype=np.float64)
    centroid = features.mean(axis=0, keepdims=True, dtype=np.float64)
    cdist(features, centroid, "sqeuclidean", out=distances)
    position = int(np.argmax(distances[:, 0]))
    selected = np.empty(count, dtype=np.int64)

    for step in range(count):
        selected[step] = position
        if step + 1 == count:
            break
        cdist(features, features[position:position + 1], "sqeuclidean", out=distances)
        if step == 0:
            nearest[:] = distances[:, 0]
        else:
            np.minimum(nearest, distances[:, 0], out=nearest)
        # np.argmax breaks exact ties at the first row: the lowest stored ID.
        nearest[position] = -np.inf
        position = int(np.argmax(nearest))
    return selected


def select_xs_sample_ids(properties, n_samples: int) -> np.ndarray:
    """Select original stochastic sample IDs for each characterization temperature.

    Parameters
    ----------
    properties : ndarray
        Float64 physical thermodynamic values of shape (accepted_count, 30),
        in PROPERTY_COLUMNS order. Row zero corresponds to stochastic sample
        ID 1, with increasing contiguous IDs, as in EnsemblePropertyStore.values.
        Reference ID 0 is not present.
    n_samples : int
        Target selected stochastic count per temperature. If the accepted
        population is smaller, select all its rows without replacement.

    Returns
    -------
    ndarray
        int64 array of shape (len(TEMPERATURES_K), min(n_samples, accepted_count)).
        Each row contains distinct, increasing original positive sample IDs
        for the corresponding temperature in TEMPERATURES_K order.

    Notes
    -----
    Each temperature independently uses the six temperature-independent
    and six applicable temperature-dependent columns, standardized using
    the complete accepted population. A constant property contributes zero
    distance. The subset covers feature space; it is not a statistically
    representative or unbiased estimate of full-ensemble XS variability.
    Auxiliary storage is linear in accepted_count, not quadratic. The input
    is read-only and no random state is used or modified.
    """
    values, count = _validate_input(properties, n_samples)
    if count == len(values):
        # Returning every accepted ID requires no distance calculations, but
        # invalid property values must not be silently accepted.
        for index in range(values.shape[1]):
            if not np.isfinite(values[:, index]).all():
                raise ValueError("XS selection properties must be finite.")
        return np.tile(np.arange(1, count + 1, dtype=np.int64),
                       (len(TEMPERATURES_K), 1))

    result = np.empty((len(TEMPERATURES_K), count), dtype=np.int64)
    for row, temperature in enumerate(TEMPERATURES_K):
        features = _standardized_features(values, feature_indices(temperature))
        positions = _greedy_positions(features, count)
        result[row] = np.sort(positions) + 1
        # Release this temperature's matrix before allocating the next one.
        del features
    return result
