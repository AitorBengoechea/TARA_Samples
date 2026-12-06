"""Empirical statistics of accepted stochastic thermodynamic properties.

This numerical layer does not select samples, calculate VDOS properties or
write HDF5. The caller supplies only accepted stochastic rows (not reference
ID 0), in the physical publication units established by characterization.py.
"""
from __future__ import annotations

import math

import numpy as np


PERCENTILE_LEVELS = (0.1, 1.0, 2.5, 5.0, 16.0, 25.0, 50.0,
                     75.0, 84.0, 95.0, 97.5, 99.0, 99.9)
PERCENTILE_METHOD = "linear"


def _real_array(values, ndim):
    array = np.asarray(values)
    if array.ndim != ndim or array.dtype.kind not in "fiu":
        raise ValueError(f"Expected a {ndim}-dimensional real numeric array.")
    return array


def _population_statistics(values):
    """Return JSON-compatible population moments and empirical percentiles.

    Center relative to a sample before computing the mean offset, so a
    large common baseline does not erase small fluctuations in the moments.
    Scale centered values before computing powers to avoid avoidable
    overflow/underflow in standardized third and fourth moments.
    """
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if minimum == maximum:
        mean = minimum
        std = variance = 0.0
        skewness = excess_kurtosis = None
        percentiles = [minimum] * len(PERCENTILE_LEVELS)
    else:
        shifted = values - values[0]
        mean_offset = float(np.mean(shifted))
        mean = float(values[0]) + mean_offset
        shifted -= mean_offset
        scale = max(abs(float(np.min(shifted))), abs(float(np.max(shifted))))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("Cannot represent centered ensemble values in float64.")
        shifted /= scale
        squares = shifted * shifted
        m2 = float(np.mean(squares))
        m3 = float(np.einsum("i,i->", squares, shifted) / values.size)
        m4 = float(np.einsum("i,i->", squares, squares) / values.size)
        std = scale * math.sqrt(m2)
        variance = std * std
        skewness = m3 / (m2 * math.sqrt(m2))
        excess_kurtosis = m4 / (m2 * m2) - 3.0
        percentiles = np.percentile(values, PERCENTILE_LEVELS,
                                    method=PERCENTILE_METHOD).tolist()
    result = {
        "count": int(values.size),
        "mean": mean,
        "standard_deviation": std,
        "variance": variance,
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "minimum": minimum,
        "maximum": maximum,
        "median": percentiles[PERCENTILE_LEVELS.index(50.0)],
        "percentile_levels": list(PERCENTILE_LEVELS),
        "percentiles": percentiles,
    }
    numeric = [mean, std, variance, minimum, maximum, *percentiles]
    if skewness is not None:
        numeric.extend((skewness, excess_kurtosis))
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError("Ensemble statistics cannot be represented in float64.")
    return result


def summarize_property(values, reference_value):
    """Summarize one property in physical units and relative percent.

    Relative deviation = 100 * (sample - reference) / abs(reference).
    A zero reference has no relative distribution (None). Constant
    populations, including a single sample, have undefined standardized
    moments (None), not zero skewness or zero excess kurtosis. All other
    moments use population definitions (ddof=0, no bias corrections).
    Percentiles use NumPy's linear empirical interpolation (Hyndman-Fan 7).
    The input is never modified. Empty/nonfinite/complex data are rejected;
    samples must not be silently omitted from the accepted population.
    """
    values = np.asarray(_real_array(values, 1), dtype=np.float64)
    reference = _real_array(reference_value, 0)
    reference = float(reference)
    if not values.size:
        raise ValueError("Cannot characterize an empty accepted ensemble.")
    if not np.isfinite(values).all() or not math.isfinite(reference):
        raise ValueError("Ensemble values and reference must be finite.")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            physical = _population_statistics(values)
            relative = None
            if reference != 0.0:
                deviation = (values - reference) / abs(reference)
                deviation *= 100.0
                relative = _population_statistics(deviation)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Ensemble statistics cannot be represented in float64.") from exc
    return {
        "reference_value": reference,
        "physical": physical,
        "relative_percent": relative,
    }


def summarize_ensemble(values, reference_values):
    """Summarize each column of an (accepted samples, properties) matrix.

    Reference values must follow the identical column order and physical
    units. Process columns independently, allowing a float64 memory-mapped
    matrix without materializing another full ensemble matrix. Results are
    returned in column order. No selection, weighting, or filtering occurs.
    """
    matrix = _real_array(values, 2)
    reference = _real_array(reference_values, 1)
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Expected a nonempty accepted ensemble matrix.")
    if reference.shape != (matrix.shape[1],):
        raise ValueError("Reference values must match ensemble property columns.")
    return [summarize_property(matrix[:, i], reference[i])
            for i in range(matrix.shape[1])]


DEFAULT_HISTOGRAM_BINS = 200


def _histogram_bin_count(n_bins):
    if (isinstance(n_bins, (bool, np.bool_))
            or not isinstance(n_bins, (int, np.integer)) or n_bins < 1):
        raise ValueError("Histogram bin count must be a positive integer.")
    return int(n_bins)


def histogram_property(values, reference_value, n_bins=DEFAULT_HISTOGRAM_BINS):
    """Return an empirical marginal histogram, with exact integer counts.

    Nonconstant populations use equally spaced physical edges over the full
    observed range. Bins are left-closed/right-open, except that the final
    bin includes the maximum. Relative edges are the affine transform
    100 * (edge - reference) / abs(reference); counts are shared, not
    recomputed on a separately rounded grid. A zero reference has no
    relative edges. A constant population is a point mass represented by
    one bin with two equal edges (not a finite-width density bin).

    Reject nonfinite inputs and grids that cannot be represented with
    strictly increasing float64 edges, rather than losing observations or
    silently changing the requested resolution. Never modify inputs.
    """
    n_bins = _histogram_bin_count(n_bins)
    values = np.asarray(_real_array(values, 1), dtype=np.float64)
    reference = float(_real_array(reference_value, 0))
    if not values.size:
        raise ValueError("Cannot characterize an empty accepted ensemble.")
    if not np.isfinite(values).all() or not math.isfinite(reference):
        raise ValueError("Ensemble values and reference must be finite.")
    minimum, maximum = float(np.min(values)), float(np.max(values))
    degenerate = minimum == maximum
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if degenerate:
                edges = np.array([minimum, maximum], dtype=np.float64)
                counts = np.array([values.size], dtype=np.int64)
            else:
                edges = np.linspace(minimum, maximum, n_bins + 1,
                                    dtype=np.float64)
                if (not np.isfinite(edges).all()
                        or not np.all(edges[1:] > edges[:-1])):
                    raise ValueError("Physical histogram edges are not distinct finite float64 values.")
                counts = np.histogram(values, bins=edges)[0].astype(np.int64, copy=False)
            relative = None
            if reference != 0.0:
                relative = (edges - reference) / abs(reference)
                relative *= 100.0
                if (not np.isfinite(relative).all()
                        or (not degenerate and not np.all(relative[1:] > relative[:-1]))):
                    raise ValueError("Relative histogram edges are not distinct finite float64 values.")
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Histogram edges cannot be represented in float64.") from exc
    if int(counts.sum(dtype=np.int64)) != values.size:
        raise ValueError("Histogram counts do not cover the accepted population.")
    return {
        "reference_value": reference,
        "count": int(values.size),
        "requested_n_bins": n_bins,
        "n_bins": int(counts.size),
        "degenerate": degenerate,
        "physical_bin_edges": edges.tolist(),
        "relative_percent_bin_edges": None if relative is None else relative.tolist(),
        "counts": counts.tolist(),
    }


def histogram_ensemble(values, reference_values, n_bins=DEFAULT_HISTOGRAM_BINS):
    """Return histograms in property-column order, one column at a time.

    Accepts a read-only memory-mapped matrix without constructing a full
    relative-deviation matrix. All accepted rows have equal weight.
    """
    n_bins = _histogram_bin_count(n_bins)
    matrix = _real_array(values, 2)
    reference = _real_array(reference_values, 1)
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Expected a nonempty accepted ensemble matrix.")
    if reference.shape != (matrix.shape[1],):
        raise ValueError("Reference values must match ensemble property columns.")
    return [histogram_property(matrix[:, i], reference[i], n_bins=n_bins)
            for i in range(matrix.shape[1])]
