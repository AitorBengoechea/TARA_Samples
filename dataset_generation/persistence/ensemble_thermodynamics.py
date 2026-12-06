"""Additive schema-6 storage of accepted-ensemble thermodynamic summaries."""
from __future__ import annotations

import numpy as np
import tables

from dataset_generation.analysis.thermodynamic_definitions import TEMPERATURES_K
from dataset_generation.analysis.ensemble_statistics import DEFAULT_HISTOGRAM_BINS, PERCENTILE_LEVELS, PERCENTILE_METHOD
from dataset_generation.analysis.thermodynamic_definitions import PROPERTY_COLUMNS
from dataset_generation.persistence.reference_thermodynamics import read_reference_thermodynamics

_CONVENTIONS = dict(
    population="all_accepted_stochastic_samples", reference_included=False,
    rejected_duplicates_included=False, sample_weighting="equal",
    variance_convention="population_ddof_0", kurtosis_convention="excess",
    percentile_method=PERCENTILE_METHOD, histogram_bins=DEFAULT_HISTOGRAM_BINS,
    histogram_convention="left_closed_right_open_except_last;constant_point_mass",
    relative_deviation="100*(sample-reference)/abs(reference)", numerical_precision="float64",
)
_FIELDS = (("mean", "mean"), ("std", "standard_deviation"), ("variance", "variance"),
           ("skewness", "skewness"), ("excess_kurtosis", "excess_kurtosis"),
           ("minimum", "minimum"), ("maximum", "maximum"), ("median", "median"))
_UNDEFINED = {"skewness", "excess_kurtosis"}
from dataset_generation.persistence.property_names import STORED_PROPERTY_NAMES as _NAMES


def _count(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not 0 < value <= np.iinfo(np.int64).max):
        raise ValueError("Invalid accepted population count.")
    return int(value)


def _reference_values(dataset):
    result = read_reference_thermodynamics(dataset)
    return np.concatenate((result["temperature_independent"]["values"],
                           np.ravel(result["temperature_dependent"]["values"])))


def _array(dataset, parent, name, value, unit, dtype=np.float64):
    node = dataset.create_array(parent, name, np.asarray(value, dtype=dtype))
    node._v_attrs.unit = unit
    return node


def _read_array(parent, name, shape, unit, dtype=np.float64, *, allow_nan=False):
    node = parent._f_get_child(name)
    if (not isinstance(node, tables.Array) or node.shape != shape
            or node.dtype != np.dtype(dtype) or node._v_attrs.unit != unit):
        raise ValueError(f"Invalid ensemble dataset: {node._v_pathname}.")
    values = np.asarray(node.read())
    if not (np.isfinite(values) | (allow_nan & np.isnan(values))).all():
        raise ValueError(f"Non-finite ensemble dataset: {node._v_pathname}.")
    return values


def _stat_unit(key, unit):
    return "1" if key in _UNDEFINED else (f"({unit})^2" if key == "variance" else unit)


def _write_stats(dataset, group, name, summary, unit, count):
    if _count(summary["count"]) != count or list(summary["percentile_levels"]) != list(PERCENTILE_LEVELS):
        raise ValueError("Invalid statistical population or percentiles.")
    parent = dataset.create_group(group, name)
    for node_name, key in _FIELDS:
        value = summary[key]
        if value is None and key not in _UNDEFINED:
            raise ValueError(f"Unexpected undefined statistic: {key}.")
        node = _array(dataset, parent, node_name, np.nan if value is None else value, _stat_unit(key, unit))
        if key in _UNDEFINED:
            node._v_attrs.defined = value is not None
    _array(dataset, parent, "percentile_values", summary["percentiles"], unit)


def _read_stats(parent, unit, count):
    result = {"count": count}
    for name, key in _FIELDS:
        value = float(_read_array(parent, name, (), _stat_unit(key, unit), allow_nan=key in _UNDEFINED))
        if key in _UNDEFINED:
            defined = parent._f_get_child(name)._v_attrs.defined
            if not isinstance(defined, (bool, np.bool_)) or bool(defined) != bool(np.isfinite(value)):
                raise ValueError("Invalid undefined-statistic marker.")
            value = value if defined else None
        result[key] = value
    p = _read_array(parent, "percentile_values", (len(PERCENTILE_LEVELS),), unit)
    result.update(percentile_levels=list(PERCENTILE_LEVELS), percentiles=p.tolist())
    lo, hi = result["minimum"], result["maximum"]
    constant = lo == hi
    mean_tolerance = 4 * np.finfo(float).eps * max(abs(lo), abs(hi))
    if (lo > hi or result["mean"] < lo - mean_tolerance
            or result["mean"] > hi + mean_tolerance or result["standard_deviation"] < 0 or result["variance"] < 0
            or result["variance"] != (result["standard_deviation"] * result["standard_deviation"])
            or not np.all(p[1:] >= p[:-1]) or p[0] < lo or p[-1] > hi
            or result["median"] != p[PERCENTILE_LEVELS.index(50.)]
            or any((result[k] is None) != constant for k in _UNDEFINED)
            or (constant and (result["standard_deviation"] != 0 or result["variance"] != 0
                              or result["mean"] != lo))):
        raise ValueError("Inconsistent ensemble statistical values.")
    return result


def _check_relative_statistics(physical, relative, ref):
    """Check affine consistency, allowing rounding in independently reduced columns.

    Centered moments become ill-conditioned when the spread is comparable
    to floating-point rounding in the translated data. Use a scale-aware
    tolerance, rather than a fixed percentage of a possibly zero mean.
    """
    eps = np.finfo(np.float64).eps
    denominator = abs(ref)
    def transform(value):
        return (value - ref) / denominator * 100.0

    # Physical means/quantiles have already been rounded to float64. Their
    # subsequent subtraction from ref can magnify that rounding near zero.
    scale = max(abs(physical["minimum"]), abs(physical["maximum"]), denominator)
    atol = 64 * eps * (scale / denominator) * 100.0
    for key in ("mean", "minimum", "maximum", "median", "percentiles"):
        expected = transform(np.asarray(physical[key], dtype=np.float64))
        if not np.allclose(relative[key], expected, rtol=1e-10, atol=atol):
            raise ValueError(f"Inconsistent relative ensemble statistic: {key}.")
    std = physical["standard_deviation"] / denominator * 100.0
    # The deviation transform itself rounds each observation. Its maximum
    # absolute magnitude bounds that rounding, including when spread is tiny.
    rounding = 64 * eps * max(abs(relative["minimum"]), abs(relative["maximum"]), std)
    if not np.isclose(relative["standard_deviation"], std, rtol=1e-10, atol=rounding):
        raise ValueError("Inconsistent relative ensemble standard deviation.")
    for key in _UNDEFINED:
        a, b = physical[key], relative[key]
        if (a is None) != (b is None):
            raise ValueError(f"Inconsistent relative ensemble statistic: {key}.")
        if a is not None:
            # Standardized moments are invariant under positive affine scaling,
            # up to roundoff amplified by the inverse distribution width.
            tolerance = 1e-10 + rounding / max(std, np.finfo(float).tiny)
            if not np.isclose(a, b, rtol=tolerance, atol=tolerance):
                raise ValueError(f"Inconsistent relative ensemble statistic: {key}.")


def _property_group(dataset, root, name, temperature, *, create=False):
    section = root.temperature_independent if temperature is None else root.temperature_dependent
    name = _NAMES.get(name, name)
    if create and name not in section._v_children:
        dataset.create_group(section, name)
    group = section._f_get_child(name)
    if temperature is None:
        return group
    child = f"t_{TEMPERATURES_K.index(temperature):04d}"
    if create:
        group = dataset.create_group(group, child)
        group._v_attrs.temperature_k = temperature
    else:
        group = group._f_get_child(child)
        if group._v_attrs.temperature_k != temperature:
            raise ValueError("Invalid ensemble property temperature.")
    return group


def _write_property(dataset, group, summary, histogram, ref, unit, count):
    if (summary["reference_value"] != ref or histogram["reference_value"] != ref
            or _count(histogram["count"]) != count
            or histogram["requested_n_bins"] != DEFAULT_HISTOGRAM_BINS):
        raise ValueError("Ensemble summary does not match the reference or population.")
    relative = summary["relative_percent"]
    available = ref != 0.0
    if (relative is not None) != available or (histogram["relative_percent_bin_edges"] is not None) != available:
        raise ValueError("Invalid relative ensemble representation.")
    group._v_attrs.relative_available = bool(available)
    group._v_attrs.unit = unit
    _write_stats(dataset, group, "physical", summary["physical"], unit, count)
    if available:
        _write_stats(dataset, group, "relative", relative, "%", count)
    h = dataset.create_group(group, "histogram")
    h._v_attrs.degenerate = histogram["degenerate"]
    h._v_attrs.n_bins = histogram["n_bins"]
    counts = np.asarray(histogram["counts"])
    if counts.dtype.kind not in "iu" or np.any(counts < 0) or np.any(counts > count):
        raise ValueError("Invalid ensemble histogram counts.")
    _array(dataset, h, "counts", counts, "1", np.int64)
    _array(dataset, h, "physical_bin_edges", histogram["physical_bin_edges"], unit)
    if available:
        _array(dataset, h, "relative_bin_edges", histogram["relative_percent_bin_edges"], "%")


def _read_property(group, ref, unit, count):
    available = ref != 0.0
    if (group._v_attrs.unit != unit or group._v_attrs.relative_available != available
            or ("relative" in group._v_children) != available):
        raise ValueError("Invalid ensemble property units or relative availability.")
    physical = _read_stats(group.physical, unit, count)
    relative = _read_stats(group.relative, "%", count) if available else None
    if available:
        _check_relative_statistics(physical, relative, ref)
    h = group.histogram
    degenerate = physical["minimum"] == physical["maximum"]
    n = 1 if degenerate else DEFAULT_HISTOGRAM_BINS
    if h._v_attrs.degenerate != degenerate or h._v_attrs.n_bins != n:
        raise ValueError("Invalid ensemble histogram resolution.")
    counts = _read_array(h, "counts", (n,), "1", np.int64)
    edges = _read_array(h, "physical_bin_edges", (n+1,), unit)
    if (np.any(counts < 0) or sum(map(int, counts)) != count
            or edges[0] != physical["minimum"] or edges[-1] != physical["maximum"]
            or (not degenerate and not np.all(edges[1:] > edges[:-1]))
            or (degenerate and edges[0] != edges[1])):
        raise ValueError("Invalid ensemble histogram coverage or edges.")
    if ("relative_bin_edges" in h._v_children) != available:
        raise ValueError("Invalid relative histogram availability.")
    rel_edges = None
    if available:
        rel_edges = _read_array(h, "relative_bin_edges", (n+1,), "%")
        expected = (edges - ref) / abs(ref) * 100.0
        if (not np.array_equal(rel_edges, expected)
                or (not degenerate and not np.all(rel_edges[1:] > rel_edges[:-1]))
                or rel_edges[0] != relative["minimum"] or rel_edges[-1] != relative["maximum"]):
            raise ValueError("Invalid relative histogram edges.")
    return ({"reference_value": float(ref), "physical": physical, "relative_percent": relative},
            {"reference_value": float(ref), "count": count, "requested_n_bins": DEFAULT_HISTOGRAM_BINS,
             "n_bins": n, "degenerate": degenerate, "physical_bin_edges": edges.tolist(),
             "relative_percent_bin_edges": None if rel_edges is None else rel_edges.tolist(),
             "counts": counts.tolist()})


def read_ensemble_thermodynamics(dataset, *, accepted_samples=None):
    """Return (statistics, histograms) in PROPERTY_COLUMNS order, validating layout.

    Pass the actual accepted population for cross-checking when available.
    Legacy files without this optional group remain readable by existing readers.
    """
    root = dataset.root.ensemble.thermodynamics
    count = _count(root._v_attrs.accepted_samples)
    if accepted_samples is not None and count != _count(accepted_samples):
        raise ValueError("Ensemble characterization population mismatch.")
    for key, value in _CONVENTIONS.items():
        if root._v_attrs[key] != value:
            raise ValueError(f"Invalid ensemble statistical convention: {key}.")
    if (not np.array_equal(_read_array(root, "temperatures_k", (len(TEMPERATURES_K),), "K"), TEMPERATURES_K)
            or not np.array_equal(_read_array(root, "percentiles", (len(PERCENTILE_LEVELS),), "%"), PERCENTILE_LEVELS)):
        raise ValueError("Invalid ensemble temperature or percentile grid.")
    statistics, histograms = [], []
    for (name, temperature, unit), ref in zip(PROPERTY_COLUMNS, _reference_values(dataset)):
        group = _property_group(dataset, root, name, temperature)
        summary, histogram = _read_property(group, ref, unit, count)
        statistics.append(summary)
        histograms.append(histogram)
    return statistics, histograms


def write_ensemble_thermodynamics(dataset, statistics, histograms, *, accepted_samples):
    """Store approved summaries only and verify exact round-trip readback.

    Requires the already-written P16 reference and a known accepted count.
    No existing groups are overwritten. Remove partially written groups on
    handled errors. Production acceptance is separate from this numerical I/O.
    """
    count = _count(accepted_samples)
    if len(statistics) != len(PROPERTY_COLUMNS) or len(histograms) != len(PROPERTY_COLUMNS):
        raise ValueError("Expected all 30 ensemble property summaries and histograms.")
    references = _reference_values(dataset)
    created = "ensemble" not in dataset.root._v_children
    parent = dataset.create_group("/", "ensemble") if created else dataset.root.ensemble
    root = dataset.create_group(parent, "thermodynamics")
    try:
        root._v_attrs.accepted_samples = np.int64(count)
        for key, value in _CONVENTIONS.items():
            root._v_attrs[key] = value
        _array(dataset, root, "temperatures_k", TEMPERATURES_K, "K")
        _array(dataset, root, "percentiles", PERCENTILE_LEVELS, "%")
        dataset.create_group(root, "temperature_independent")
        dataset.create_group(root, "temperature_dependent")
        for (name, temperature, unit), ref, summary, histogram in zip(
                PROPERTY_COLUMNS, references, statistics, histograms):
            group = _property_group(dataset, root, name, temperature, create=True)
            _write_property(dataset, group, summary, histogram, ref, unit, count)
        if read_ensemble_thermodynamics(dataset, accepted_samples=count) != (list(statistics), list(histograms)):
            raise ValueError("Ensemble thermodynamics round-trip failed.")
    except Exception:
        dataset.remove_node(parent if created else root, recursive=True)
        raise


def validate_stored_ensemble(dataset, metadata, emit, *, accepted_samples, required=False):
    """Validate new solid production files; legacy files can omit the group."""
    root = dataset.root
    present = ("ensemble" in root._v_children
               and "thermodynamics" in root.ensemble._v_children)
    solid = metadata.get("state") == "solid"
    if not (present or metadata.get("has_ensemble_thermodynamics", False) or (required and solid)):
        return
    emit("ENSEMBLE THERMODYNAMIC CHARACTERIZATION")
    try:
        if not present:
            raise ValueError("Missing required ensemble thermodynamics group.")
        if not solid:
            raise ValueError("Unexpected ensemble thermodynamics for a non-solid material.")
        if required and metadata.get("has_ensemble_thermodynamics") is not True:
            raise ValueError("Missing required ensemble thermodynamics metadata flag.")
        statistics, _ = read_ensemble_thermodynamics(dataset, accepted_samples=accepted_samples)
    except Exception as error:
        emit(f"Ensemble thermodynamic acceptance: FAILED — {error}")
        raise
    emit(f"Statistical population: {accepted_samples}")
    emit(f"Accepted stochastic samples: {accepted_samples}")
    emit(f"Characterized quantities: {len(statistics)}")
    emit("Reference sample included: No")
    emit("Rejected duplicates included: No")
    emit("Statistical weighting: Equal")
    emit("Variance convention: Population")
    emit("Kurtosis convention: Excess")
    emit(f"Histogram resolution: {DEFAULT_HISTOGRAM_BINS} bins (constant distributions: point mass)")
    emit("Histogram population coverage: PASS")
    emit("Physical units: PASS")
    emit("Relative representation: PASS")
    emit("HDF5 characterization: PASS")
    emit("Ensemble thermodynamic acceptance: PASS")
