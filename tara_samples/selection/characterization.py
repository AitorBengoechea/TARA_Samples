"""Compact report summaries of already selected spectra and native features.

This module does not select samples, alter spectra, or calculate candidate
thermodynamics. Only the independent reference receives a native calculation.
"""

import json
from .spectral_summary import _arrays, summarize_spectra

from .. import dataset as published
from .._shared.thermodynamics import checked_native_values
from .._shared.physical_units import (
    AREA_ATOL, INDEPENDENT_PROPERTIES, DEPENDENT_PROPERTIES,
)

_HISTOGRAM_BINS = 24


def summarize_features(ids, features, result, properties, reference_native):
    """Use shared audited physical conversions and common histogram edges.

    The native feature matrix and the classifier mask remain unchanged.
    Histogram fractions normalize separately within each population. Standard
    deviation is the population statistic (ddof=0); quantiles are linear.
    """
    import numpy as np

    ids = np.asarray(ids)
    mask = np.asarray(result.inlier_mask)
    values = checked_native_values(features, (len(ids), len(properties)),
                                  invalid="Invalid report thermodynamic features.")
    reference_native = checked_native_values(reference_native, (len(properties),),
                                            invalid="Invalid reference thermodynamics for report.")
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
            or ids[0] <= 0 or np.any(np.diff(ids) <= 0)
            or mask.shape != ids.shape or mask.dtype.kind != "b"):
        raise ValueError("Invalid candidate IDs or inlier mask for report.")
    selected_ids = np.asarray(result.selected_ids, dtype=np.int64)
    positions = np.searchsorted(ids, selected_ids)
    if (not len(positions) or np.any(positions >= len(ids))
            or not np.array_equal(ids[positions], selected_ids)
            or not np.all(mask[positions]) or len(set(result.selected_ids)) != len(positions)):
        raise ValueError("Selected IDs are not distinct statistical inliers.")
    definitions = {name: (unit, factor) for name, unit, factor in
                   INDEPENDENT_PROPERTIES + DEPENDENT_PROPERTIES}
    columns = []
    for index, name in enumerate(properties):
        unit, factor = definitions[name]
        column = values[:, index] * factor
        reference = float(reference_native[index] * factor)
        if not np.isfinite(column).all() or not np.isfinite(reference):
            raise ValueError("Nonfinite physical report thermodynamics.")
        eligible, chosen = column[mask], column[positions]
        lo, hi = min(float(column.min()), reference), max(float(column.max()), reference)
        # Provide readable common bins even for a point mass or near-identical values.
        margin = max(abs(lo), abs(hi), 1e-12) * 1e-12
        if hi - lo < margin:
            lo -= margin
            hi += margin
        edges = np.linspace(lo, hi, _HISTOGRAM_BINS + 1)
        if not np.all(np.diff(edges) > 0):
            raise ValueError("Invalid common thermodynamic histogram edges.")
        populations = {}
        for label, population in (("candidates", column), ("inliers", eligible), ("selected", chosen)):
            counts, _ = np.histogram(population, bins=edges)
            if int(counts.sum()) != len(population):
                raise ValueError("Thermodynamic histogram lost population members.")
            populations[label] = counts.tolist()
        p5, median, p95 = np.percentile(chosen, (5, 50, 95), method="linear")
        columns.append({"name": name, "unit": unit, "reference": reference,
                        "mean": float(chosen.mean()), "std": float(chosen.std(ddof=0)),
                        "median": float(median), "p5": float(p5), "p95": float(p95),
                        "edges": edges.tolist(), "counts": populations})
    return {"properties": columns, "candidate_count": len(ids),
            "inlier_count": int(mask.sum()), "selected_count": len(positions)}


def physical_thermodynamics_supported(data, metadata, x, y):
    """Check physical VDOS prerequisites for report and portable values."""
    import numpy as np

    return (x[0] == 0.0 and metadata.get("auto_normalize_reference") is True
            and abs(float(np.trapezoid(y, x)) - 1.0) <= AREA_ATOL
            and all(str(case._v_attrs.evaluation_mode) == "stochastic"
                    for case in data.root.samples._f_iter_nodes("Group")))


def selected_thermodynamics(ids, features, selected_ids, properties, reference_native):
    """Retain only the exact selected feature rows and the reference, in index order."""
    import numpy as np

    ids = np.asarray(ids)
    selected = np.asarray(selected_ids, dtype=np.int64)
    positions = np.searchsorted(ids, selected)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(selected)
            or np.any(positions >= len(ids)) or not np.array_equal(ids[positions], selected)
            or selected[0] <= 0 or np.any(np.diff(selected) <= 0)):
        raise ValueError("Invalid selected thermodynamic row mapping.")
    values = checked_native_values(np.asarray(features)[positions], (len(selected), len(properties)),
                                  invalid="Invalid selected thermodynamic rows.")
    reference = checked_native_values(reference_native, (len(properties),),
                                     invalid="Invalid reference thermodynamics.")
    return {"source_sample_ids": [0, *selected.tolist()], "properties": list(properties),
            "native_values": np.vstack((reference, values)).tolist()}


def characterize_selection(scan, ids, features, result, policy):
    """Characterize the exact selected IDs before the scan matrix is released."""
    import numpy as np
    import tables

    calculation = scan.calculation
    with tables.open_file(calculation.dataset, mode="r") as data:
        if str(data.root._v_attrs.dataset_id) != calculation.dataset_id:
            raise ValueError("Dataset identity changed during report characterization.")
        metadata = json.loads(data.root._v_attrs.metadata_json)
        reference = published._read_reference(data, metadata)
        x, y = _arrays(reference)
        spectra = summarize_spectra(reference, published._reconstruct(
            data, metadata, result.selected_ids, reference=reference), result.selected_ids)
        # P16 conversions assume unit-normalized, zero-origin atomic VDOS.
        # Do not silently publish physical units for positive-origin, preview,
        # unnormalized inputs; the native selection remains valid.
        physical = physical_thermodynamics_supported(data, metadata, x, y)
        from analyzer.physics.thermodynamics import ThermodynamicBatchCalculator

        calculator = ThermodynamicBatchCalculator(
            x, calculation.temperature_k, properties=calculation.properties,
            mass_amu=calculation.mass_amu)
        native = checked_native_values(
            calculator.evaluate(y[None, :], np.array([len(x)], dtype=np.int64)),
            (1, len(calculation.properties)), invalid="Invalid reference thermodynamics.")[0]
        individual = selected_thermodynamics(ids, features, result.selected_ids,
                                             calculation.properties, native)
        thermodynamics = (summarize_features(ids, features, result, calculation.properties, native)
                          if physical else None)
    return {"dataset_id": calculation.dataset_id, "temperature_k": calculation.temperature_k,
            "tara_version": policy["tara_version"], "spectra": spectra,
            "thermodynamics": thermodynamics, "selected_thermodynamics": individual}
