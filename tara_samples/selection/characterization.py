"""Compact report summaries of already selected spectra and native features.

This module does not select samples, alter spectra, or calculate candidate
thermodynamics. Only the independent reference receives a native calculation.
"""

import json
from tempfile import SpooledTemporaryFile, TemporaryFile

from .. import dataset as published
from .._shared.thermodynamics import checked_native_values
from .._shared.physical_units import (
    AREA_ATOL, SUPPORTED_TARA_VERSIONS, INDEPENDENT_PROPERTIES, DEPENDENT_PROPERTIES,
)

_PREVIEW_COUNT = 12
_MEMORY_BYTES = 32 * 1024 * 1024
_PERCENTILE_BYTES = 8 * 1024 * 1024
_HISTOGRAM_BINS = 24


def _arrays(spectrum):
    """Inspect the native physical support without modifying it."""
    import numpy as np

    x = np.asarray(spectrum.energy_grid, dtype=np.float64)
    y = np.asarray(spectrum.density_values, dtype=np.float64)
    if (x.ndim != 1 or x.size < 2 or y.shape != x.shape
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or x[0] < 0 or np.any(np.diff(x) <= 0) or np.any(y < 0)):
        raise ValueError("Invalid spectrum for report characterization.")
    return x, y


def summarize_spectra(reference, spectra, selected_ids):
    """Compute exact pointwise quantiles over all selected physical spectra.

    TARA preserves the base grid and can extend its high-energy side. Verify
    every shared prefix using TARA's reconstruction grid tolerances. Density
    outside each physical support is zero for this display statistic only.
    Individual curves retain their original physical lengths. Temporary matrix
    storage spills to disk above the fixed RAM budget; percentile work is tiled
    along the energy axis, never approximated or downsampled.
    """
    import numpy as np

    count = len(selected_ids)
    if not count or list(selected_ids) != sorted(set(selected_ids)) or selected_ids[0] <= 0:
        raise ValueError("Expected distinct ordered stochastic sample IDs.")
    xref, yref = _arrays(reference)
    grid = xref.copy()
    npreview = min(count, _PREVIEW_COUNT)
    preview_positions = {0} if npreview == 1 else {
        i * (count - 1) // (npreview - 1) for i in range(npreview)
    }
    previews, lengths = [], []
    with SpooledTemporaryFile(max_size=_MEMORY_BYTES) as rows:
        for index, (expected, (sample_id, spectrum)) in enumerate(zip(selected_ids, spectra, strict=True)):
            if sample_id != expected:
                raise ValueError("Reconstructed sample ID differs from report selection.")
            x, y = _arrays(spectrum)
            common = min(len(grid), len(x))
            if not np.allclose(grid[:common], x[:common], rtol=1e-10, atol=1e-12):
                raise ValueError("Selected spectra do not share the TARA reference grid.")
            if len(x) > len(grid):
                grid = np.concatenate((grid, x[common:]))
            lengths.append(len(y))
            rows.write(y.tobytes())
            if index in preview_positions:
                previews.append({"sample_id": int(sample_id), "export_index": index + 1,
                                 "density_per_ev": y.tolist()})
        rows.seek(0)
        shape = (count, len(grid))
        with TemporaryFile() as backing:
            if count * len(grid) * 8 <= _MEMORY_BYTES:
                matrix = np.zeros(shape, dtype=np.float64)
            else:
                matrix = np.memmap(backing, mode="w+", dtype=np.float64, shape=shape)
            try:
                for index, length in enumerate(lengths):
                    matrix[index, :length] = np.frombuffer(rows.read(length * 8), dtype=np.float64)
                    matrix[index, length:] = 0.0
                quantiles = np.empty((3, len(grid)), dtype=np.float64)
                tile = max(1, _PERCENTILE_BYTES // (count * 8))
                for start in range(0, len(grid), tile):
                    stop = min(start + tile, len(grid))
                    quantiles[:, start:stop] = np.percentile(
                        matrix[:, start:stop], (5, 50, 95), axis=0, method="linear")
            finally:
                del matrix
    return {"energy_ev": grid.tolist(), "reference_per_ev": yref.tolist(),
            "p5_per_ev": quantiles[0].tolist(), "median_per_ev": quantiles[1].tolist(),
            "p95_per_ev": quantiles[2].tolist(), "previews": previews, "selected_count": count}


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
        p5, p95 = np.percentile(chosen, (5, 95), method="linear")
        columns.append({"name": name, "unit": unit, "reference": reference,
                        "mean": float(chosen.mean()), "std": float(chosen.std(ddof=0)),
                        "p5": float(p5), "p95": float(p95), "edges": edges.tolist(),
                        "counts": populations})
    return {"properties": columns, "candidate_count": len(ids),
            "inlier_count": int(mask.sum()), "selected_count": len(positions)}


def physical_thermodynamics_supported(data, metadata, x, y, tara_version):
    """Use the same audited publication gate for report and portable values."""
    import numpy as np

    return (tara_version in SUPPORTED_TARA_VERSIONS
            and x[0] == 0.0 and metadata.get("auto_normalize_reference") is True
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
        # unnormalized or unreviewed inputs; the native selection remains valid.
        physical = physical_thermodynamics_supported(data, metadata, x, y, policy["tara_version"])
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
