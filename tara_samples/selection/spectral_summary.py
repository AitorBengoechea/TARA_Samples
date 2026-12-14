"""Bounded-memory characterization of selected physical spectra; no selection or replay."""

_PREVIEW_COUNT = 12
_BATCH_SIZE = 256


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
    """Reuse producer moment definitions for every selected spectrum, excluding ID 0.

    Physical prefixes and previews retain their lengths. Only the statistic
    treats density beyond a sample's support as zero. Never reconstruct here,
    spill a population matrix, interpolate, or renormalize individual spectra.
    """
    from .._shared.vdos_moments import EnsembleVDOSAccumulator

    ids = list(selected_ids)
    count = len(ids)
    if not count or ids != sorted(set(ids)) or ids[0] <= 0:
        raise ValueError("Expected distinct ordered stochastic sample IDs.")
    xref, yref = _arrays(reference)
    accumulator = EnsembleVDOSAccumulator(count, xref)
    npreview = min(count, _PREVIEW_COUNT)
    positions = {0} if npreview == 1 else {
        i * (count - 1) // (npreview - 1) for i in range(npreview)
    }
    previews, rows = [], []
    for index, (expected, (sample_id, spectrum)) in enumerate(zip(ids, spectra, strict=True)):
        if sample_id != expected:
            raise ValueError("Reconstructed sample ID differs from report selection.")
        x, y = _arrays(spectrum)
        # Own buffered values even when a caller recycles its batch arrays.
        rows.append((x.copy(), y.copy()))
        if index in positions:
            previews.append({"sample_id": int(sample_id), "export_index": index + 1,
                             "density_per_ev": y.tolist()})
        if len(rows) == _BATCH_SIZE:
            accumulator.append(rows)
            rows.clear()
    accumulator.append(rows)
    return {"source_sample_ids": [int(i) for i in ids], "selected_count": count,
            "reference_per_ev": yref.tolist(), "previews": previews,
            **{key: values.tolist() for key, values in accumulator.summarize().items()}}
