"""Persist and validate compact ensemble cross-section coverage summaries."""
from __future__ import annotations

import json

import numpy as np

from tara_samples._shared.ensemble_cross_sections import (
    ARRAYS, CHANNELS, CONVENTIONS, STATISTICS, read_ensemble_xs,
    read_optional_ensemble_xs, validate_summary,
)


def write_ensemble_xs(dataset, summary, *, accepted_samples, metadata):
    """Write only validated XS summaries and verify the lossless round trip.

    The caller sets the root metadata flag only after successful completion.
    The temporary staging dataset is never a public material file.
    """
    validate_summary(summary, accepted_samples=accepted_samples, metadata=metadata)
    created = "ensemble" not in dataset.root._v_children
    parent = dataset.create_group("/", "ensemble") if created else dataset.root.ensemble
    root = dataset.create_group(parent, "cross_sections")
    try:
        root._v_attrs.accepted_samples = np.int64(accepted_samples)
        root._v_attrs.requested_samples = np.int64(summary["requested_samples"])
        root._v_attrs.source_dataset_id = dataset.root._v_attrs.dataset_id
        root._v_attrs.provenance_json = json.dumps(summary["provenance"], allow_nan=False, sort_keys=True)
        for name, value in CONVENTIONS.items():
            root._v_attrs[name] = value
        for name, unit in zip(ARRAYS, ("K", "eV", "1"), strict=True):
            dataset.create_array(root, name, summary[name])._v_attrs.unit = unit
        for channel in CHANNELS:
            group = dataset.create_group(root, channel)
            for name in STATISTICS:
                dataset.create_array(group, name, summary[channel][name])._v_attrs.unit = "barn"
        observed = read_ensemble_xs(dataset, accepted_samples=accepted_samples, metadata=metadata)
        if (any(observed[name].tobytes() != summary[name].tobytes() for name in ARRAYS)
                or any(observed[c][name].tobytes() != summary[c][name].tobytes()
                       for c in CHANNELS for name in STATISTICS)
                or observed["provenance"] != summary["provenance"]
                or observed["requested_samples"] != summary["requested_samples"]):
            raise ValueError("Ensemble XS storage round-trip failed.")
    except BaseException:
        dataset.remove_node(parent if created else root, recursive=True)
        raise


def validate_stored_xs(dataset, metadata, emit, *, accepted_samples, required=False):
    """Verify optional historical or mandatory current XS storage."""
    summary = read_optional_ensemble_xs(dataset, metadata, accepted_samples=accepted_samples,
                                        required=required)
    if summary is not None:
        emit("ENSEMBLE XS CHARACTERIZATION")
        emit(f"Selected stochastic samples per temperature: {summary['selected_sample_ids'].shape[1]}")
        emit(f"Backend: {summary['provenance'][0]['engine']}")
        emit("Ensemble XS acceptance: PASSED")
