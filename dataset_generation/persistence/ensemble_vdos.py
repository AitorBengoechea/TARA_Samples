"""Write and accept additive schema-6 population VDOS summaries."""
from __future__ import annotations

import numpy as np

from tara_samples._shared.ensemble_vdos import (
    CONVENTIONS, FIELDS, population_count, read_ensemble_vdos,
    read_optional_ensemble_vdos, validate_arrays,
)


def write_ensemble_vdos(dataset, arrays, *, accepted_samples):
    """Persist only compact summaries; verify round-trip without modifying other groups."""
    count = population_count(accepted_samples)
    validate_arrays(arrays, dataset.root.reference.energy_ev[:], count)
    created = "ensemble" not in dataset.root._v_children
    parent = dataset.create_group("/", "ensemble") if created else dataset.root.ensemble
    root = dataset.create_group(parent, "vdos")
    try:
        root._v_attrs.accepted_samples = np.int64(count)
        root._v_attrs.source_dataset_id = dataset.root._v_attrs.dataset_id
        for key, value in CONVENTIONS.items():
            root._v_attrs[key] = value
        for key in FIELDS:
            node = dataset.create_array(root, key, arrays[key])
            node._v_attrs.unit = "eV" if key == "energy_ev" else "eV^-1"
        stored = read_ensemble_vdos(dataset, accepted_samples=count)
        if any(stored[key].tobytes() != arrays[key].tobytes() for key in FIELDS):
            raise ValueError("Ensemble VDOS round-trip failed.")
    except BaseException:
        dataset.remove_node(parent if created else root, recursive=True)
        raise


def validate_stored_vdos(dataset, metadata, emit, *, accepted_samples, required=False):
    """Verify optional historical or required new-production characterization."""
    try:
        result = read_optional_ensemble_vdos(dataset, metadata,
                                            accepted_samples=accepted_samples, required=required)
    except Exception as error:
        emit(f"Ensemble VDOS acceptance: FAILED — {error}")
        raise
    if result is not None:
        emit("ENSEMBLE VDOS CHARACTERIZATION")
        emit(f"Accepted stochastic samples: {result['accepted_samples']}")
        emit(f"Energy points: {len(result['energy_ev'])}")
        emit("Ensemble VDOS acceptance: PASSED")
