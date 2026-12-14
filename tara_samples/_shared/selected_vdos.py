"""Selected-only portable VDOS moments. No TARA, generator or source-file access."""
from __future__ import annotations

import numpy as np
import tables

from .ensemble_vdos import CONVENTIONS, FIELDS, population_count, validate_arrays

PATH = "/vdos_statistics"
SELECTED_CONVENTIONS = dict(CONVENTIONS, population="selected_stochastic_samples",
                            density_representation="replayed_physical_vdos")


def write_selected_vdos(data, summary, *, source_ids, source_id, tara_version):
    """Store the report's selected-only moments, bound to the exact portable mapping."""
    count = population_count(len(source_ids) - 1)
    if (summary["source_sample_ids"] != source_ids[1:] or summary["selected_count"] != count
            or data.root.sample_mapping.source_sample_id[:].tolist() != source_ids):
        raise ValueError("Selected VDOS population differs from the accepted mapping.")
    reference = data.root.reference
    arrays = {key: np.asarray(summary[key], dtype=np.float64) for key in FIELDS}
    if not np.array_equal(np.asarray(summary["reference_per_ev"], dtype=np.float64),
                          reference.density_per_ev[:]):
        raise ValueError("Selected VDOS reference differs from the stored reference.")
    validate_arrays(arrays, reference.energy_ev[:], count)
    group = data.create_group("/", "vdos_statistics")
    try:
        group._v_attrs.selected_samples = np.int64(count)
        group._v_attrs.source_dataset_id = source_id
        group._v_attrs.selected_dataset_id = data.root._v_attrs.dataset_id
        group._v_attrs.tara_version = tara_version
        for key, value in SELECTED_CONVENTIONS.items():
            group._v_attrs[key] = value
        for key, values in arrays.items():
            node = data.create_array(group, key, values)
            node._v_attrs.unit = "eV" if key == "energy_ev" else "eV^-1"
        result = read_selected_vdos(data, {"has_selected_vdos": True},
                                    count=count, source_id=source_id, tara_version=tara_version)
        if any(result[key].tobytes() != arrays[key].tobytes() for key in FIELDS):
            raise ValueError("Selected VDOS round-trip failed.")
    except BaseException:
        data.remove_node(group, recursive=True)
        raise


def read_selected_vdos(data, metadata, *, count, source_id, tara_version):
    """Validate optional additive portable schema-1 storage; old files return None."""
    present = PATH in data
    flag = metadata.get("has_selected_vdos", False)
    if type(flag) is not bool or flag != present:
        raise ValueError("Inconsistent selected VDOS metadata flag or group.")
    if not present:
        return None
    try:
        group = data.get_node(PATH)
        attrs = group._v_attrs
        if (not isinstance(group, tables.Group) or set(group._v_children) != set(FIELDS)
                or population_count(attrs.selected_samples) != population_count(count)
                or attrs.source_dataset_id != source_id
                or attrs.selected_dataset_id != data.root._v_attrs.dataset_id
                or attrs.tara_version != tara_version
                or data.root.reference._v_attrs.sample_id != 0):
            raise ValueError("Invalid selected VDOS identity or population.")
        for key, value in SELECTED_CONVENTIONS.items():
            if attrs[key] != value:
                raise ValueError(f"Invalid selected VDOS convention: {key}.")
        arrays = {}
        for key in FIELDS:
            node = group._f_get_child(key)
            unit = "eV" if key == "energy_ev" else "eV^-1"
            if (not isinstance(node, tables.Array) or node.dtype != np.float64
                    or len(node.shape) != 1 or node._v_attrs.unit != unit):
                raise ValueError(f"Invalid selected VDOS array: {key}.")
            arrays[key] = node.read()
        validate_arrays(arrays, data.root.reference.energy_ev[:], count)
    except (tables.NoSuchNodeError, AttributeError, KeyError) as error:
        raise ValueError("Incomplete selected VDOS storage.") from error
    return {"selected_count": int(count), **arrays}
