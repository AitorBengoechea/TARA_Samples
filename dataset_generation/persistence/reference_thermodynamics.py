"""Selected-reference mass resolution and additive schema-6 thermodynamics storage."""
from __future__ import annotations

import math

import numpy as np

from dataset_generation.analysis.thermodynamic_definitions import (
    DEPENDENT_PROPERTIES, INDEPENDENT_PROPERTIES, TEMPERATURES_K,
)
from dataset_generation.analysis.physical_thermodynamics import characterize_reference


# Map native TARA names to the approved, portable HDF5 dataset names.
from dataset_generation.analysis.reference_calculation import _ncmat_mass, resolve_reference_mass, calculate_reference
from dataset_generation.persistence.property_names import STORED_PROPERTY_NAMES as _NAMES
_METADATA_FIELDS = (
    "sample_id", "atom_label", "mass_amu", "tara_version", "model", "vdos_basis",
    "molar_basis", "msd_convention", "debye_continuation_applied",
    "integration_area_before_normalization", "mass_source", "reference_format",
)
_SECTIONS = (("temperature_independent", INDEPENDENT_PROPERTIES),
             ("temperature_dependent", DEPENDENT_PROPERTIES))


def write_reference_thermodynamics(dataset, result):
    """Write physical values only below /reference/thermodynamics."""
    group = dataset.create_group(dataset.root.reference, "thermodynamics")
    for key in _METADATA_FIELDS:
        group._v_attrs[key] = result[key]
    temperatures = dataset.create_array(group, "temperatures_k",
                                        np.asarray(result["temperatures_k"], dtype=np.float64))
    temperatures._v_attrs.unit = "K"
    for name, definitions in _SECTIONS:
        section = result[name]
        if (section["properties"] != [item[0] for item in definitions]
                or section["units"] != [item[1] for item in definitions]):
            raise ValueError(f"Invalid reference thermodynamics definitions: {name}.")
        values = np.asarray(section["values"], dtype=np.float64)
        expected_shape = ((len(definitions),) if name == "temperature_independent"
                          else (len(TEMPERATURES_K), len(definitions)))
        if values.shape != expected_shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid reference thermodynamics values: {name}.")
        parent = dataset.create_group(group, name)
        for col, (native, unit, _) in enumerate(definitions):
            array = dataset.create_array(parent, _NAMES.get(native, native),
                                         np.asarray(values[..., col], dtype=np.float64))
            array._v_attrs.unit = unit
    # Read back from the staging file and compare the actual written values.
    stored = read_reference_thermodynamics(dataset)
    for name, _ in _SECTIONS:
        if not np.array_equal(stored[name]["values"], result[name]["values"]):
            raise ValueError(f"Reference thermodynamics round-trip failed: {name}.")


def read_reference_thermodynamics(dataset):
    """Validate the persisted layout and return the P16.3 result representation."""
    group = dataset.root.reference.thermodynamics
    attrs = group._v_attrs
    result = {key: attrs[key] for key in _METADATA_FIELDS}
    if (result["sample_id"] != 0 or result["model"] != "harmonic_fixed_vdos"
            or result["msd_convention"] != "one_dimensional"
            or result["molar_basis"] != "mole_of_sampled_atoms"
            or result["vdos_basis"] != "unit_normalized_direction_averaged_sampled_atomic_species"
            or not str(result["atom_label"]).strip() or not str(result["tara_version"]).strip()
            or not math.isfinite(result["mass_amu"]) or result["mass_amu"] <= 0
            or not math.isfinite(result["integration_area_before_normalization"])
            or result["integration_area_before_normalization"] <= 0
            or result["mass_source"] != {"leapr": "leapr_principal_scatterer_awr",
                                         "ncmat": "ncmat_resolved_atomdata"}.get(result["reference_format"])):
        raise ValueError("Invalid reference thermodynamics provenance.")
    t = group.temperatures_k
    if (t.dtype != np.dtype("float64") or t.shape != (len(TEMPERATURES_K),)
            or t._v_attrs.unit != "K" or not np.array_equal(t[:], TEMPERATURES_K)):
        raise ValueError("Invalid reference thermodynamics temperature grid.")
    result["temperatures_k"] = t[:].tolist()
    for name, definitions in _SECTIONS:
        parent = group._f_get_child(name)
        columns = []
        for native, unit, _ in definitions:
            array = parent._f_get_child(_NAMES.get(native, native))
            shape = () if name == "temperature_independent" else (len(TEMPERATURES_K),)
            if (array.dtype != np.dtype("float64") or array.shape != shape
                    or array._v_attrs.unit != unit or not np.isfinite(array.read()).all()):
                raise ValueError(f"Invalid reference thermodynamics dataset: {array._v_pathname}.")
            columns.append(array.read())
        result[name] = {"properties": [item[0] for item in definitions],
                        "units": [item[1] for item in definitions],
                        "values": np.stack(columns, axis=-1).tolist()}
    return result


def validate_stored_reference(dataset, metadata, emit, *, required=False):
    """Validate persisted reference characterization.

    Parameters
    ----------
    dataset : tables.File
        Open schema-6 dataset with its reference group.
    metadata : dict
        Stored material metadata.
    emit : callable
        Receives acceptance diagnostics.
    required : bool, optional
        Require both the flag and group for new solid production.

    Raises
    ------
    ValueError
        If required characterization is absent or stored values are invalid.
    """
    flagged = metadata.get("has_reference_thermodynamics", False)
    if required and metadata.get("state") == "solid" and flagged is not True:
        raise ValueError("Missing required reference thermodynamics metadata flag.")
    present = "thermodynamics" in dataset.root.reference._v_children
    if not present:
        if flagged:
            raise ValueError("Missing required reference thermodynamics group.")
        return
    result = read_reference_thermodynamics(dataset)
    if (result["atom_label"] != metadata["atom_label"]
            or result["reference_format"] != metadata["reference_format"]
            or metadata["state"] != "solid"):
        raise ValueError("Reference thermodynamics does not match the selected reference.")
    emit(f"Reference thermodynamics PASSED | sample_id=0 | atom={result['atom_label']} | "
         f"mass={result['mass_amu']:.12g} amu | source={result['mass_source']} | "
         f"TARA={result['tara_version']}")
    for name, _ in _SECTIONS:
        section = result[name]
        for col, (prop, unit) in enumerate(zip(section["properties"], section["units"])):
            values = np.asarray(section["values"])[..., col]
            if name == "temperature_independent":
                emit(f"  {prop} = {float(values):.12g} {unit}")
            else:
                for temperature, value in zip(result["temperatures_k"], values):
                    emit(f"  {prop} @ {temperature:g} K = {value:.12g} {unit}")
