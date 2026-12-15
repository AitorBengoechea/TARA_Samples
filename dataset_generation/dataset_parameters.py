"""User-editable material selection and reference-spectrum settings."""

import math
from copy import deepcopy
from pathlib import Path


# Project directories.
DATASET_ROOT = Path(__file__).resolve().parents[1]
SOURCE_MATERIALS_ROOT = DATASET_ROOT / "source_materials"
PUBLIC_MATERIALS_ROOT = DATASET_ROOT / "materials"
MATERIALS_ROOT = DATASET_ROOT / "generated_materials"

# None = all material folders; use a material name or a list/tuple of names.
# All selected materials must use the same reference library (set in <material_id>.toml).
SELECTED_MATERIALS = None

# Approximate thermal-scattering XS coverage per characterization temperature.
XS_CHARACTERIZATION_SAMPLES = 1000


def is_positive_temperature(value) -> bool:
    """Check a finite positive real-valued temperature (excluding booleans)."""
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value > 0)


def _validation_material_parameters(
    *,
    material_state: str,
    atom_label: str,
    nuclear_data_library: str | None,
    reference_format: str | None,
    temperature_k: float | None,
    reference_temperature_k: float | None,
    secondary_label: str | None,
    source_libraries: dict[str, str] | None,
) -> None:
    """Validate the material-specific reference parameters.

    Parameters
    ----------
    material_state : str
        Physical state: solid or liquid.
    atom_label : str
        Atomic species associated with the vibrational spectrum.
    nuclear_data_library : str or None
        Nuclear data library and release of the source evaluation.
    reference_format : str or None
        Source format: leapr, ncmat or automatic selection.
    temperature_k : float or None
        Sampling temperature, required only for liquids.
    reference_temperature_k : float or None
        Optional solid LEAPR source-card selector, not a sampling temperature.
    secondary_label : str or None
        Secondary species label for LEAPR liquids.
    source_libraries : dict or None
        Optional per-format library overrides (leapr or ncmat).
        Unspecified formats use nuclear_data_library.

    Raises
    ------
    ValueError
        If any supplied parameter is invalid.
    """
    if material_state not in ("solid", "liquid"):
        raise ValueError("material_state must be solid or liquid.")

    if not isinstance(atom_label, str) or not atom_label.strip():
        raise ValueError("atom_label must be a nonempty string.")

    if nuclear_data_library is not None and (
        not isinstance(nuclear_data_library, str)
        or not nuclear_data_library.strip()
    ):
        raise ValueError(
            "nuclear_data_library must be a nonempty library "
            "and release identifier."
        )

    if reference_format not in (None, "leapr", "ncmat"):
        raise ValueError("reference_format must be None, leapr or ncmat.")

    if material_state == "solid" and temperature_k is not None:
        raise ValueError("Solid sampling is temperature-independent; omit temperature_k.")
    if material_state == "liquid" and not is_positive_temperature(temperature_k):
        raise ValueError("Liquid sampling requires a finite positive temperature_k.")
    if reference_temperature_k is not None:
        if material_state != "solid" or not is_positive_temperature(reference_temperature_k):
            raise ValueError("reference_temperature_k must be a finite positive solid LEAPR source label.")

    if secondary_label is not None and (
        not isinstance(secondary_label, str)
        or not secondary_label.strip()
    ):
        raise ValueError(
            "secondary_label must be None or a nonempty string."
        )

    if source_libraries is not None and (
        not isinstance(source_libraries, dict)
        or any(key not in ("leapr", "ncmat") or not isinstance(value, str)
               or not value.strip() for key, value in source_libraries.items())
    ):
        raise ValueError("source_libraries must map leapr/ncmat to nonempty library identifiers.")


# Material-dependent scientific settings and candidate counts can be overridden.
# Random seed, numerical operators and HPC options remain global.
SAMPLING_OVERRIDE_KEYS = frozenset({
    "max_energy_shift_mev", "max_amplitude_shift_pct", "grid_partition_method",
    "manual_energy_ranges", "automatic_partition_prominence_pct",
    "domain_splitting_strategy", "n_samples", "freeze_origin",
})


def _sampling_overrides(overrides):
    """Validate and snapshot optional material-specific sampling settings."""
    if overrides is None:
        return {}
    if not isinstance(overrides, dict) or set(overrides) - SAMPLING_OVERRIDE_KEYS:
        raise ValueError("sampling_overrides must contain only supported material sampling keys.")
    result = deepcopy(overrides)
    if "n_samples" in result and (type(result["n_samples"]) is not int or result["n_samples"] < 1):
        raise ValueError("n_samples override must be a positive integer.")
    if "freeze_origin" in result:
        value = result["freeze_origin"]
        if type(value) is not bool:
            if (not isinstance(value, (list, tuple)) or not value
                    or any(type(v) is not bool for v in value) or len(set(value)) != len(value)):
                raise ValueError("freeze_origin must be a boolean or distinct booleans.")
            result["freeze_origin"] = list(value)
    for key in ("max_energy_shift_mev", "max_amplitude_shift_pct",
                "automatic_partition_prominence_pct"):
        if key in result:
            value = result[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0
                    or (key == "automatic_partition_prominence_pct" and not 0 < value <= 100)):
                raise ValueError(f"Invalid sampling override: {key}.")
    for key, allowed in (("grid_partition_method", ("automatic", "manual")),
                         ("domain_splitting_strategy", ("systematic", "fixed", "deterministic", "random"))):
        if key in result and result[key] not in allowed:
            raise ValueError(f"Invalid sampling override: {key}.")
    if "manual_energy_ranges" in result and result["manual_energy_ranges"] is not None:
        ranges = result["manual_energy_ranges"]
        if not isinstance(ranges, (list, tuple)) or not ranges:
            raise ValueError("manual_energy_ranges must contain ordered energy intervals in eV.")
        previous = 0.0
        for interval in ranges:
            if (not isinstance(interval, (list, tuple)) or len(interval) != 2
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) for v in interval)
                    or not previous <= interval[0] < interval[1]):
                raise ValueError("manual_energy_ranges must contain ordered non-overlapping intervals in eV.")
            previous = interval[1]
        result["manual_energy_ranges"] = [list(interval) for interval in ranges]
    return result


def material_parameters(
    *,
    material_state: str,
    atom_label: str,
    nuclear_data_library: str | None,
    reference_format: str | None = None,
    temperature_k: float | None = None,
    reference_temperature_k: float | None = None,
    secondary_label: str | None = None,
    source_libraries: dict[str, str] | None = None,
    sampling_overrides: dict | None = None,
    sampling_basis: str | None = None,
    scientific_justification: str | None = None,
) -> dict:
    """Construct a validated material-specific reference configuration.

    Parameters
    ----------
    material_state : str
        Physical state: solid or liquid.
    atom_label : str
        Atomic species associated with the vibrational spectrum.
    nuclear_data_library : str or None
        Nuclear data library and release of the source evaluation.
        None is an unconfigured placeholder, rejected before sampling.
    reference_format : str or None, optional
        Select leapr or ncmat explicitly when both sources exist.
    temperature_k : float or None, optional
        Required for liquids; must be omitted for solids.
    reference_temperature_k : float or None, optional
        Solid LEAPR source-card selector when distinct blocks exist.
    secondary_label : str or None, optional
        Secondary species label for LEAPR liquids.
    source_libraries : dict or None
        Optional per-format library overrides (leapr or ncmat).
        Unspecified formats use nuclear_data_library.

    sampling_overrides : dict or None, optional
        Material-specific overrides of general exploration bounds and domains.
    sampling_basis : str or None, optional
        Free-text origin of the material-specific knowledge, when available.
    scientific_justification : str or None, optional
        Free-text rationale or reference to scientific evidence.

    Returns
    -------
    dict
        Validated material-specific reference and sampling configuration.
    """
    _validation_material_parameters(
        material_state=material_state,
        atom_label=atom_label,
        nuclear_data_library=nuclear_data_library,
        reference_format=reference_format,
        temperature_k=temperature_k,
        reference_temperature_k=reference_temperature_k,
        secondary_label=secondary_label,
        source_libraries=source_libraries,
    )

    overrides = _sampling_overrides(sampling_overrides)
    for name, value in (("sampling_basis", sampling_basis),
                        ("scientific_justification", scientific_justification)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} must be None or a nonempty string.")
    if not overrides and (sampling_basis is not None or scientific_justification is not None):
        raise ValueError("Material-specific sampling rationale requires sampling_overrides.")

    return {
        "sampling_overrides": overrides,
        "sampling_basis": sampling_basis,
        "scientific_justification": scientific_justification,
        "material_state": material_state,
        "atom_label": atom_label,
        "nuclear_data_library": nuclear_data_library,
        "reference_format": reference_format,
        "temperature_k": None if temperature_k is None else float(temperature_k),
        "reference_temperature_k": None if reference_temperature_k is None else float(reference_temperature_k),
        "secondary_label": secondary_label,
        "source_libraries": dict(source_libraries or {}),
    }
