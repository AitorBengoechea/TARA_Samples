"""User-editable material selection and reference-spectrum settings."""

import math
from pathlib import Path


# Project directories.
DATASET_ROOT = Path(__file__).resolve().parent
SOURCE_MATERIALS_ROOT = DATASET_ROOT / "source_materials"
MATERIALS_ROOT = DATASET_ROOT / "materials"

# None = all source material directories; a name or list/tuple selects a subset.
SELECTED_MATERIALS = None


def _validation_material_parameters(
    *,
    material_state: str,
    atom_label: str,
    nuclear_data_library: str | None,
    reference_format: str | None,
    temperature_k: float,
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
    temperature_k : float
        Sampling temperature in kelvin.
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

    if (
        isinstance(temperature_k, bool)
        or not isinstance(temperature_k, (int, float))
        or not math.isfinite(temperature_k)
        or temperature_k <= 0
    ):
        raise ValueError("temperature_k must be finite and positive.")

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


def material_parameters(
    *,
    material_state: str,
    atom_label: str,
    nuclear_data_library: str | None,
    reference_format: str | None = None,
    temperature_k: float = 293.6,
    secondary_label: str | None = None,
    source_libraries: dict[str, str] | None = None,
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
    temperature_k : float, optional
        Sampling temperature in kelvin.
    secondary_label : str or None, optional
        Secondary species label for LEAPR liquids.
    source_libraries : dict or None
        Optional per-format library overrides (leapr or ncmat).
        Unspecified formats use nuclear_data_library.

    Returns
    -------
    dict
        Validated material-specific reference configuration.
    """
    _validation_material_parameters(
        material_state=material_state,
        atom_label=atom_label,
        nuclear_data_library=nuclear_data_library,
        reference_format=reference_format,
        temperature_k=temperature_k,
        secondary_label=secondary_label,
        source_libraries=source_libraries,
    )

    return {
        "material_state": material_state,
        "atom_label": atom_label,
        "nuclear_data_library": nuclear_data_library,
        "reference_format": reference_format,
        "temperature_k": float(temperature_k),
        "secondary_label": secondary_label,
        "source_libraries": dict(source_libraries or {}),
    }


# Define the actual physical properties and evaluation source of each material.
MATERIAL_PARAMETERS = {
    "graphite": material_parameters(
        material_state="solid",
        atom_label="C",
        nuclear_data_library='JEFF-4.0',  # Set the actual library and release before sampling.
        reference_format='ncmat'
    ),
}
