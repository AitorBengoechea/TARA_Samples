"""LEAPR-specific reference selection and reconstruction adapter."""
from __future__ import annotations

from copy import deepcopy
import math
import numpy as np
from dataset_generation.backends.containers import _json_values

_LEAPR_FIELDS = (
    "module_call_line", "file_units_line", "title", "run_control_params",
    "material_info", "principal_scatterer", "secondary_scatterer", "grid_params",
    "alpha_grid", "beta_grid", "stop_card_found",
)


def _select_solid_reference(template, reference_temperature_k):
    """Use TARA's fixed-reference policy; do not reproduce its temperature logic."""
    try:
        from input_output.leapr.temperature import select_solid_leapr_reference
    except ImportError as exc:
        raise RuntimeError("Updated TARA solid reference-selection API is required.") from exc
    return select_solid_leapr_reference(template, reference_temperature_k=reference_temperature_k)


def check_solid_temperature_api():
    """Reject an older LEAPR API before sampling a fixed solid reference."""
    import inspect
    try:
        from input_output.leapr.temperature import select_solid_leapr_reference
        from input_output.leapr.workflows import serialize_leapr_spectrum
    except ImportError as exc:
        raise RuntimeError("Updated TARA solid temperature API is required.") from exc
    if (not callable(select_solid_leapr_reference)
            or "reference_temperature_k" not in inspect.signature(select_solid_leapr_reference).parameters
            or "material_state" not in inspect.signature(serialize_leapr_spectrum).parameters):
        raise RuntimeError("Incompatible TARA solid temperature API.")


def _extract_leapr(settings, path):
    """Extract LEAPR cards and the full-vibrational representation metadata.

    Parameters
    ----------
    settings : RunSettings
        Reference configuration; sampling temperature only for liquids.
    path : pathlib.Path
        Source LEAPR file.

    Returns
    -------
    dict
        Structured run, scattering, grid and temperature-block parameters.
        The source density is omitted; original oscillator metadata is
        retained separately, since the samples already include those modes.
    """
    from input_output.leapr.core import LeaprFile
    from input_output.leapr.temperature import select_leapr_temperature_block
    from input_output.leapr.vibrational import tabulate_vibrational_block

    template = LeaprFile.from_file(str(path))
    if template.module_call_line.strip().lower() != "leapr":
        raise ValueError("Expected a standalone LEAPR module.")
    if settings.material_state == "liquid":
        block, temperature = select_leapr_temperature_block(template, settings.temperature_k)
    else:
        block, temperature = _select_solid_reference(template, settings.reference_temperature_k)
    secondary = template.secondary_scatterer
    if int(secondary.get("nss", 0)) > 0 and int(secondary["b7"]) != 1:
        raise ValueError("Secondary LEAPR temperature loops (b7=0) are not supported by TARA.")
    prepared = tabulate_vibrational_block(block)
    weight = float(prepared["tbeta"])
    translation = float(prepared["twt"])
    c = float(prepared["c"])
    if (not all(math.isfinite(x) for x in (weight, translation, c))
            or weight <= 0 or translation < 0 or c < 0
            or not math.isclose(weight + translation, 1.0, abs_tol=1e-5, rel_tol=0)
            or (translation == 0 and c != 0)):
        raise ValueError("Invalid LEAPR vibrational or translational parameters.")
    params = {name: getattr(template, name) for name in _LEAPR_FIELDS}
    params["run_control_params"] = {**template.run_control_params, "ntempr": 1}
    params["temperature_block"] = {
        key: value for key, value in prepared.items()
        if key not in ("phonon_spectrum", "vibrational_source", "oscillator_energies", "oscillator_weights")
    }
    params["temperature_block"].update(temp=float(temperature), nd=0)
    params["source_temperature_k"] = float(block["temp"])
    if settings.material_state == "solid":
        params["temperature_model"] = "fixed_vdos"
    params["source_discrete_modes"] = {
        "nd": int(block.get("nd", 0)),
        "energies_ev": block.get("oscillator_energies", []),
        "weights": block.get("oscillator_weights", []),
        "continuous_weight": float(block["tbeta"]),
    }
    return _json_values(params)


def _leapr_module(parameters, spectrum, temperature_k, workdir):
    """Rebuild a complete single-temperature LEAPR module from stored cards."""
    from input_output.leapr.core import LeaprFile
    from input_output.leapr.workflows import serialize_leapr_spectrum

    template = LeaprFile(str(workdir / "sample.leapr"))
    for key in _LEAPR_FIELDS:
        setattr(template, key, deepcopy(parameters[key]))
    # TARA's execute_leapr contract retrieves tape24, independent of the
    # output unit used by the source evaluation. Do not copy the original
    # ENDF description, which may claim a different spectrum or temperature.
    template.module_call_line = "leapr\n"
    template.file_units_line = "24\n"
    mat = int(template.material_info["mat"])

    description = [
        f"{'TSL':11s}{'TARA':11s}{'':10s} {'TARA':33s}",
        f" {'TARA generated':21s}{'':44s}",
        f"{'----TARA':22s}MATERIAL {mat}",
        "-----THERMAL NEUTRON SCATTERING DATA",
        "------ENDF-6 FORMAT",
        "TARA sampled full vibrational spectrum",
        f"Temperature: {temperature_k:.6f} K",
    ]

    template.footer_comments = [
        f"'{line.ljust(66)}'/\n"
        for line in description
    ]
    template.stop_card_found = True
    for key in ("alpha_grid", "beta_grid"):
        setattr(template, key, np.asarray(getattr(template, key), dtype=float))
    block = deepcopy(parameters["temperature_block"])
    fixed = parameters.get("temperature_model") == "fixed_vdos"
    if not fixed and not math.isclose(float(block["temp"]), temperature_k, abs_tol=1e-5, rel_tol=0):
        raise ValueError("LEAPR reconstruction is defined at the sampling temperature only.")
    if int(block["nd"]) != 0:
        raise ValueError("Expected full-vibrational ND=0 reconstruction parameters.")
    grid = np.arange(int(block["ni"]), dtype=float) * float(block["delta"])
    # The serializer needs a grid, not the original density. Initialize
    # its transient container with the sampled spectrum on that grid;
    # TARA extends the upper support and normalizes the final output.
    block["phonon_spectrum"] = np.interp(grid, spectrum.energy_grid, spectrum.density_values, left=0, right=0)
    if "static_structure_factor" in block:
        block["static_structure_factor"] = np.asarray(block["static_structure_factor"], dtype=float)
    template.temp_blocks = [block]
    template.first_positive_energy_grid = grid
    template.first_positive_spectrum = block["phonon_spectrum"]
    return serialize_leapr_spectrum(
        template, spectrum, temperature=temperature_k,
        **({"material_state": "solid"} if fixed else {"preserve_temperature_parameters": True}),
        warn_on_temperature_reuse=False,
        export_full_spectra=True,
    )
