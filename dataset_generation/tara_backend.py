"""Private nuclear data reconstruction and acceptance adapter for TARA.

The sampled full vibrational spectrum is supplied by the HDF5 dataset. This
module stores only material and format parameters, never the source file or
its path. Calculations are delegated to the installed TARA Processing APIs.
"""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import math
import re

import numpy as np

READY = True

_LEAPR_FIELDS = (
    "module_call_line", "file_units_line", "title", "run_control_params",
    "material_info", "principal_scatterer", "secondary_scatterer", "grid_params",
    "alpha_grid", "beta_grid", "stop_card_found",
)


def _json_values(value):
    """Convert TARA numerical containers to ordinary JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_values(item) for item in value]
    return value


def _extract_leapr(settings, path):
    """Extract LEAPR cards and the full-vibrational representation metadata.

    Parameters
    ----------
    settings : RunSettings
        Reference configuration and requested sampling temperature.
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
    from input_output.leapr.temperature import (
        resolve_leapr_temperature, select_leapr_temperature_block,
    )
    from input_output.leapr.vibrational import tabulate_vibrational_block

    template = LeaprFile.from_file(str(path))
    if template.module_call_line.strip().lower() != "leapr":
        raise ValueError("Expected a standalone LEAPR module.")
    if settings.material_state == "liquid":
        block, temperature = select_leapr_temperature_block(template, settings.temperature_k)
    else:
        # The existing solid reference reader uses the first positive VDOS.
        # When LEAPR is only the reconstruction source, retain the same policy.
        temperature = resolve_leapr_temperature(template, settings.temperature_k, warn_on_reuse=False)
        block, _ = select_leapr_temperature_block(template)
        if any(int(b.get("nd", 0)) > 0 for b in template.temp_blocks):
            selected, temperature = select_leapr_temperature_block(template, settings.temperature_k)
            if settings.reference_format == "leapr" and selected is not block:
                raise ValueError("Solid LEAPR reference and requested mode-bearing temperature block differ.")
            block = selected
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
    params["source_discrete_modes"] = {
        "nd": int(block.get("nd", 0)),
        "energies_ev": block.get("oscillator_energies", []),
        "weights": block.get("oscillator_weights", []),
        "continuous_weight": float(block["tbeta"]),
    }
    return _json_values(params)


def _target_dyninfo(records):
    """Keep the target species metadata, dropping its old VDOS arrays."""
    from input_output.ncrystal.parsers import expand_ncmat_array_values

    retained = []
    in_array = False
    for record in records:
        key = record[0].lower()
        if key in ("element", "fraction", "type", "temperature", "debye_temp"):
            retained.append(record)
            in_array = False
        elif key in ("vdos_egrid", "vdos_density", "vdos"):
            expand_ncmat_array_values(" ".join(record[1:]))
            in_array = True
        elif in_array:
            expand_ncmat_array_values(" ".join(record))
        else:
            raise ValueError(f"Unsupported target NCMAT DYNINFO field: {key!r}.")
    return retained


def _extract_ncmat(settings, path):
    """Extract NCMAT section parameters without the selected species' VDOS.

    Parameters
    ----------
    settings : RunSettings
        Material configuration identifying the sampled species.
    path : pathlib.Path
        Source NCMAT file.

    Returns
    -------
    dict
        Format version, section records, target species and material config.
        Unperturbed species and extension parameters are preserved as
        tokenized records, not as the original document or raw text blocks.
    """
    from input_output.ncrystal.core import NCrystalFile
    from input_output.ncrystal.parsers import chunk_blocks
    from input_output.ncrystal.liquids import parse_custom_liquids

    template = NCrystalFile.from_file(str(path))
    template.pdos_for_atom(settings.atom_label)
    text = path.read_text(encoding="utf-8")
    sections = []
    target_count = 0
    for tag, values in chunk_blocks(text.splitlines()).items():
        if tag in ("CUSTOM_VDOS", "CUSTOM_VDOSEBINS"):
            raise ValueError("Global custom VDOS cannot be mapped unambiguously to the sampled species.")
        blocks = [values] if not values or isinstance(values[0], str) else values
        for lines in blocks:
            records = [line.split() for line in lines if line.split()]
            is_target = tag == "DYNINFO" and any(
                row == ["element", settings.atom_label] for row in records
            )
            if is_target:
                if [row for row in records if row[0] == "type"] != [["type", "vdos"]]:
                    raise ValueError("Selected NCMAT species must have type vdos.")
                target_count += 1
                records = _target_dyninfo(records)
            sections.append({"tag": tag, "records": records, "sampled_vdos": is_target})
    if target_count != 1:
        raise ValueError(f"Expected exactly one NCMAT dynamics block for {settings.atom_label!r}.")
    state = template.state_of_substance.lower()
    if state and state != settings.material_state:
        raise ValueError(f"NCMAT state {state!r} differs from configured {settings.material_state!r}.")
    liquid = any(section["tag"] == "CUSTOM_LIQUIDS" for section in sections)
    if liquid != (settings.material_state == "liquid"):
        raise ValueError("Liquid NCMAT requires CUSTOM_LIQUIDS; solids must not contain it.")
    if liquid:
        entries = parse_custom_liquids(text)
        if sum(item.atom == settings.atom_label for item in entries) != 1:
            raise ValueError(f"Expected one liquid model for {settings.atom_label!r}.")
    # NCrystal's magic configuration comments can carry physical settings
    # (e.g. lcaxis). Retain the values, not the source comments/document.
    cfg = re.findall(r"NCRYSTALMATCFG\[([^\]\r\n]*)\]", text)
    fractions = {}
    for block in template.dyninfo:
        atom = block["element"]
        if atom in fractions:
            raise ValueError(f"Repeated NCMAT dynamics species: {atom!r}.")
        fractions[atom] = float(Fraction(block["fraction"]))
    if any(not math.isfinite(f) or f <= 0 for f in fractions.values()) or not math.isclose(sum(fractions.values()), 1, abs_tol=1e-6):
        raise ValueError("NCMAT species fractions must be positive and sum to unity.")
    return {
        "version": template.version, "atom_label": settings.atom_label,
        "sections": sections, "material_config": cfg, "fractions": fractions,
        "liquid": liquid,
    }


def _check_sources(settings, leapr, ncmat):
    """Reject incompatible declared principal/secondary composition.

    The comparison does not assert that the two scattering models or source
    spectra are physically equivalent. Engine-specific parameters are kept.
    """
    npr = int(leapr["principal_scatterer"]["npr"])
    secondary = leapr["secondary_scatterer"]
    mss = int(secondary["mss"]) if secondary["nss"] else 0
    if npr <= 0 or mss < 0:
        raise ValueError("Invalid LEAPR species multiplicities.")
    expected = npr / (npr + mss)
    actual = ncmat["fractions"][settings.atom_label]
    if not math.isclose(actual, expected, abs_tol=1e-6, rel_tol=0):
        raise ValueError("LEAPR and NCMAT principal species fractions differ.")
    if mss and settings.secondary_label not in (None, "secondary"):
        if settings.secondary_label not in ncmat["fractions"]:
            raise ValueError("Configured secondary species is absent from NCMAT.")


def extract_parameters(settings, sources):
    """Extract native reconstruction parameters for each available input.

    Parameters
    ----------
    settings : RunSettings
        Resolved material configuration.
    sources : dict of str to pathlib.Path
        Available inputs keyed by extension including the leading dot.

    Returns
    -------
    dict
        Engine-specific JSON-compatible parameter dictionaries. No missing
        engine's physical parameters are inferred from another format.
    """
    result = {}
    if ".leapr" in sources:
        result["njoy"] = _extract_leapr(settings, sources[".leapr"])
    if ".ncmat" in sources:
        result["ncrystal"] = _extract_ncmat(settings, sources[".ncmat"])
    if len(result) == 2:
        _check_sources(settings, result["njoy"], result["ncrystal"])
    return result


def check_replay_api():
    """Reject installations without the public compact-spectrum replay APIs."""
    try:
        from core.data.input_pdos import PhononSpectra
        from core.sampler.concrete_samplers import TaraSampler
    except ImportError as exc:
        raise RuntimeError(f"TARA reconstruction runtime is unavailable: {exc}") from exc
    if not (callable(getattr(PhononSpectra, "from_standardized", None))
            and callable(getattr(TaraSampler, "reconstruct_sample", None))
            and callable(getattr(TaraSampler, "reconstruct_batch", None))):
        raise RuntimeError(
            "Compact datasets require TARA's public reconstruction API (1.0.1 or compatible)."
        )


def check_environment(suffixes):
    """Check required TARA imports and executable availability before sampling.

    Parameters
    ----------
    suffixes : iterable of str
        Source suffixes for all materials selected in the compute job.

    Raises
    ------
    RuntimeError
        If a required scientific module or NJOY executable cannot be loaded.
        No ENDF generation is performed by this check.
    """
    check_replay_api()
    try:
        from processing.validators.endf_validator import EndfValidator
        if ".leapr" in suffixes:
            from processing.backends.njoy_processor import NjoyProcessor
            from processing.deck_builders.leapr_builder import build_leapr_deck_from_module
            from input_output.leapr.workflows import serialize_leapr_spectrum
            NjoyProcessor()  # Resolves and checks TARA_NJOY_EXEC / PATH only.
        if ".ncmat" in suffixes:
            from processing.backends.ncrystal_processor import prepare_ncrystal_vdos
            from processing.orchestrators.ncrystal_batch import NcrystalBatchOrchestrator
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"TARA acceptance runtime is unavailable: {exc}") from exc

def _spectrum(energy_ev, density_per_ev, original_starts_at_zero):
    """Rehydrate a stored physical TARA spectrum without changing its origin flag."""
    import pandas as pd
    from core.data.input_pdos import PhononSpectra

    # The stored density is already the sampler's output. Avoid silently
    # renormalizing it here; each output engine owns its representation.
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="PhononSpectra auto_normalize=False:.*")
        spectrum = PhononSpectra(pd.Series(density_per_ev, index=energy_ev), auto_normalize=False)
    spectrum.original_starts_at_zero = bool(original_starts_at_zero)
    return spectrum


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
    if not math.isclose(float(block["temp"]), temperature_k, abs_tol=1e-5, rel_tol=0):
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
        preserve_temperature_parameters=True, warn_on_temperature_reuse=False,
        export_full_spectra=True,
    )


def _ncmat_text(parameters, grid, density):
    """Render structured NCMAT records and insert the selected VDOS once."""
    lines = [f"NCMAT v{int(parameters['version'])}"]
    lines.extend(f"# NCRYSTALMATCFG[{cfg}]" for cfg in parameters["material_config"])
    inserted = 0
    for section in parameters["sections"]:
        lines.append("@" + section["tag"])
        lines.extend("  " + " ".join(record) for record in section["records"])
        if section["sampled_vdos"]:
            inserted += 1
            lines.append(f"  vdos_egrid {grid[0]:.15g} {grid[-1]:.15g}")
            for i in range(0, len(density), 6):
                prefix = "  vdos_density " if i == 0 else "    "
                lines.append(prefix + " ".join(f"{v:.12g}" for v in density[i:i+6]))
    if inserted != 1:
        raise ValueError("NCMAT must contain exactly one sampled VDOS block.")
    return "\n".join(lines) + "\n"


def generate_endf(*, engine, parameters, metadata, energy_ev, density_per_ev,
                  original_starts_at_zero, temperature_k, workdir):
    """Reconstruct one input and generate a temporary ENDF MF7 evaluation.

    Parameters
    ----------
    engine : str
        NJOY or NCrystal reconstruction engine.
    parameters, metadata : dict
        Information read exclusively from the staged HDF5 file.
    energy_ev, density_per_ev : numpy.ndarray
        Unpadded physical sample arrays.
    original_starts_at_zero : bool
        Stored origin flag.
    temperature_k : float
        Sampling temperature in kelvin.
    workdir : pathlib.Path
        Private acceptance workspace.

    Returns
    -------
    pathlib.Path
        A real, parser-validated ENDF file inside workdir.
    """
    from processing.validators.endf_validator import EndfValidator

    spectrum = _spectrum(energy_ev, density_per_ev, original_starts_at_zero)
    target = workdir / "sample.endf"
    if engine == "njoy":
        from processing.backends.njoy_processor import NjoyProcessor
        from processing.deck_builders.leapr_builder import build_leapr_deck_from_module

        module = _leapr_module(parameters, spectrum, temperature_k, workdir)
        deck = build_leapr_deck_from_module(leapr_module_text=module)
        (workdir / "sample.leapr").write_text(deck, encoding="utf-8")
        NjoyProcessor(temp_dir=str(workdir)).execute_leapr(deck, str(target))
    elif engine == "ncrystal":
        from processing.backends.ncrystal_processor import prepare_ncrystal_vdos
        from processing.orchestrators.ncrystal_batch import NcrystalBatchOrchestrator

        atom = metadata["atom_label"]
        if atom != parameters["atom_label"]:
            raise ValueError("NCMAT reconstruction species differs from dataset metadata.")
        grid, density = prepare_ncrystal_vdos(spectrum)
        source = workdir / "sample.ncmat"
        source.write_text(_ncmat_text(parameters, grid, density), encoding="utf-8")
        # Reuse TARA's own solid and liquid export dispatch; the reconstructed
        # file is sample-specific and no original source is accessible here.
        result = NcrystalBatchOrchestrator(n_jobs=1).generate_ensemble_sab_tapes(
            ensemble=[spectrum], output_dir=str(workdir), base_ncmat_file=str(source),
            temperature=temperature_k, atom_label=atom, include_reference=False,
        )
        target = Path(result["sample_001"])
    else:
        raise ValueError(f"Unsupported reconstruction engine: {engine!r}.")
    if not EndfValidator().validate_sab_tape(str(target)):
        raise ValueError(f"{engine} generated no readable MF7/MT4 ENDF evaluation.")
    return target
