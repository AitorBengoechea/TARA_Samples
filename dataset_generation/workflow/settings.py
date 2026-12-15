"""Assemble and validate the run settings from user-editable configuration."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import secrets

from dataset_generation import dataset_parameters as dataset
from dataset_generation import sampling_parameters as sampling
from dataset_generation import RunSettings
from dataset_generation.sampling_engine import validate_sampling_operations
from dataset_generation.workflow import material_catalog


def _resolve_random_seed(configured_seed: int | None) -> int:
    """Resolve one material's effective uint32 seed, using OS entropy by default."""
    if configured_seed is None:
        return secrets.randbits(32)
    if type(configured_seed) is not int or not 0 <= configured_seed < 2**32:
        raise ValueError("RANDOM_SEED must be None or an integer from 0 to 2**32-1.")
    return configured_seed


def _settings(material: str, templates: dict[str, Path], *, definition=None) -> RunSettings:
    """Combine a selected material's reference and shared sampling parameters.

    Parameters
    ----------
    material : str
        Selected material directory name.
    templates : dict
        Available validated input paths, keyed by extension.

    Returns
    -------
    RunSettings
        Validated settings for this material only.

    Raises
    ------
    ValueError
        If the material configuration is missing or incomplete.
    """
    # Explicit older external Python configurations remain supported. The shipped
    # project uses only decentralized TOML configurations.
    parameters = getattr(dataset, "MATERIAL_PARAMETERS", {})
    if not isinstance(parameters, dict):
        raise ValueError("MATERIAL_PARAMETERS must be a dictionary.")
    legacy = material in parameters
    if definition is not None:
        if legacy or definition.material_id != material:
            raise ValueError(f"Ambiguous or inconsistent material definition for {material!r}.")
        reference = deepcopy(definition.parameters)
    elif legacy:
        try:
            reference = dataset.material_parameters(**parameters[material])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid MATERIAL_PARAMETERS entry for {material!r}: {error}") from error
    else:
        reference = material_catalog.load_configuration(
            dataset.SOURCE_MATERIALS_ROOT, material, dataset.material_parameters)
    if reference["nuclear_data_library"] is None:
        raise ValueError(f"Specify nuclear_data_library for {material!r} in its material configuration.")
    formats = {suffix[1:] for suffix in templates}
    chosen = reference["reference_format"]
    if chosen is None:
        if formats == {"leapr", "ncmat"}:
            raise ValueError(
                f"Both LEAPR and NCMAT inputs exist for {material!r}. "
                f"Set reference_format='leapr' or reference_format='ncmat' "
                f"in the material configuration for {material!r}."
            )
        if len(formats) != 1:
            raise ValueError(f"No usable reference input for {material!r}.")
        chosen = next(iter(formats))
    if chosen not in formats:
        raise ValueError(f"Reference format {chosen!r} is not available for {material!r}.")
    reference["reference_format"] = chosen
    if reference["reference_temperature_k"] is not None and "leapr" not in formats:
        raise ValueError(f"reference_temperature_k requires a LEAPR source for {material!r}.")
    libraries = reference["source_libraries"]
    if set(libraries) - formats:
        raise ValueError(f"source_libraries names an unavailable format for {material!r}.")
    if libraries.get(chosen, reference["nuclear_data_library"]) != reference["nuclear_data_library"]:
        raise ValueError(f"Reference library must match nuclear_data_library for {material!r}.")
    if not legacy and (formats - {chosen}) - set(libraries):
        raise ValueError(f"Declare each non-reference source library in [material.source_libraries] for {material!r}.")
    reference["source_libraries"] = {
        fmt: libraries.get(fmt, reference["nuclear_data_library"]) for fmt in sorted(formats)
    }
    # Preserve the existing standalone LEAPR liquid label, including when LEAPR
    # provides reconstruction parameters but is not the selected reference.
    if "leapr" in formats and reference["material_state"] == "liquid":
        if reference["secondary_label"] is None:
            reference["secondary_label"] = "secondary"
    overrides = reference.pop("sampling_overrides")
    basis = reference.pop("sampling_basis")
    justification = reference.pop("scientific_justification")
    effective = {
        "n_samples": sampling.N_SAMPLES,
        "freeze_origin": sampling.FREEZE_ORIGIN,
        "max_energy_shift_mev": sampling.MAX_ENERGY_SHIFT_MEV,
        "max_amplitude_shift_pct": sampling.MAX_AMPLITUDE_SHIFT_PCT,
        "grid_partition_method": sampling.GRID_PARTITION_METHOD,
        "manual_energy_ranges": sampling.MANUAL_ENERGY_RANGES,
        "domain_splitting_strategy": sampling.DOMAIN_SPLITTING_STRATEGY,
        "automatic_partition_prominence_pct": sampling.AUTOMATIC_PARTITION_PROMINENCE_PCT,
    }
    effective.update(overrides)
    # Separate provenance from mutable configuration and preserve the declared
    # overrides even when their values happen to equal the general defaults.
    ranges = effective["manual_energy_ranges"]
    if isinstance(ranges, (list, tuple)):
        effective["manual_energy_ranges"] = [
            tuple(interval) if isinstance(interval, (list, tuple)) else interval for interval in ranges
        ]
    if isinstance(effective["freeze_origin"], list):
        effective["freeze_origin"] = tuple(effective["freeze_origin"])
    xs_count = dataset.XS_CHARACTERIZATION_SAMPLES if definition is not None else None
    if definition is not None and (type(xs_count) is not int or not 1 <= xs_count <= 1000):
        raise ValueError("XS_CHARACTERIZATION_SAMPLES must be an integer from 1 to 1000.")
    return RunSettings(
        xs_sample_count=xs_count,
        **reference,
        **deepcopy(effective),
        sampling_configuration={
            "type": "material_specific" if overrides else "default",
            "basis": basis if overrides else "graphite",
            "scientific_justification": justification,
            "overrides": deepcopy(overrides),
        },
        random_seed=_resolve_random_seed(sampling.RANDOM_SEED),
        sampling_method=sampling.SAMPLING_METHOD,
        correlation_strategy=sampling.CORRELATION_STRATEGY,
        variable_coupling=sampling.VARIABLE_COUPLING,
        shared_grid_structure=sampling.SHARED_GRID_STRUCTURE,
        fast_amplitude_config=sampling.FAST_AMPLITUDE_CONFIG,
        amplitude_method=sampling.AMPLITUDE_METHOD,
        spatial_method=sampling.SPATIAL_METHOD,
        auto_normalize=sampling.AUTO_NORMALIZE,
        batch_size=sampling.BATCH_SIZE,
        hdf5_chunk_rows=sampling.HDF5_CHUNK_ROWS,
        max_batch_matrix_mib=sampling.MAX_BATCH_MATRIX_MIB,
    )


def _validate_run_options(settings: RunSettings) -> None:
    """Check the user settings for a production-format dataset.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.

    Raises
    ------
    ValueError
        If the engine, state, temperature, sampling, or storage options
        are inconsistent.
    """
    if settings.reference_format not in ("leapr", "ncmat"):
        raise ValueError("reference_format must be leapr or ncmat.")
    if settings.material_state not in ("solid", "liquid"):
        raise ValueError("MATERIAL_STATE must be solid or liquid.")
    if type(settings.n_samples) is not int or settings.n_samples < 1:
        raise ValueError("N_SAMPLES must be a positive integer.")
    if settings.xs_sample_count is not None and (
            type(settings.xs_sample_count) is not int or not 1 <= settings.xs_sample_count <= 1000):
        raise ValueError("XS characterization count must be an integer from 1 to 1000.")
    if type(settings.batch_size) is not int or settings.batch_size < 1:
        raise ValueError("BATCH_SIZE must be a positive integer.")
    effective = {key: getattr(settings, key) for key in dataset.SAMPLING_OVERRIDE_KEYS}
    try:
        dataset._sampling_overrides(effective)
    except ValueError as error:
        raise ValueError(f"Invalid effective sampling settings: {error}") from error
    for name in ("shared_grid_structure", "fast_amplitude_config", "auto_normalize"):
        if type(getattr(settings, name)) is not bool:
            raise ValueError(f"{name} must be a boolean.")
    validate_sampling_operations(settings)
    if settings.material_state == "liquid":
        raise ValueError("Production is restricted to solid materials; liquid support is deferred.")
    if settings.temperature_k is not None:
        raise ValueError("Solid sampling must not specify temperature_k.")
    if settings.grid_partition_method != "manual" and settings.manual_energy_ranges is not None:
        raise ValueError("MANUAL_ENERGY_RANGES requires manual partitioning.")
    if settings.grid_partition_method == "manual" and not settings.manual_energy_ranges:
        raise ValueError("Manual partitioning requires MANUAL_ENERGY_RANGES.")
    if settings.max_energy_shift_mev == 0 and settings.max_amplitude_shift_pct == 0:
        raise ValueError("At least one perturbation limit must be positive.")
