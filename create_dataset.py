"""Generate and validate self-contained TARA phonon-spectrum datasets.

Original inputs live under source_materials/. Published compact HDF5 files live
under materials/. All selected materials are sampled and tested before any
new dataset is published. No original file is needed to read the catalog.
"""


from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import re
import stat
import tempfile

import dataset_parameters as dataset
import sampling_parameters as sampling

from dataset_generation import RunSettings
from dataset_generation.manifest import write_manifest
from dataset_generation.publication import check_destination, publish_all
from dataset_generation.reconstruction import require_backend, extract_parameters
from dataset_generation.validation import validate_all


def _settings(material: str, templates: dict[str, Path]) -> RunSettings:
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
    if not isinstance(dataset.MATERIAL_PARAMETERS, dict):
        raise ValueError("MATERIAL_PARAMETERS must be a dictionary.")
    if material not in dataset.MATERIAL_PARAMETERS:
        raise ValueError(f"Missing MATERIAL_PARAMETERS entry for {material!r}.")
    try:
        reference = dataset.material_parameters(**dataset.MATERIAL_PARAMETERS[material])
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid MATERIAL_PARAMETERS entry for {material!r}: {error}") from error
    if reference["nuclear_data_library"] is None:
        raise ValueError(f"Specify nuclear_data_library for {material!r} in dataset_parameters.py.")
    formats = {suffix[1:] for suffix in templates}
    chosen = reference["reference_format"]
    if chosen is None:
        if formats == {"leapr", "ncmat"}:
            raise ValueError(
                f"Both LEAPR and NCMAT inputs exist for {material!r}. "
                f"Set reference_format='leapr' or reference_format='ncmat' "
                f"in MATERIAL_PARAMETERS[{material!r}] in dataset_parameters.py."
            )
        if len(formats) != 1:
            raise ValueError(f"No usable reference input for {material!r}.")
        chosen = next(iter(formats))
    if chosen not in formats:
        raise ValueError(f"Reference format {chosen!r} is not available for {material!r}.")
    reference["reference_format"] = chosen
    libraries = reference["source_libraries"]
    if set(libraries) - formats:
        raise ValueError(f"source_libraries names an unavailable format for {material!r}.")
    if libraries.get(chosen, reference["nuclear_data_library"]) != reference["nuclear_data_library"]:
        raise ValueError(f"Reference library must match nuclear_data_library for {material!r}.")
    reference["source_libraries"] = {
        fmt: libraries.get(fmt, reference["nuclear_data_library"]) for fmt in sorted(formats)
    }
    # Preserve the existing standalone LEAPR liquid label, including when LEAPR
    # provides reconstruction parameters but is not the selected reference.
    if "leapr" in formats and reference["material_state"] == "liquid":
        if reference["secondary_label"] is None:
            reference["secondary_label"] = "secondary"
    return RunSettings(
        **reference,
        max_energy_shift_mev=sampling.MAX_ENERGY_SHIFT_MEV,
        max_amplitude_shift_pct=sampling.MAX_AMPLITUDE_SHIFT_PCT,
        n_samples=sampling.N_SAMPLES,
        random_seed=sampling.RANDOM_SEED,
        sampling_method=sampling.SAMPLING_METHOD,
        grid_partition_method=sampling.GRID_PARTITION_METHOD,
        manual_energy_ranges=sampling.MANUAL_ENERGY_RANGES,
        domain_splitting_strategy=sampling.DOMAIN_SPLITTING_STRATEGY,
        automatic_partition_prominence_pct=sampling.AUTOMATIC_PARTITION_PROMINENCE_PCT,
        correlation_strategy=sampling.CORRELATION_STRATEGY,
        variable_coupling=sampling.VARIABLE_COUPLING,
        shared_grid_structure=sampling.SHARED_GRID_STRUCTURE,
        freeze_origin=sampling.FREEZE_ORIGIN,
        fast_amplitude_config=sampling.FAST_AMPLITUDE_CONFIG,
        amplitude_method=sampling.AMPLITUDE_METHOD,
        spatial_method=sampling.SPATIAL_METHOD,
        auto_normalize=sampling.AUTO_NORMALIZE,
        batch_size=sampling.BATCH_SIZE,
        hdf5_chunk_rows=sampling.HDF5_CHUNK_ROWS,
        max_case_matrix_mib=sampling.MAX_CASE_MATRIX_MIB,
    )


def _prune_missing_material_parameters() -> set[str]:
    """Remove configurations without a corresponding source directory.

    Returns
    -------
    set of str
        Names removed from the in-memory MATERIAL_PARAMETERS dictionary.

    Raises
    ------
    ValueError
        If the configuration dictionary or a material name is invalid,
        or a configured source directory is a symbolic link.
    OSError
        If a source directory cannot be inspected.
    """
    parameters = dataset.MATERIAL_PARAMETERS
    if not isinstance(parameters, dict):
        raise ValueError("MATERIAL_PARAMETERS must be a dictionary.")

    missing = set()
    for name in parameters:
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) is None:
            raise ValueError(f"Invalid MATERIAL_PARAMETERS material name: {name!r}.")
        directory = dataset.SOURCE_MATERIALS_ROOT / name
        if directory.is_symlink():
            raise ValueError(f"Expected a regular material directory: {directory}")
        # Distinguish missing paths from access errors; never prune on an
        # unreadable filesystem. The source root is checked by the caller.
        try:
            mode = directory.stat().st_mode
        except FileNotFoundError:
            missing.add(name)
        else:
            if not stat.S_ISDIR(mode):
                missing.add(name)

    for name in sorted(missing):
        del parameters[name]
        print(
            f"WARNING: Removed {name!r} from MATERIAL_PARAMETERS for this run: "
            f"no source directory at {dataset.SOURCE_MATERIALS_ROOT / name}.",
            flush=True,
        )
    return missing


def _selected_materials() -> tuple[str, ...]:
    """Resolve selected source directories after pruning stale configurations.

    Returns
    -------
    tuple of str
        Unique directory names, sorted for automatic discovery or in the
        supplied order for explicit selection.

    Raises
    ------
    ValueError
        If the materials root, selection or a selected directory is invalid.
    """
    if dataset.SOURCE_MATERIALS_ROOT.is_symlink() or not dataset.SOURCE_MATERIALS_ROOT.is_dir():
        raise ValueError(f"Expected a source materials directory: {dataset.SOURCE_MATERIALS_ROOT}")
    removed = _prune_missing_material_parameters()
    selection = dataset.SELECTED_MATERIALS
    if selection is None:
        names = tuple(sorted(path.name for path in dataset.SOURCE_MATERIALS_ROOT.iterdir() if path.is_dir() and not path.name.startswith(".")))
    elif isinstance(selection, str):
        names = (selection,)
    elif isinstance(selection, (list, tuple)):
        names = tuple(selection)
    else:
        raise ValueError("SELECTED_MATERIALS must be None, a folder name, or a list/tuple of names.")
    if not names:
        raise ValueError(f"No material directories selected under {dataset.SOURCE_MATERIALS_ROOT}.")
    for name in names:
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) is None:
            raise ValueError("Select materials by folder name, for example 'graphite'.")
    if len(set(names)) != len(names):
        raise ValueError("SELECTED_MATERIALS must not contain duplicate names.")
    names = tuple(name for name in names if name not in removed)
    if not names:
        raise ValueError(f"No material directories selected under {dataset.SOURCE_MATERIALS_ROOT}.")
    for name in names:
        directory = dataset.SOURCE_MATERIALS_ROOT / name
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"Expected a material directory: {directory}")
    return names


def _validate_run_options(settings: RunSettings) -> None:
    """Check the user settings for a production-format dataset.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.

    Raises
    ------
    ValueError
        If the engine, state, sample count, batch size, temperature, or
        manual partition options are inconsistent.
    """
    if settings.reference_format not in ("leapr", "ncmat"):
        raise ValueError("reference_format must be leapr or ncmat.")
    if settings.material_state not in ("solid", "liquid"):
        raise ValueError("MATERIAL_STATE must be solid or liquid.")
    if type(settings.n_samples) is not int or settings.n_samples < 1:
        raise ValueError("N_SAMPLES must be a positive integer.")
    if type(settings.batch_size) is not int or settings.batch_size < 1:
        raise ValueError("BATCH_SIZE must be a positive integer.")
    if not math.isfinite(settings.temperature_k) or settings.temperature_k <= 0.0:
        raise ValueError("TEMPERATURE_K must be finite and positive.")
    if settings.grid_partition_method != "manual" and settings.manual_energy_ranges is not None:
        raise ValueError("MANUAL_ENERGY_RANGES requires manual partitioning.")


def _material_templates(material: str) -> dict[str, Path]:
    """Find one or both inputs in a selected source material directory.

    Parameters
    ----------
    material : str
        Name of a validated directory under ``source_materials/``.

    Returns
    -------
    dict of str to pathlib.Path
        Template paths keyed by lowercase extension, including the leading dot.

    Raises
    ------
    ValueError
        If the material name is unsafe or the templates are missing,
        ambiguous, empty, or symbolic links.
    OSError
        If the directory or a template cannot be read.
    """
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", material) is None:
        raise ValueError("Select a material by folder name, for example 'graphite'.")
    directory = dataset.SOURCE_MATERIALS_ROOT / material
    # Require the material inputs to live in the selected directory.
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Expected a material directory: {directory}")

    entries = tuple(directory.iterdir())
    sources = {
        suffix: _check_template(entries, directory, suffix)
        for suffix in (".leapr", ".ncmat")
        if any(path.suffix.lower() == suffix for path in entries)
    }
    if not sources:
        raise ValueError(f"{directory} must contain a LEAPR or NCMAT input (or both).")
    return sources


def _check_template(entries: tuple[Path, ...], directory: Path, suffix: str) -> Path:
    """Check that one readable, nonempty template matches the extension.

    Parameters
    ----------
    entries : tuple of pathlib.Path
        Direct entries of the selected material directory.
    directory : pathlib.Path
        Material directory, used in validation messages.
    suffix : str
        Required lowercase file extension.

    Returns
    -------
    pathlib.Path
        Path to the validated template.

    Raises
    ------
    ValueError
        If the match is missing, ambiguous, empty, or is not a regular file.
    OSError
        If the template cannot be read.
    """
    matches = sorted(path for path in entries if path.suffix.lower() == suffix)
    if len(matches) != 1:
        raise ValueError(f"{directory} must contain exactly one {suffix} file. Found {len(matches)}.")
    path = matches[0]
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular template file: {path}")
    with path.open("rb") as template:
        if not template.read(1):
            raise ValueError(f"Template file is empty: {path}")
    return path


def _generate_dataset(settings: RunSettings, material: str, templates: dict[str, Path], destination: Path) -> dict:
    """Generate the configured cases for a validated material.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.
    material : str
        Name of the selected material directory.
    templates : dict of str to pathlib.Path
        Available validated source paths, keyed by extension.
    destination : pathlib.Path
        Private staging HDF5 file.

    Returns
    -------
    dict
        Original spectra retained only for numerical acceptance comparison.
    """
    from dataset_generation.reference import load_reference
    from dataset_generation.sampling import sampling_cases
    from dataset_generation.provenance import metadata
    from dataset_generation.storage import write_dataset

    suffix = "." + settings.reference_format
    source_path = templates[suffix]
    template_bytes = {key: (path.name, path.read_bytes()) for key, path in templates.items()}
    source_bytes = template_bytes[suffix][1]
    reference, reference_temperature, selected_temperature = load_reference(settings, source_path)
    reconstruction = extract_parameters(settings, templates)
    for key, path in templates.items():
        if path.read_bytes() != template_bytes[key][1]:
            raise RuntimeError(f"Template changed while loading: {path}")

    cases = sampling_cases(settings, reference)
    print(f"Sampling {settings.n_samples:,} {material} spectra from {settings.reference_format}.", flush=True)
    run_metadata = metadata(settings, material, source_path, source_bytes, reference_temperature, selected_temperature)
    run_metadata["source_suffix"] = suffix
    run_metadata["sources"] = {
        key: {"filename": filename, "sha256": hashlib.sha256(contents).hexdigest(),
              "nuclear_data_library": settings.source_libraries[key[1:]]}
        for key, (filename, contents) in template_bytes.items()
    }
    expected = write_dataset(settings, destination, reference, cases, reconstruction, run_metadata)
    print(f"Staged reference and {settings.n_samples:,} compact samples in {destination}", flush=True)
    return expected


def main() -> None:
    """Validate all selected materials, then generate their datasets sequentially."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true", help="check templates without sampling")
    mode.add_argument("--manifest-only", action="store_true", help="refresh the material catalog without sampling")
    args = parser.parse_args()
    if args.manifest_only:
        path = write_manifest(dataset.MATERIALS_ROOT)
        print(f"Updated {path}", flush=True)
        return
    runs = []
    replacements = []
    try:
        if dataset.MATERIALS_ROOT.is_symlink() or not dataset.MATERIALS_ROOT.is_dir():
            raise ValueError(f"Expected a regular output root: {dataset.MATERIALS_ROOT}")
        for material in _selected_materials():
            templates = _material_templates(material)
            settings = _settings(material, templates)
            _validate_run_options(settings)
            destination = dataset.MATERIALS_ROOT / f"{material}.h5"
            existing = check_destination(destination)
            runs.append((material, settings, templates, destination))
            if existing:
                replacements.append(f"{material}: {', '.join(path.name for path in existing)}")
        backend = require_backend()
        if args.check_inputs:
            backend.check_replay_api()
        else:
            backend.check_environment({suffix for _, _, templates, _ in runs for suffix in templates})
    except (OSError, RuntimeError) as error:
        parser.error(str(error))

    if args.check_inputs:
        for material, _, templates, _ in runs:
            print(f"Checked {material}: {', '.join(path.name for path in templates.values())}")
        return

    # One combined replacement warning at job startup; preflight remains silent.
    if replacements:
        print(
            "WARNING: Existing dataset file(s):\n  " + "\n  ".join(replacements)
            + "\nThey will be replaced with the new datasets after all selected materials pass final validation; "
            "missing output files will be created.",
            flush=True,
        )

    print(f"Selected {len(runs)} material(s): {', '.join(run[0] for run in runs)}", flush=True)
    with tempfile.TemporaryDirectory(prefix=".tara-staging-", dir=dataset.MATERIALS_ROOT) as temp:
        staging = Path(temp)
        expected = {}
        for index, (material, settings, templates, _) in enumerate(runs, start=1):
            print(f"\nMaterial {index}/{len(runs)}: {material}", flush=True)
            target = staging / f"{material}.h5"
            expected[material] = _generate_dataset(settings, material, templates, target)
        # Original samples are comparison targets only, never reconstruction inputs.
        validate_all(staging, [run[0] for run in runs], sampling.RANDOM_SEED, expected)
        publish_all(runs, staging, lambda: write_manifest(dataset.MATERIALS_ROOT))
    print("Published all selected datasets after successful validation.", flush=True)


if __name__ == "__main__":
    main()
