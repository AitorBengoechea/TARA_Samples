"""Generate and validate self-contained TARA phonon-spectrum datasets.

Material definitions live under source_materials/. Compact HDF5 files live
under generated_materials/. All selected materials are sampled and tested before any
new dataset is published. No original file is needed to read the catalog.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
import secrets
import stat
import sys
import tempfile

from dataset_generation import dataset_parameters as dataset
from dataset_generation import sampling_parameters as sampling

from dataset_generation import RunSettings
from dataset_generation.persistence.manifest import write_manifest
from dataset_generation.reporting.performance import (MaterialPerformance, RunPerformance, collect_performance,
                                            material_scope, measure)
from dataset_generation.reporting.performance_report import write_material_reports
from dataset_generation.workflow import material_catalog
from dataset_generation.persistence.publication import check_destination, check_output_paths, publish_all
from dataset_generation.persistence.reconstruction import require_backend, extract_parameters
from dataset_generation.acceptance.scientific import validate_all, validate_reference
from dataset_generation.workflow.settings import _resolve_random_seed, _settings, _validate_run_options
from dataset_generation.workflow.material_inputs import (_prune_missing_material_parameters, _selected_materials,
                                                         _material_templates, _check_template, flat_definition_path)
from dataset_generation.workflow.material_definition import load_definition
from dataset_generation.workflow.prepared_inputs import (PreparedTemplates, prepare_templates, read_stage, write_stage)


def _load_validated_reference(settings: RunSettings, source_path: Path):
    """Load the TARA-standardized spectrum and check it before sampling."""
    from dataset_generation.backends.reference import load_reference

    try:
        reference, label, selected_temperature = load_reference(settings, source_path)
        validate_reference(reference.energy_grid, reference.density_values)
    except Exception as error:
        raise RuntimeError(f"Reference validation failed for {source_path}: {error}") from error
    return reference, label, selected_temperature


def _xs_neutron_source(templates):
    """Return the acquired neutron source without adding it to reconstruction inputs."""
    if isinstance(templates, PreparedTemplates):
        source = templates.acquired.get("neutron_endf")
        return None if source is None else source.path
    return None


def _check_generation_readiness(settings: RunSettings, templates: dict[str, Path]) -> None:
    """Check one material's native prerequisites before any sampling starts.

    Parameters
    ----------
    settings : RunSettings
        Material settings with the effective seed already resolved.
    templates : dict of str to pathlib.Path
        Selected and auxiliary source evaluations.

    Notes
    -----
    Case planning uses the existing seed and draws no sampling variates.
    Generation reloads and revalidates the sources when it needs them.
    """
    from dataset_generation.analysis.reference_calculation import resolve_reference_mass
    from dataset_generation.sampling_engine.cases import check_batch_matrix_limit, sampling_cases

    source = templates["." + settings.reference_format]
    reference, _, _ = _load_validated_reference(settings, source)
    reconstruction = extract_parameters(settings, templates)
    resolve_reference_mass(settings, source.read_bytes(), reconstruction)
    if settings.xs_sample_count is not None:
        from dataset_generation.analysis.ensemble_cross_sections import (
            NATIVE_SOLID_ROUTE, choose_engine, check_native_solid_readiness)
        base = _xs_neutron_source(templates)
        if choose_engine(reconstruction, base) == NATIVE_SOLID_ROUTE:
            check_native_solid_readiness(reference, reconstruction["ncrystal"], settings.atom_label, base)
    for case in sampling_cases(settings, reference):
        check_batch_matrix_limit(settings, reference, case)


def _generate_dataset(settings: RunSettings, material: str, templates: dict[str, Path],
                      destination: Path, *, software: dict) -> dict:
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
    software : dict
        Shared software provenance collected once for the generation run.

    Returns
    -------
    dict
        Original spectra retained only for numerical acceptance comparison.
    """
    from dataset_generation.sampling_engine.cases import sampling_cases
    from dataset_generation.reporting.provenance import metadata
    from dataset_generation.workflow.streaming import write_dataset
    from dataset_generation.analysis.reference_calculation import calculate_reference

    suffix = "." + settings.reference_format
    source_path = templates[suffix]
    template_bytes = {key: (path.name, path.read_bytes()) for key, path in templates.items()}
    source_bytes = template_bytes[suffix][1]
    with measure("reference_preparation"):
        reference, reference_temperature, selected_temperature = _load_validated_reference(settings, source_path)
    with measure("reconstruction_parameters"):
        reconstruction = extract_parameters(settings, templates)
    for key, path in templates.items():
        if path.read_bytes() != template_bytes[key][1]:
            raise RuntimeError(f"Template changed while loading: {path}")

    with measure("reference_characterization"):
        characterization = calculate_reference(settings, reference, source_bytes, reconstruction)

    with measure("case_preparation"):
        cases = sampling_cases(settings, reference)
    print(f"Sampling {settings.n_samples:,} {material} spectra from {settings.reference_format} "
          f"(effective random seed={settings.random_seed}).", flush=True)
    run_metadata = metadata(settings, material, source_path, source_bytes, reference_temperature,
                            selected_temperature, software=software)
    run_metadata["source_suffix"] = suffix
    run_metadata["sources"] = {
        key: {"filename": filename, "sha256": hashlib.sha256(contents).hexdigest(),
              "nuclear_data_library": settings.source_libraries[key[1:]]}
        for key, (filename, contents) in template_bytes.items()
    }
    if isinstance(templates, PreparedTemplates):
        templates.extend_metadata(run_metadata)
    xs_options = ({"xs_base_endf": _xs_neutron_source(templates)}
                  if settings.xs_sample_count is not None else {})
    expected = write_dataset(settings, destination, reference, cases, reconstruction, run_metadata,
                             reference_characterization=characterization, **xs_options)
    print(f"Staged reference and accepted compact samples in {destination}", flush=True)
    return expected


def main() -> None:
    """Validate all selected materials, then generate their datasets sequentially."""
    performance = None
    try:
        with collect_performance() as performance:
            try:
                _main(performance)
            except BaseException as error:
                if performance.error is None:
                    performance.error = f"{type(error).__name__}: {error}"
                raise
    finally:
        if performance is not None and performance.production:
            write_material_reports(dataset.DATASET_ROOT / "performance_report", performance)


def _check_output_root(output_root: Path, public_root: Path) -> None:
    """Check the generator directory and the catalogue path before any write."""
    check_output_paths(public_root, output_root, output_root / "manifest.json")
    try:
        mode = output_root.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        raise ValueError(f"Expected a regular output root: {output_root}")


def _prepare_run(performance: RunPerformance, output_root: Path, public_root: Path,
                 *, check_inputs: bool, stack: ExitStack, staged_inputs=None):
    """Resolve the ordered material runs and check every prerequisite before sampling.

    Input-only mode never creates output directories. Production mode checks
    report destinations and every material's readiness before creating the
    output directory. Errors are translated by the CLI caller, not here.
    """
    runs = []
    replacements = []
    _check_output_root(output_root, public_root)
    selected = _selected_materials()
    stage = None if staged_inputs is None else read_stage(staged_inputs, selected)
    if stage is not None and set(stage[1]) != {name for name in selected if flat_definition_path(name) is not None}:
        raise ValueError("Staged inputs do not match the current flat material definitions.")
    check_output_paths(public_root, output_root,
                       *(output_root / f"{material}.h5" for material in selected))
    if not check_inputs:
        for folder in ("validation_report", "performance_report"):
            report_root = dataset.DATASET_ROOT / folder
            names = [f"{material}.txt" for material in selected]
            if folder == "performance_report":
                names.append("summary.csv")
            check_output_paths(public_root, report_root, *(report_root / name for name in names))
        performance.production = True
    for material in selected:
        performance.materials.setdefault(material, MaterialPerformance())
    for material in selected:
        with material_scope(material) as metrics, measure("configuration"):
            definition_path = flat_definition_path(material)
            if definition_path is None:
                templates = _material_templates(material)
                settings = _settings(material, templates)
            else:
                definition = load_definition(definition_path)
                templates = prepare_templates(definition, stack, stage)
                settings = _settings(material, templates, definition=definition)
            metrics.requested_candidates = settings.n_samples
            metrics.sampling_method = settings.sampling_method
            metrics.batch_size = settings.batch_size
            _validate_run_options(settings)
            destination = dataset.MATERIALS_ROOT / f"{material}.h5"
            existing = check_destination(destination)
            runs.append((material, settings, templates, destination))
            if existing:
                replacements.append(f"{material}: {', '.join(path.name for path in existing)}")
    libraries = {settings.nuclear_data_library for _, settings, _, _ in runs}
    if len(libraries) != 1:
        raise ValueError("Select materials from one reference nuclear data library per run; "
                         f"found {', '.join(sorted(libraries))}.")
    backend = require_backend()
    if check_inputs:
        backend.check_generation_api()
        if any(".leapr" in templates for _, _, templates, _ in runs):
            backend.check_solid_temperature_api()
    else:
        backend.check_environment({suffix for _, _, templates, _ in runs for suffix in templates})
    # Full readiness is compute-side. The dispatcher checks inputs without
    # requiring the installed scientific engines used by the compute job.
    for material, settings, templates, _ in runs:
        with material_scope(material), measure("reference_preflight"):
            if check_inputs:
                backend.check_sampling_configuration(settings)
                _load_validated_reference(settings, templates["." + settings.reference_format])
            else:
                _check_generation_readiness(settings, templates)
        print(f"Reference validation passed: {material}", flush=True)
    if not check_inputs:
        output_root.mkdir(parents=True, exist_ok=True)
        if not stat.S_ISDIR(output_root.lstat().st_mode):
            raise ValueError(f"Expected a regular output root: {output_root}")
    return selected, runs, replacements


def _generate_and_publish(performance: RunPerformance, output_root: Path,
                          selected, runs, replacements, *, validation_temperature_k: float) -> None:
    """Generate every staged dataset, accept the entire run, then publish atomically."""
    # One combined replacement warning at job startup; preflight remains silent.
    if replacements:
        print(
            "WARNING: Existing dataset file(s):\n  " + "\n  ".join(replacements)
            + "\nThey will be replaced with the new datasets after all selected materials pass final validation; "
            "missing output files will be created.",
            flush=True,
        )

    print(f"Selected {len(runs)} material(s): {', '.join(run[0] for run in runs)}", flush=True)
    from dataset_generation.reporting.provenance import software_metadata

    software = software_metadata()
    performance.software = software
    with tempfile.TemporaryDirectory(prefix=".tara-staging-", dir=dataset.MATERIALS_ROOT) as temp:
        staging = Path(temp)
        expected = {}
        for index, (material, settings, templates, _) in enumerate(runs, start=1):
            print(f"\nMaterial {index}/{len(runs)}: {material}", flush=True)
            target = staging / f"{material}.h5"
            with material_scope(material) as metrics, measure("generation_total"):
                expected[material] = _generate_dataset(settings, material, templates, target, software=software)
                try:
                    metrics.staged_hdf5_bytes = target.stat().st_size
                except OSError as error:
                    print(f"WARNING: Cannot measure staged HDF5 size for {material}: {error}",
                          file=sys.stderr, flush=True)
        # Original samples are comparison targets only, never reconstruction inputs.
        with measure("acceptance_all"):
            validate_all(staging, [run[0] for run in runs],
                         {material: settings.random_seed for material, settings, _, _ in runs}, expected,
                         report_dir=dataset.DATASET_ROOT / "validation_report",
                         validation_temperature_k=validation_temperature_k,
                         require_reference_thermodynamics=True,
                         require_ensemble_thermodynamics=True,
                         require_ensemble_vdos=True,
                         require_ensemble_xs=True)
        for _, _, templates, _ in runs:
            if isinstance(templates, PreparedTemplates):
                templates.verify()
        with measure("publication"):
            publish_all(runs, staging, lambda: write_manifest(
                output_root, required_materials=selected))
            performance.published = True
    print("Published all selected datasets after successful validation.", flush=True)


def _main(performance: RunPerformance) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true", help="check templates and reference VDOS without sampling")
    mode.add_argument("--manifest-only", action="store_true", help="refresh the material catalog without sampling")
    parser.add_argument("--validation-temperature-k", type=float, default=293.6,
                        help="ENDF acceptance calculation temperature for solids (default: 293.6 K)")
    acquisition = parser.add_mutually_exclusive_group()
    acquisition.add_argument("--stage-inputs", type=Path, help="write verified flat inputs after --check-inputs to a new private directory")
    acquisition.add_argument("--staged-inputs", type=Path, help="use a verified private staging receipt without remote acquisition")
    args = parser.parse_args()
    if args.stage_inputs is not None and not args.check_inputs:
        parser.error("--stage-inputs requires --check-inputs.")
    if args.staged_inputs is not None and args.manifest_only:
        parser.error("--staged-inputs cannot be used with --manifest-only.")
    if not dataset.is_positive_temperature(args.validation_temperature_k):
        parser.error("--validation-temperature-k must be finite and positive.")
    output_root = dataset.MATERIALS_ROOT
    public_root = dataset.PUBLIC_MATERIALS_ROOT
    if args.manifest_only:
        _check_output_root(output_root, public_root)
        output_root.mkdir(parents=True, exist_ok=True)
        print(f"Updated {write_manifest(output_root)}", flush=True)
        return
    with ExitStack() as stack:
        try:
            if args.stage_inputs is not None:
                check_output_paths(public_root, args.stage_inputs)
                check_output_paths(dataset.SOURCE_MATERIALS_ROOT, args.stage_inputs)
            selected, runs, replacements = _prepare_run(
                performance, output_root, public_root, check_inputs=args.check_inputs,
                stack=stack, staged_inputs=args.staged_inputs)
            if args.stage_inputs is not None:
                write_stage(args.stage_inputs, selected, runs)
        except (OSError, RuntimeError, ValueError, OverflowError, MemoryError) as error:
            performance.error = f"{type(error).__name__}: {error}"
            parser.error(str(error))

        if args.check_inputs:
            for material, _, templates, _ in runs:
                print(f"Checked {material}: {', '.join(path.name for path in templates.values())}")
            return

        _generate_and_publish(performance, output_root, selected, runs, replacements,
                              validation_temperature_k=args.validation_temperature_k)
