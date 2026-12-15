"""Final HDF5-only acceptance: sample integrity, case replay and engine checks."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile

import tables

from dataset_generation.persistence.inspection import inspect_dataset as _dataset_summary
from dataset_generation.reporting.performance import material_scope, measure
from dataset_generation.persistence.reconstruction import read_parameters, require_backend
from dataset_generation.persistence.replay import read_sample as _sample
from dataset_generation.sampling_engine.selection import acceptance_sample_id
from dataset_generation.reporting.validation_report import _material_report
from dataset_generation.acceptance.integrity import (validate_reference, _check_sample_ids,
    _check_multipliers, _check_reference, _compare_sample)


def check_endf(path: Path) -> None:
    """Check basic ENDF-6 record structure and a terminated MF 7 MT 4 section.

    This is a structural smoke test, not a physics or full ENDF validator.
    """
    active = None
    sections = set()
    count = 0
    with path.open(encoding="ascii") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            if len(line) < 75:
                raise ValueError("Truncated ENDF record.")
            mat, mf, mt = int(line[66:70]), int(line[70:72]), int(line[72:75])
            if active is not None:
                if (mat, mf, mt) == active:
                    count += 1
                    continue
                if (mat, mf, mt) == (active[0], 7, 0) and count >= 2:
                    sections.add(active[2])
                    active = None
                    continue
                raise ValueError("Unterminated or incomplete MF 7 section.")
            if mf == 7 and mt > 0 and mat > 0:
                active = (mat, mf, mt)
                count = 1
    if active is not None or 4 not in sections:
        raise ValueError("No complete MF 7 MT 4 thermal inelastic section.")


def validate_all(root, materials, seed, expected, *, report_dir: Path | None = None,
                 validation_temperature_k: float = 293.6,
                 require_reference_thermodynamics: bool = False,
                 require_ensemble_thermodynamics: bool = False,
                 require_ensemble_vdos: bool = False, require_ensemble_xs: bool = False):
    """Run reference and sample integrity checks, case replay and ENDF acceptance.

    Parameters
    ----------
    root : pathlib.Path
        Private staging root containing only compact material datasets.
    materials : iterable of str
        Names of all materials sampled in this execution.
    seed : int or mapping of str to int
        Effective seed per material for reproducible acceptance selection.
        A single integer remains supported for existing callers.
    expected : dict
        Temporary original spectra keyed by material and sample ID.
        Includes the reference (ID 0, with its original energy-origin flag),
        the first sample of every case and the engine acceptance samples.
        Used only as comparison targets, never as reconstruction inputs.
    report_dir : pathlib.Path or None
        Optional external directory for one text report per selected material.
        Selected reports are overwritten; unselected reports are left unchanged.
    validation_temperature_k : float
        Independent ENDF acceptance temperature for fixed-VDOS solids.
    require_reference_thermodynamics : bool
        Require the reference characterization flag and group for solid
        production. Default False allows legacy schema-6 files.
    require_ensemble_thermodynamics : bool
        Require the new ensemble characterization for solid production.
        Default False allows explicit validation of legacy schema-6 files.
    require_ensemble_vdos : bool
        Require the accepted-population VDOS summary for new production files.
    require_ensemble_xs : bool
        Require the XS coverage summary for current acquired-source production.

    Raises
    ------
    RuntimeError
        If sample integrity, reconstruction or any required engine fails.
        No publication occurs.
    """
    if (isinstance(validation_temperature_k, bool) or not isinstance(validation_temperature_k, (int, float))
            or not math.isfinite(validation_temperature_k) or validation_temperature_k <= 0):
        raise ValueError("Validation temperature must be finite and positive.")
    if report_dir is not None:
        if report_dir.is_symlink():
            raise ValueError("Validation report directory must not be a symbolic link.")
        report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        backend = require_backend()
    except Exception as error:
        if report_dir is not None:
            for material in materials:
                with _material_report(report_dir, material, timestamp) as report:
                    print(f"Overall acceptance: FAILED — {error}", file=report, flush=True)
        raise

    failures = []
    passed = attempted = 0
    print("\nDATASET VALIDATION", flush=True)
    for material in materials:
        with _material_report(report_dir, material, timestamp) as report:
            def emit(message):
                print(message, flush=True)
                if report is not None:
                    print(message, file=report, flush=True)

            material_seed = seed[material] if isinstance(seed, Mapping) else seed
            with material_scope(material) as performance, measure("acceptance"):
                material_passed, material_attempted, material_failures = _validate_material(
                    root, material, material_seed, expected, backend, emit, validation_temperature_k,
                    require_recorded_seed=isinstance(seed, Mapping),
                    require_reference_thermodynamics=require_reference_thermodynamics,
                    require_ensemble_thermodynamics=require_ensemble_thermodynamics,
                    require_ensemble_vdos=require_ensemble_vdos, require_ensemble_xs=require_ensemble_xs)
                if performance is not None:
                    performance.acceptance_checks_passed = material_passed
                    performance.acceptance_checks_attempted = material_attempted
                    performance.acceptance_failures = len(material_failures)
            passed += material_passed
            attempted += material_attempted
            failures.extend(material_failures)
            if report is not None:
                print(f"Validation summary: {material_passed}/{material_attempted} engine checks passed; "
                      f"{len(material_failures)} failure(s).", file=report)
                status = "FAILED" if material_failures or not material_attempted else "PASSED"
                print(f"Overall acceptance: {status}", file=report, flush=True)
    print(f"Validation summary: {passed}/{attempted} engine checks passed; {len(failures)} failure(s).", flush=True)
    if failures or not attempted:
        raise RuntimeError("Dataset acceptance failed; no new material datasets published.")


def _validate_material(root, material, seed, expected, backend, emit, validation_temperature_k,
                       *, require_recorded_seed=False, require_reference_thermodynamics=False,
                       require_ensemble_thermodynamics=False, require_ensemble_vdos=False, require_ensemble_xs=False):
    """Run the existing scientific checks for one material and return its results."""
    failures = []
    passed = attempted = 0
    path = root / f"{material}.h5"
    try:
        summary = _dataset_summary(path, material)
        with tables.open_file(path, "r") as info:
            metadata = json.loads(info.root._v_attrs.metadata_json)
            emit(f"{material} | dataset_id={info.root._v_attrs.dataset_id} | "
                 f"generator_version={metadata.get('generator_version') or 'unknown'} | "
                 f"generator_commit={metadata.get('generator_commit') or 'unknown'}")
            if require_recorded_seed and (type(metadata.get("random_seed")) is not int
                                          or metadata["random_seed"] != seed):
                raise ValueError("Recorded random_seed differs from the effective material seed.")
            emit(f"{material} | effective random seed={seed}")
            emit(f"{material} | structural integrity PASSED")
            if 0 not in expected.get(material, {}):
                raise ValueError("Missing original reference comparison target (sample_id=0).")
            _check_reference(info, expected[material][0])
            reference = info.root.reference
            reference_energy, reference_density = reference.energy_ev[:], reference.density_per_ev[:]
            reference_origin = reference._v_attrs.original_starts_at_zero
            validate_reference(reference_energy, reference_density)
            emit(f"{material} | sample_id=0 | reference preservation PASSED")
            from dataset_generation.persistence.reference_thermodynamics import validate_stored_reference
            validate_stored_reference(info, metadata, emit, required=require_reference_thermodynamics)
            from dataset_generation.persistence.ensemble_thermodynamics import validate_stored_ensemble
            validate_stored_ensemble(info, metadata, emit, accepted_samples=summary["n_samples"],
                                     required=require_ensemble_thermodynamics)
            from dataset_generation.persistence.ensemble_vdos import validate_stored_vdos
            validate_stored_vdos(info, metadata, emit, accepted_samples=summary["n_samples"],
                                 required=require_ensemble_vdos)
            from dataset_generation.persistence.ensemble_cross_sections import validate_stored_xs
            validate_stored_xs(info, metadata, emit, accepted_samples=summary["n_samples"],
                               required=require_ensemble_xs and "external_sources" in metadata)
            _check_sample_ids(info)
            emit(f"{material} | sample identifier integrity PASSED | {summary['n_samples']} IDs checked")
            multiplier_count = _check_multipliers(info)
            emit(f"{material} | multiplier integrity PASSED | {multiplier_count} stored values checked")
            for row in info.root.case_index:
                case_id = int(row["case_id"])
                sample_id = int(row["first_sample_id"])
                try:
                    _compare_sample(_sample(info, sample_id), expected[material][sample_id])
                except Exception as error:
                    raise ValueError(
                        f"Case {case_id} | sample_id={sample_id} | spectrum replay failed: {error}"
                    ) from error
                emit(f"{material} | case={case_id} | sample_id={sample_id} | spectrum replay PASSED")
            parameters = read_parameters(info)
            temperature = (validation_temperature_k if summary.get("temperature_model") == "fixed_vdos"
                           else summary["sampling_temperature_k"])
            emit(f"{material} | ENDF acceptance calculation temperature={temperature} K")
            uniqueness = metadata.get("thermodynamic_validation")
            if uniqueness is not None:
                emit(f"{material} | thermodynamic validation | candidates={uniqueness['candidate_samples']} | "
                     f"accepted={uniqueness['accepted_samples']} | duplicates={uniqueness['rejected_duplicates']}")
            for engine, values in sorted(parameters.items()):
                stochastic_id = (metadata["acceptance_sample_ids"][engine] if uniqueness is not None else
                                 acceptance_sample_id(seed, material, engine, summary["n_samples"]))
                for sample_id in (0, stochastic_id):
                    attempted += 1
                    try:
                        if sample_id == 0:
                            energy, density, origin = reference_energy, reference_density, reference_origin
                        else:
                            spectrum = _sample(info, sample_id)
                            _compare_sample(spectrum, expected[material][sample_id])
                            emit(f"{material} | {engine} | sample_id={sample_id} | spectrum replay PASSED")
                            energy, density = spectrum.energy_grid, spectrum.density_values
                            origin = spectrum.original_starts_at_zero
                        with tempfile.TemporaryDirectory(prefix=".endf-check-", dir=root) as temp:
                            workdir = Path(temp).resolve()
                            with measure(f"endf_generation_{engine}"):
                                output = Path(backend.generate_endf(
                                    engine=engine, parameters=values, metadata=metadata,
                                    energy_ev=energy, density_per_ev=density,
                                    original_starts_at_zero=origin,
                                    temperature_k=temperature, workdir=workdir,
                                    runtime_report=lambda identity: emit(
                                        f"{material} | {engine} | sample_id={sample_id} | "
                                        "validation runtime=" + json.dumps(identity, sort_keys=True)),
                                ))
                            if not output.is_absolute():
                                output = workdir / output
                            if output.is_symlink() or not output.resolve().is_relative_to(workdir):
                                raise ValueError("Acceptance output must be a regular file inside workdir.")
                            if not output.is_file():
                                raise ValueError("Acceptance calculation produced no ENDF file.")
                            with measure(f"endf_check_{engine}"):
                                check_endf(output)
                        passed += 1
                        emit(f"{material} | {engine} | sample_id={sample_id} | PASSED")
                    except Exception as error:
                        message = f"{material} | {engine} | sample_id={sample_id} | FAILED: {error}"
                        failures.append(message)
                        emit(message)
    except Exception as error:
        message = f"{material} | dataset | FAILED: {error}"
        failures.append(message)
        emit(message)
    return passed, attempted, failures
