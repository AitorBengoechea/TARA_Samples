"""Export selected published samples and validate one by ACE conversion."""

import argparse
import hashlib
import json
import math
import os
import random
import secrets
from bisect import bisect_left
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

if __package__:
    from . import ncrystal_mf7, parallel_tasks, performance, selection_plan
else:
    import ncrystal_mf7
    import parallel_tasks
    import performance
    import selection_plan


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_ids(count: int, available: int, seed: int) -> list[int]:
    """Select distinct positive sample IDs in reproducible sorted order."""
    if not 1 <= count <= available:
        raise ValueError(f"Sample count must be between 1 and {available}.")
    return sorted(random.Random(seed).sample(range(1, available + 1), count))


def _validate_temperature(metadata: dict, temperature: float) -> None:
    """Check that the solid dataset supports the requested temperature in kelvin."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Calculation temperature must be finite and positive.")
    if metadata["state"] != "solid":
        raise ValueError("This pipeline supports solid datasets.")
    model = metadata.get("temperature_model")
    if model is not None and model != "fixed_vdos":
        raise ValueError(f"Unsupported solid temperature model: {model!r}.")
    if model is None and temperature != metadata.get("temperature_k"):
        raise ValueError(
            "Legacy dataset requires its recorded temperature "
            f"({metadata.get('temperature_k')} K)."
        )


def _read_json(node) -> dict:
    """Decode a schema-6 UTF-8 JSON byte array."""
    return json.loads(node.read().tobytes())


def _ids_in_range(sample_ids, first, stop):
    """Return selected IDs in the stored half-open interval."""
    return sample_ids[bisect_left(sample_ids, first):bisect_left(sample_ids, stop)]


def _read_reference(data, metadata):
    """Restore the explicit sample-zero reference from its standardized eV arrays."""
    from core.data.input_pdos import PhononSpectra

    source = data.root.reference
    if source._v_attrs.sample_id != 0:
        raise ValueError("The schema-6 reference must have sample ID 0.")
    return PhononSpectra.from_standardized(
        source.energy_ev.read(), source.density_per_ev.read(),
        original_starts_at_zero=bool(source._v_attrs.original_starts_at_zero),
        normalized=metadata["auto_normalize_reference"],
    )


def _reconstruct(data, metadata, sample_ids, *, reference=None):
    """Yield the selected ID and TARA spectrum using only the selected HDF5 rows."""
    from core.config import TaraConfig
    from core.sampler.concrete_samplers import TaraSampler

    if reference is None:
        reference = _read_reference(data, metadata)
    for row in data.root.case_index:
        case_ids = _ids_in_range(sample_ids, row["first_sample_id"], row["stop_sample_id"])
        if not case_ids:
            continue
        case = data.get_node(data.root.samples, f"case_{row['case_id']:06d}")
        generation = _read_json(case.generation_json)
        sampler = TaraSampler(
            config=TaraConfig(**_read_json(case.config_json)), spectra=reference,
            amplitude_method=generation["amplitude_method"],
            spatial_method=generation["spatial_method"],
        )
        yield from _reconstruct_case(case, sampler, case_ids)


def _reconstruct_case(case, sampler, sample_ids):
    """Replay selected rows of each topology block without reordering its boundaries."""
    from tables import Group

    for block in case._f_iter_nodes():
        if not isinstance(block, Group):
            continue
        first = int(block._v_attrs.first_sample_id)
        selected = _ids_in_range(sample_ids, first, block._v_attrs.stop_sample_id)
        if not selected:
            continue
        boundaries = block.boundaries_ev.read()
        amplitude = getattr(block, "amplitude_multipliers", None)
        for sample_id in selected:
            row = sample_id - first
            if block.sample_id[row] != sample_id:
                raise ValueError(f"Stored sample ID does not match requested ID {sample_id}.")
            yield sample_id, sampler.reconstruct_sample(
                boundaries=boundaries,
                spatial_multipliers=block.spatial_multipliers[row],
                amplitude_multipliers=None if amplitude is None else amplitude[row],
                mode=str(case._v_attrs.evaluation_mode),
            )


def _leapr_template(parameters):
    """Map stored NJOY metadata to TARA's LEAPR input model."""
    import numpy as np
    from input_output.leapr.core import LeaprFile

    block = dict(parameters["temperature_block"])
    if block["nd"] or parameters.get("source_discrete_modes", {}).get("nd"):
        raise ValueError("The pipeline has been qualified for continuous LEAPR spectra only.")
    template = LeaprFile("<schema-6 NJOY metadata>")
    # The stored cards supply the grids and material parameters. TARA supplies the sample density.
    for key in ("module_call_line", "file_units_line", "title", "run_control_params",
                "material_info", "principal_scatterer", "secondary_scatterer", "grid_params",
                "alpha_grid", "beta_grid", "stop_card_found"):
        setattr(template, key, parameters[key])
    template.temp_blocks = [block]
    template.first_positive_energy_grid = np.arange(block["ni"]) * block["delta"]
    # Schema 6 omits LEAPR comments. Supply the five ENDF-6 MF 1 descriptive records.
    template.footer_comments = [
        "'TARA_Samples thermal scattering law'/\n",
        "'NJOY LEAPR calculation from a stored stochastic spectrum'/\n",
        "'Sample reconstructed from the published reference and multipliers'/\n",
        "'The calculation temperature is recorded in MF 7'/\n",
        "'See the ZIP manifest for sample and dataset provenance'/\n",
    ]
    return template


def _leapr_calls(data, metadata, sample_ids, temperature, work):
    """Reconstruct spectra and build decks in the process owning the HDF5 file."""
    from input_output.leapr.workflows import serialize_leapr_spectrum
    from processing.deck_builders.leapr_builder import build_leapr_deck_from_module

    parameters = _read_json(data.root.reconstruction.njoy.parameters_json)
    template = _leapr_template(parameters)
    seen = set()
    expected = set(sample_ids)
    for sample_id, spectrum in performance.timed_iter(
            "spectrum_reconstruction", _reconstruct(data, metadata, sample_ids)):
        if sample_id in seen or sample_id not in expected:
            raise ValueError(f"Unexpected or duplicate reconstructed sample ID {sample_id}.")
        path = work / f"sample_{sample_id:06d}.endf"
        module = serialize_leapr_spectrum(
            template, spectrum, temperature=temperature, export_full_spectra=True,
            material_state="solid",
        )
        seen.add(sample_id)
        yield sample_id, build_leapr_deck_from_module(module), path
    if seen != expected:
        raise ValueError("One or more selected sample IDs are missing from the dataset.")


def _write_leapr(njoy, sample_id, deck, path):
    """Execute a prepared deck using TARA's isolated NJOY processor."""
    njoy.execute_leapr(deck, str(path))
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"No ENDF output for sample {sample_id}.")
    return sample_id, path


def _execute_leapr_task(njoy_exec, sample_id, deck, path):
    """Run one independent, pickleable NJOY task in a TARA worker."""
    from processing.backends.njoy_processor import NjoyProcessor

    return _write_leapr(NjoyProcessor(njoy_exec=njoy_exec), sample_id, deck, path)


def _generate_raw_endf(data, metadata, sample_ids, temperature, njoy_exec, work, *, n_jobs=1):
    """Yield generated NJOY files before independent distribution checks.

    Only plain deck text, IDs and paths cross process boundaries. Reconstruction
    and HDF5 access remain in the parent; workers run isolated NJOY executions.
    """
    workers = parallel_tasks.worker_count(n_jobs, len(sample_ids))
    calls = performance.timed_iter(
        "reconstruction_and_deck_preparation", _leapr_calls(data, metadata, sample_ids, temperature, work))
    if workers == 1:
        from processing.backends.njoy_processor import NjoyProcessor

        njoy = NjoyProcessor(njoy_exec=njoy_exec)
        for sample_id, deck, path in calls:
            with performance.measure("serial_njoy_execution"):
                result = performance.call("njoy_generation", _write_leapr, njoy, sample_id, deck, path)
            yield result
    else:
        yield from parallel_tasks.completed_calls(
            _execute_leapr_task,
            ((njoy_exec, sample_id, deck, path) for sample_id, deck, path in calls),
            workers, stage="njoy_generation",
        )


def _validate_endf_file(validator, sample_id, path, temperature):
    """Return the encoded temperature after the existing MF7 and temperature checks."""
    from processing.validators.tsl_temperature import read_tsl_temperatures

    if not validator.validate_sab_tape(str(path)):
        raise ValueError(f"Sample {sample_id} failed MF 7 / MT 4 validation.")
    validator.validate_tsl_temperature(str(path), temperature, sample_id=str(sample_id))
    encoded, = read_tsl_temperatures(path)
    return encoded


def _validate_endf_task(sample_id, path, temperature):
    """Validate one independent tape in a TARA worker."""
    from processing.validators.endf_validator import EndfValidator

    return sample_id, (path, _validate_endf_file(EndfValidator(), sample_id, path, temperature))


def _validated_files(raw_files, temperature, *, n_jobs=1):
    """Yield file validation results, independently of their completion order."""
    workers = parallel_tasks.worker_count(n_jobs, len(raw_files))
    if workers == 1:
        from processing.validators.endf_validator import EndfValidator

        validator = EndfValidator()
        for sample_id, path in raw_files.items():
            with performance.measure("serial_endf_validation"):
                encoded = performance.call("endf_validation", _validate_endf_file, validator, sample_id, path, temperature)
            yield sample_id, (path, encoded)
    else:
        yield from parallel_tasks.completed_calls(
            _validate_endf_task,
            ((sample_id, path, temperature) for sample_id, path in raw_files.items()),
            workers, stage="endf_validation",
        )


def _sample_batch(dataset, metadata, sample_ids, temperature, njoy_exec, work, profile, ace_base=None):
    """One read-only HDF5 handle per batch, opened inside its owning worker."""
    # Dedicated worker only: cap future library initialization before imports,
    # then limit already-loaded native pools (including spawn/forkserver preloads).
    parallel_tasks.configure_sample_worker_threads()
    import tables
    from core.config import TaraConfig  # load reconstruction dependencies before limiting pools
    from core.sampler.concrete_samplers import TaraSampler
    from input_output.leapr.workflows import serialize_leapr_spectrum
    from processing.deck_builders.leapr_builder import build_leapr_deck_from_module
    from processing.backends.njoy_processor import NjoyProcessor
    from processing.validators.endf_validator import EndfValidator
    if ace_base is not None:
        from processing.pipelines.ace_pipeline import UniversalAcePipeline
    from threadpoolctl import threadpool_limits

    results = []
    timings = []
    ace_receipt = None

    def timed(stage, function, *args):
        if not profile:
            return function(*args)
        result, info = performance.measured_call(function, args)
        timings.append((stage, info))
        return result

    with threadpool_limits(limits=1), tables.open_file(dataset, mode="r") as data:
        parallel_tasks.limit_loaded_python_pools()
        njoy = NjoyProcessor(njoy_exec=njoy_exec)
        validator = EndfValidator()
        calls = iter(_leapr_calls(data, metadata, sample_ids, temperature, work))
        while True:
            call = timed("reconstruction_and_deck_preparation", next, calls, None)
            if call is None:
                if profile:
                    timings.pop()  # Iterator exhaustion is not a sample.
                break
            sample_id, deck, path = call
            timed("njoy_generation", _write_leapr, njoy, sample_id, deck, path)
            encoded = timed("endf_validation", _validate_endf_file, validator, sample_id, path, temperature)
            results.append((sample_id, (path, encoded)))
            if ace_base is not None:
                # This batch contains only the first selected sample. ACE uses
                # its worker slot, not a second pool or an extra CPU allocation.
                ace_receipt = timed("ace_conversion_and_hash", _checked_ace,
                                    sample_id, path, ace_base, temperature, njoy_exec, work)
    return results, timings, ace_receipt


def _sample_batches(sample_ids, workers, ace_base):
    """Use small balanced batches; give the deterministic ACE sample an early slot."""
    size = max(1, len(sample_ids) // (8 * workers))
    if ace_base is not None:
        yield sample_ids[:1], ace_base
        sample_ids = sample_ids[1:]
    for i in range(0, len(sample_ids), size):
        yield sample_ids[i:i + size], None


def _generate_endf(data, metadata, sample_ids, temperature, njoy_exec, work, *,
                   n_jobs=1, progress=None, ace_base=None, ace_results=None):
    """Generate and validate the selected NJOY files in a single pool."""
    workers = parallel_tasks.worker_count(n_jobs, len(sample_ids))
    if (ace_base is None) != (ace_results is None):
        raise ValueError("An overlapping ACE check requires an input and a receipt sink.")
    if ace_results is not None and ace_results:
        raise ValueError("The ACE receipt sink must be empty.")
    files = {}

    def record(sample_id, result):
        if sample_id in files or sample_id not in expected:
            raise ValueError(f"Unexpected or duplicate generated sample ID {sample_id}.")
        files[sample_id] = result
        if progress is not None:
            progress(len(files), len(sample_ids))

    expected = set(sample_ids)
    if workers == 1:
        from processing.validators.endf_validator import EndfValidator

        validator = EndfValidator()
        for sample_id, path in performance.timed_iter(
                "raw_generation", _generate_raw_endf(data, metadata, sample_ids, temperature, njoy_exec, work)):
            with performance.measure("serial_endf_validation"):
                encoded = performance.call("endf_validation", _validate_endf_file, validator, sample_id, path, temperature)
            record(sample_id, (path, encoded))
    else:
        # Small contiguous batches amortize HDF5 opening/template setup while
        # allowing dynamic scheduling. No HDF5 or scientific objects are pickled.
        dataset = str(Path(data.filename).resolve())
        report = performance.current()
        calls = ((dataset, metadata, batch, temperature, njoy_exec, work,
                  report is not None, base)
                 for batch, base in _sample_batches(sample_ids, workers, ace_base))
        with performance.measure("parallel_sample_pipeline"):
            for results, timings, receipt in parallel_tasks.completed_calls(
                    _sample_batch, calls, workers, stage="sample_pipeline_batch"):
                if report is not None:
                    for stage, info in timings:
                        report.task(stage, info)
                if receipt is not None:
                    if ace_results is None or ace_results:
                        raise ValueError("Unexpected or duplicate ACE receipt.")
                    ace_results.append(receipt)
                for sample_id, result in results:
                    record(sample_id, result)
        if ace_base is not None and not ace_results:
            raise ValueError("The overlapping ACE check did not complete.")
    if set(files) != expected:
        raise ValueError("One or more selected samples were not generated and validated.")
    return files


def _validate_ace(endf_path, base_endf, temperature, njoy_exec, work):
    """Run TARA's native ACE pipeline on exactly one generated ENDF tape."""
    from processing.pipelines.ace_pipeline import UniversalAcePipeline

    outputs = UniversalAcePipeline(njoy_exec=njoy_exec, n_jobs=1).run_from_directory(
        base_endf_path=str(base_endf), temperature=temperature, tsl_directory=str(endf_path),
        output_dir=str(work / "ace"),
    )
    return _sha256(Path(outputs[endf_path.stem]))


def _checked_ace(sample_id, path, base_endf, temperature, njoy_exec, work):
    """Bind early ACE success to the exact input bytes; keep ACE outputs private."""
    endf_hash, base_hash = _sha256(path), _sha256(base_endf)
    with TemporaryDirectory(dir=work) as directory:
        ace_hash = _validate_ace(path, base_endf, temperature, njoy_exec, Path(directory))
    if (_sha256(path), _sha256(base_endf)) != (endf_hash, base_hash):
        raise ValueError("ACE inputs changed during conversion.")
    return {"sample_id": sample_id, "endf_sha256": endf_hash,
            "base_endf_sha256": base_hash, "ace_sha256": ace_hash}


def _accept_ace_receipt(receipt, sample_id, path, base_endf):
    """Recheck early ACE inputs at the publication gate, never rerun on mismatch."""
    if (receipt["sample_id"] != sample_id or receipt["endf_sha256"] != _sha256(path)
            or receipt["base_endf_sha256"] != _sha256(base_endf)):
        raise ValueError("Overlapping ACE receipt does not match the final inputs.")
    return receipt["ace_sha256"]


def _runtime_provenance(njoy_exec):
    """Identify the installed TARA distribution and the NJOY binary used."""
    from processing.backends.njoy_executable import resolve_njoy_executable

    tara = distribution("tara")
    install = json.loads(tara.read_text("direct_url.json") or "{}")
    runtime = {
        "tara_version": tara.version,
        "tara_commit": (
            install.get("vcs_info", {}).get("commit_id") or os.environ.get("TARA_SAMPLES_TARA_COMMIT")
        ),
        "njoy_sha256": _sha256(resolve_njoy_executable(njoy_exec)),
    }
    if image := os.environ.get("TARA_SAMPLES_RUNTIME_IMAGE"):
        runtime["runtime_image"] = image
    return runtime


def _dataset_path(material: str) -> Path:
    """Resolve a published material without accepting a path as a material ID."""
    materials = ROOT / "materials"
    catalogue = json.loads((materials / "manifest.json").read_text(encoding="utf-8"))
    if Path(material).name != material or not any(
        entry["material_id"] == material for entry in catalogue["materials"]
    ):
        raise ValueError(f"Unknown material: {material!r}.")
    return materials / f"{material}.h5"


def _publish_zip(output, archive, files, manifest, *, reference=None):
    """Write a staged archive and publish it without replacing an existing ZIP."""
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=1) as bundle:
        for sample in manifest["samples"]:
            path, _ = files[sample["sample_id"]]
            bundle.write(path, arcname=path.name)
        if reference is not None:
            bundle.write(reference, arcname=manifest["reference"]["file"])
        bundle.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
    output.hardlink_to(archive)


def _check_writer(backend, writer, elastic_mode):
    """Validate the writer selection before opening or reconstructing a dataset."""
    if backend not in ("njoy", "ncrystal") or writer not in ("native", "one_pass"):
        raise ValueError("Choose a supported backend and sample writer.")
    if backend == "njoy" and (writer != "native" or elastic_mode is not None):
        raise ValueError("Use the native writer for NJOY, or select --backend ncrystal.")
    if elastic_mode is not None and elastic_mode not in ("mixed", "greater", "scaled"):
        raise ValueError("NCrystal elastic mode must be mixed, greater, or scaled.")


def _dataset_metadata(data, material, temperature, backend):
    """Check the schema, material, temperature and backend metadata."""
    attrs = data.root._v_attrs
    if attrs.schema_version != 6:
        raise ValueError(f"Unsupported HDF5 schema version: {attrs.schema_version}.")
    metadata = json.loads(attrs.metadata_json)
    if metadata["material"] != material:
        raise ValueError("The dataset material differs from the catalogue.")
    _validate_temperature(metadata, temperature)
    parameters_path = f"/reconstruction/{backend}/parameters_json"
    if parameters_path not in data:
        raise ValueError(f"The dataset has no {backend.upper()} reconstruction parameters.")
    return metadata, str(attrs.dataset_id)


def _bundle_manifest(material, dataset_id, dataset_sha256, metadata, temperature,
                     backend, sample_writer, runtime, seed, sample_ids, files,
                     ace_hash, base_endf_sha256, *, plan=None):
    """Construct the common local and hosted provenance manifest."""
    manifest = {
        "material": material,
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "reference_library": metadata["nuclear_data_library"],
        "engine_source": metadata.get("sources", {}).get(
            ".leapr" if backend == "njoy" else ".ncmat"
        ),
        "temperature_k": temperature,
        "engine": backend,
        "runtime": runtime,
        "selection_seed": seed,
        "samples": [
            {"sample_id": sample_id, "file": files[sample_id][0].name,
             "backend": backend, "writer": sample_writer, "role": "stochastic",
             "encoded_temperature_k": files[sample_id][1]}
            for sample_id in sample_ids
        ],
        "ace_validation": {"sample_id": sample_ids[0], "ace_sha256": ace_hash,
                           "base_endf_sha256": base_endf_sha256},
    }
    selection = selection_plan.manifest_entry(plan)
    if selection is not None:
        manifest["selection"] = selection
    return manifest


def generate_bundle(material, temperature, count, output, *, seed, base_endf, njoy_exec,
                    backend="njoy", sample_writer="native", elastic_mode=None, n_jobs=None,
                    statistical=False):
    """Publish a new ZIP only after all ENDF files and the ACE spot check pass."""
    _check_writer(backend, sample_writer, elastic_mode)
    if n_jobs is None:
        n_jobs = -1 if backend == "njoy" else 1
    if backend != "njoy" and n_jobs != 1:
        raise ValueError("Parallel execution is currently supported only for NJOY.")
    workers = parallel_tasks.worker_count(n_jobs, count)
    if n_jobs != 1:
        print(f"NJOY worker allocation: {workers}", flush=True)
    if sample_writer == "one_pass" and material != "graphite":
        raise ValueError("one_pass is qualified for the solid graphite dataset. Choose the native writer.")
    import tables

    if output.suffix.lower() != ".zip" or output.exists():
        raise ValueError("Output must be a new .zip file.")
    if not base_endf.is_file():
        raise ValueError(f"Base neutron ENDF file does not exist: {base_endf}.")
    dataset = _dataset_path(material)
    with TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        reference = None
        ace_results = []
        plan = None
        if statistical:
            with performance.measure("statistical_selection"):
                plan = selection_plan.build_statistical_plan(
                    material, temperature, count, seed, backend=backend, n_jobs=n_jobs,
                )
        with tables.open_file(dataset, mode="r") as data:
            with performance.measure("metadata_and_selection"):
                metadata, dataset_id = _dataset_metadata(data, material, temperature, backend)
                parameters_path = f"/reconstruction/{backend}/parameters_json"
                if plan is None:
                    sample_ids = _select_ids(count, metadata["n_samples"], seed)
                else:
                    selection_plan.validate_statistical_plan(plan, dataset_id, metadata["n_samples"])
                    sample_ids = plan["sample_ids"]
            if backend == "njoy":
                with performance.measure("generation_and_validation"):
                    if workers > 1:
                        files = _generate_endf(data, metadata, sample_ids, temperature, njoy_exec, work,
                                               n_jobs=n_jobs, ace_base=base_endf.resolve(), ace_results=ace_results)
                    else:
                        files = _generate_endf(data, metadata, sample_ids, temperature, njoy_exec, work, n_jobs=n_jobs)
            else:
                parameters = _read_json(data.get_node(parameters_path))
                spectrum = _read_reference(data, metadata)
                files, reference, records, writer_info = ncrystal_mf7.export_samples(
                    parameters, spectrum, _reconstruct(data, metadata, sample_ids, reference=spectrum),
                    sample_ids, temperature, work, sample_writer, elastic_mode or "mixed",
                )
        ace_id = sample_ids[0]
        ace_start = perf_counter()
        if ace_results:
            with performance.measure("ace_receipt_verification"):
                ace_hash = _accept_ace_receipt(ace_results[0], ace_id, files[ace_id][0], base_endf)
        else:
            with performance.measure("ace_conversion_and_hash"):
                ace_hash = _validate_ace(files[ace_id][0], base_endf, temperature, njoy_exec, work)
        ace_seconds = perf_counter() - ace_start
        with performance.measure("dataset_checksum"):
            dataset_sha256 = _sha256(dataset)
            if plan is not None and dataset_sha256 != plan["dataset_sha256"]:
                raise ValueError("The dataset changed after statistical selection.")
        with performance.measure("runtime_and_base_checksum"):
            runtime = _runtime_provenance(njoy_exec)
            base_sha256 = _sha256(base_endf)
            if ace_results and base_sha256 != ace_results[0]["base_endf_sha256"]:
                raise ValueError("Base ENDF changed after overlapping ACE conversion.")
        manifest = _bundle_manifest(
            material, dataset_id, dataset_sha256, metadata, temperature, backend,
            sample_writer, runtime, seed, sample_ids, files, ace_hash, base_sha256,
            plan=plan,
        )
        reference_path = None
        if reference is not None:
            reference_path, ref_record = reference
            manifest["reference"] = {**ref_record, "file": f"reference/{reference_path.name}"}
            manifest["ncrystal"] = {**writer_info, "complete": True}
            manifest["ace_validation"]["elapsed_seconds"] = ace_seconds
            for record in manifest["samples"]:
                record.update(records[record["sample_id"]])
        with performance.measure("zip_packaging"):
            _publish_zip(output, work / "samples.zip", files, manifest, reference=reference_path)


def main() -> None:
    """Run the local sample distribution pipeline with a mandatory ACE spot check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", help="Material ID in materials/manifest.json")
    parser.add_argument("temperature", type=float, help="ENDF calculation temperature in kelvin")
    parser.add_argument("count", type=int, help="Number of stochastic samples")
    parser.add_argument("output", type=Path, help="Path to a new ZIP file")
    parser.add_argument("--base-endf", type=Path, required=True, help="Base neutron ENDF for ACE")
    parser.add_argument("--njoy", default="njoy", help="NJOY executable name or path")
    parser.add_argument("--seed", type=int, help="Seed for sample selection")
    parser.add_argument("--n-jobs", type=int,
                        help="NJOY workers: -1 (default, TARA automatic), 1 (serial), or a positive count; NCrystal defaults to 1")
    parser.add_argument("--profile", type=Path, help="Write an opt-in JSON performance report to a new file (NJOY only)")
    parser.add_argument("--backend", choices=("njoy", "ncrystal"), default="njoy")
    parser.add_argument("--sample-writer", choices=("native", "one_pass"), default="native")
    parser.add_argument("--elastic-mode", choices=("mixed", "greater", "scaled"),
                        help="NCrystal elastic mode (default: mixed)")
    args = parser.parse_args()
    if args.n_jobs is None:
        args.n_jobs = -1 if args.backend == "njoy" else 1
    seed = secrets.randbits(64) if args.seed is None else args.seed

    def run():
        generate_bundle(
            args.material, args.temperature, args.count, args.output, seed=seed,
            base_endf=args.base_endf, njoy_exec=args.njoy,
            backend=args.backend, sample_writer=args.sample_writer, elastic_mode=args.elastic_mode,
            n_jobs=args.n_jobs, statistical=True,
        )

    try:
        if args.profile is None:
            run()
        else:
            if args.backend != "njoy":
                raise ValueError("Performance profiling currently supports NJOY only.")
            if args.profile.resolve() == args.output.resolve():
                raise ValueError("The profile and ZIP must be different files.")
            report = performance.Report(workers=parallel_tasks.worker_count(args.n_jobs, args.count),
                request={"material": args.material, "temperature_k": args.temperature,
                         "count": args.count, "seed": seed, "n_jobs": args.n_jobs})
            with args.profile.open("x", encoding="utf-8") as stream:
                try:
                    with report.capture():
                        run()
                    report.write(stream)
                except BaseException:
                    stream.close()
                    args.profile.unlink(missing_ok=True)
                    raise
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
