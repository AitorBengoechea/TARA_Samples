"""Shared ENDF execution, validation and publication for direct and staged export."""

import json
import os
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from . import ncrystal_mf7, report, report_xs, portable_ensemble
from .._shared.format_records import LEAPR_CARD_FIELDS
from ..dataset import (
    ROOT, _sha256, _validate_temperature, _read_json, _ids_in_range,
    _read_reference, _reconstruct, _reconstruct_case, _dataset_path,
    _dataset_metadata,
)
from ..execution import parallel_tasks, performance
from ..selection import selection_plan
from ..selection.selection_plan import select_seeded_ids as _select_ids


def _leapr_template(parameters):
    """Map stored NJOY metadata to TARA's LEAPR input model."""
    import numpy as np
    from input_output.leapr.core import LeaprFile

    block = dict(parameters["temperature_block"])
    if block["nd"] or parameters.get("source_discrete_modes", {}).get("nd"):
        raise ValueError("The pipeline has been qualified for continuous LEAPR spectra only.")
    template = LeaprFile("<schema-6 NJOY metadata>")
    # The stored cards supply the grids and material parameters. TARA supplies the sample density.
    for key in LEAPR_CARD_FIELDS:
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

    def spectra():
        # Sample zero is stored separately from the stochastic case intervals.
        # Keep the original ordered positive IDs for sparse reconstruction.
        stochastic_ids = [sample_id for sample_id in sample_ids if sample_id != 0]
        if stochastic_ids:
            yield from _reconstruct(data, metadata, stochastic_ids)
        if 0 in expected:
            yield 0, _read_reference(data, metadata)

    for sample_id, spectrum in performance.timed_iter(
            "spectrum_reconstruction", spectra()):
        if sample_id in seen or sample_id not in expected:
            raise ValueError(f"Unexpected or duplicate reconstructed sample ID {sample_id}.")
        path = work / f"sample_{sample_id:06d}.endf"
        if sample_id == 0:
            # The reference is last in this iterator; do not change stochastic comments.
            template.footer_comments[1:3] = [
                "'NJOY LEAPR calculation from the stored reference spectrum'/\n",
                "'Unperturbed published reference, dataset sample ID 0'/\n",
            ]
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
    """Return the sole encoded temperature after full-tape and temperature checks.

    Parameters
    ----------
    validator : EndfValidator
        TARA validator returning the validated encoded temperature tuple.
    sample_id : int
        Original dataset sample identifier.
    path : pathlib.Path
        Staged ENDF tape, unchanged during validation.
    temperature : float
        Requested temperature in kelvin.

    Returns
    -------
    float
        The actual encoded temperature in kelvin, not the requested value.
    """
    if not validator.validate_sab_tape(str(path)):
        raise ValueError(f"Sample {sample_id} failed MF 7 / MT 4 validation.")
    # TARA has already read and validated this tuple; retain exact singleton unpacking.
    encoded, = validator.validate_tsl_temperature(str(path), temperature, sample_id=str(sample_id))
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
    """Bind ACE success to the exact input bytes and keep ACE outputs private."""
    endf_hash, base_hash = _sha256(path), _sha256(base_endf)
    with TemporaryDirectory(dir=work) as directory:
        ace_hash = _validate_ace(path, base_endf, temperature, njoy_exec, Path(directory))
    if (_sha256(path), _sha256(base_endf)) != (endf_hash, base_hash):
        raise ValueError("ACE inputs changed during conversion.")
    return {"sample_id": sample_id, "endf_sha256": endf_hash,
            "base_endf_sha256": base_hash, "ace_sha256": ace_hash}


def _can_overlap_ncrystal_ace(writer, count):
    """Allow one auxiliary native check only when at least two CPUs are allocated.

    Returns
    -------
    bool
        Whether a one-pass ensemble has work to overlap and CPU capacity.
    """
    if writer != "one_pass" or count < 2:
        return False
    from parallel_execution import get_n_cores

    return get_n_cores(reserve_cores=0) >= 2


class _EarlyAce:
    """Own one asynchronous ACE receipt for the first validated sample.

    Parameters
    ----------
    executor : concurrent.futures.ThreadPoolExecutor
        Single auxiliary executor, owned by the export workspace.
    sample_id : int
        Deterministic first stochastic sample ID.
    base_endf : pathlib.Path
        Resolved, immutable base evaluation path.
    temperature : float
        Requested processing temperature in kelvin.
    njoy_exec : str
        NJOY executable.
    work : pathlib.Path
        Export workspace kept alive until the future completes.
    """

    def __init__(self, executor, sample_id, base_endf, temperature, njoy_exec, work):
        self.executor = executor
        self.sample_id = sample_id
        self.args = (base_endf, temperature, njoy_exec, work)
        self.future = None

    def _run(self, path):
        """Return the existing hash-bound ACE receipt and full elapsed seconds."""
        started = perf_counter()
        receipt = _checked_ace(self.sample_id, path, *self.args)
        return receipt, perf_counter() - started

    def on_sample(self, sample_id, path):
        """Submit once after validation; surface completed failures promptly."""
        if self.future is None:
            if sample_id != self.sample_id:
                raise ValueError("Unexpected first sample for early ACE.")
            self.future = self.executor.submit(self._run, path)
        elif sample_id == self.sample_id:
            raise ValueError("Duplicate early ACE sample.")
        elif self.future.done():
            self.future.result()

    def finish(self):
        """Join the mandatory native check before publication; never retry it."""
        if self.future is None:
            raise ValueError("The early ACE check was not submitted.")
        with performance.measure("ncrystal_ace_wait"):
            receipt, seconds = self.future.result()
        profile = performance.current()
        if profile is not None:
            profile.add("ace_conversion_and_hash", seconds)
        return receipt, seconds


def _accept_ace_receipt(receipt, sample_id, path, base_endf):
    """Recheck ACE inputs at the acceptance gate, never rerun on mismatch."""
    if (receipt["sample_id"] != sample_id or receipt["endf_sha256"] != _sha256(path)
            or receipt["base_endf_sha256"] != _sha256(base_endf)):
        raise ValueError("ACE receipt does not match the final inputs.")
    return receipt["ace_sha256"]


def _runtime_provenance(njoy_exec):
    """Identify TARA and the NJOY binary used by the mandatory ACE check."""
    from processing.backends.njoy_executable import resolve_njoy_executable
    from .._shared.runtime_provenance import njoy_identity

    tara = distribution("tara")
    install = json.loads(tara.read_text("direct_url.json") or "{}")
    runtime = {
        "tara_version": tara.version,
        "tara_commit": (
            install.get("vcs_info", {}).get("commit_id") or os.environ.get("TARA_SAMPLES_TARA_COMMIT")
        ),
        **njoy_identity(resolve_njoy_executable(njoy_exec)),
    }
    if image := os.environ.get("TARA_SAMPLES_RUNTIME_IMAGE"):
        runtime["runtime_image"] = image
    return runtime


def _export_filename(index):
    """Relative path of a sequentially numbered ENDF archive member."""
    return f"samples/sample_{index}.endf"


def _publish_zip(output, archive, files, manifest, *, reference=None, characterization=None,
                 source_dataset=None, xs_summary=None):
    """Write a staged archive and publish it without replacing an existing ZIP."""
    records = [manifest["reference"], *manifest["samples"]]
    ids = [record["sample_id"] for record in records]
    if ids != sorted(set(ids)) or ids[0] != 0 or len(ids) < 2 or set(files) != set(ids):
        raise ValueError("Invalid or incomplete ENDF publication records.")
    if reference is not None and reference != files[0][0]:
        raise ValueError("Reference path does not match the validated ENDF file.")
    for index, record in enumerate(records):
        if (record["export_index"] != index or record["file"] != _export_filename(index)
                or record["role"] != ("reference" if index == 0 else "stochastic")
                or record["encoded_temperature_k"] != files[record["sample_id"]][1]):
            raise ValueError("Invalid sequential ENDF publication mapping.")
    ace = manifest["ace_validation"]
    if ace["sample_id"] != ids[1] or ace["export_index"] != 1:
        raise ValueError("ACE validation does not match the first stochastic evaluation.")
    ensemble_path = None
    if source_dataset is not None:
        ensemble_path = archive.with_name("ensemble.h5")
        selected_report = {}
        with performance.measure("portable_ensemble"):
            descriptor = portable_ensemble.write_ensemble(source_dataset, ensemble_path, manifest,
                                                           characterization=characterization,
                                                           report_out=selected_report)
        if selected_report:
            characterization = selected_report
        script = Path(__file__).with_name("export_ensemble")
        descriptor["export_script"] = {"file": "export_ensemble", "sha256": _sha256(script)}
        manifest = {**manifest, "ensemble": descriptor}
    if xs_summary is not None:
        report_xs.validate(manifest, xs_summary, files)
        from .ensemble_xs import endf_set_digest

        manifest = {**manifest, "xs_report": xs_summary["provenance"],
                    "xs_endf_set_sha256": endf_set_digest(ids, xs_summary["endf_sha256"])}
    with performance.measure("html_report"):
        html_report = report.render_report(manifest, characterization=characterization, xs_summary=xs_summary)
    with performance.measure("zip_write_and_publication"):
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=1) as bundle:
            bundle.writestr("report.html", html_report, compresslevel=9)
            bundle.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
            if ensemble_path is not None:
                bundle.write(ensemble_path, arcname="ensemble.h5")
                bundle.write(script, arcname="export_ensemble")
            for record in records:
                path, _ = files[record["sample_id"]]
                bundle.write(path, arcname=record["file"])
        output.hardlink_to(archive)


def _check_writer(backend, writer, elastic_mode):
    """Validate the writer selection before opening or reconstructing a dataset."""
    if backend not in ("njoy", "ncrystal") or writer not in ("native", "one_pass"):
        raise ValueError("Choose a supported backend and sample writer.")
    if backend == "njoy" and (writer != "native" or elastic_mode is not None):
        raise ValueError("Use the native writer for NJOY, or select --backend ncrystal.")
    if elastic_mode is not None and elastic_mode not in ("mixed", "greater", "scaled"):
        raise ValueError("NCrystal elastic mode must be mixed, greater, or scaled.")


def _bundle_manifest(material, dataset_id, dataset_sha256, metadata, temperature,
                     backend, sample_writer, runtime, seed, sample_ids, files,
                     ace_hash, base_endf_sha256, *, plan=None, base_endf_source=None):
    """Construct the common local and hosted provenance manifest."""
    manifest = {
        "material": material,
        "material_state": metadata["state"],
        "dataset_sample_count": metadata["n_samples"],
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "reference_library": metadata["nuclear_data_library"],
        "engine_source": metadata.get("sources", {}).get(
            ".leapr" if backend == "njoy" else ".ncmat"
        ),
        "temperature_k": temperature,
        "engine": backend,
        "engine_roles": {"endf_generation": backend, "ace_validation": "njoy"},
        "runtime": runtime,
        "selection_seed": seed,
        "reference": {"sample_id": 0, "export_index": 0, "file": _export_filename(0),
                      "backend": backend, "writer": "native", "role": "reference",
                      "encoded_temperature_k": files[0][1]},
        "samples": [
            {"sample_id": sample_id, "export_index": index, "file": _export_filename(index),
             "backend": backend, "writer": sample_writer, "role": "stochastic",
             "encoded_temperature_k": files[sample_id][1]}
            for index, sample_id in enumerate(sample_ids, start=1)
        ],
        "ace_validation": {"sample_id": sample_ids[0], "export_index": 1, "ace_sha256": ace_hash,
                           "base_endf_sha256": base_endf_sha256},
    }
    from .neutron_input import validate_ace_source

    validate_ace_source(metadata, base_endf_source, base_endf_sha256)
    if base_endf_source is not None:
        manifest["ace_validation"]["base_endf_source"] = base_endf_source
    selection = selection_plan.manifest_entry(plan)
    if selection is not None:
        manifest["selection"] = selection
    return manifest


def generate_bundle(material, temperature, count, output, *, seed, base_endf=None, njoy_exec,
                    backend="njoy", sample_writer="native", elastic_mode=None, n_jobs=None,
                    statistical=False, progress=None):
    """Publish a new ZIP only after all ENDF files and the ACE spot check pass."""
    from contextlib import ExitStack
    from . import neutron_input

    _check_writer(backend, sample_writer, elastic_mode)
    # The writer's default (one for NCrystal) is not an explicit XS worker request.
    xs_jobs = -1 if n_jobs is None else n_jobs
    if n_jobs is None:
        n_jobs = -1 if backend == "njoy" else 1
    selection_plan.validate_request_count(count)
    if backend == "ncrystal":
        workers = ncrystal_mf7.resolve_workers(sample_writer, n_jobs, count)
        if n_jobs != 1:
            print(f"NCrystal writer allocation: {workers}", flush=True)
    else:
        workers = parallel_tasks.worker_count(n_jobs, count + 1)
        if n_jobs != 1:
            print(f"NJOY worker allocation: {workers}", flush=True)
    if sample_writer == "one_pass" and material != "graphite":
        raise ValueError("one_pass is qualified for the solid graphite dataset. Choose the native writer.")
    import tables

    if output.suffix.lower() != ".zip" or output.exists():
        raise ValueError("Output must be a new .zip file.")
    dataset = _dataset_path(material)
    with TemporaryDirectory(dir=output.parent) as directory, ExitStack() as source_stack:
        work = Path(directory)
        reference = None
        component = None
        ace_results = []
        early_ace = None
        plan = None
        if progress is not None:
            progress("filter_dataset")
        if statistical:
            with performance.measure("statistical_selection"):
                plan = selection_plan.build_statistical_plan(
                    material, temperature, count, seed, backend=backend, n_jobs=1 if backend == "ncrystal" else n_jobs,
                )
        with performance.measure("dataset_checksum"):
            dataset_sha256 = _sha256(dataset)
            if plan is not None and dataset_sha256 != plan["dataset_sha256"]:
                raise ValueError("The dataset changed after statistical selection.")
        with tables.open_file(dataset, mode="r") as data:
            with performance.measure("metadata_and_selection"):
                metadata, dataset_id = _dataset_metadata(data, material, temperature, backend)
                parameters_path = f"/reconstruction/{backend}/parameters_json"
                if plan is None:
                    sample_ids = _select_ids(count, metadata["n_samples"], seed)
                else:
                    selection_plan.validate_statistical_plan(plan, dataset_id, metadata["n_samples"])
                    sample_ids = plan["sample_ids"]
            with performance.measure("neutron_input_acquisition"):
                resolved = source_stack.enter_context(neutron_input.resolve(metadata, base_endf, parent=work))
                base_endf = resolved.path
            with performance.measure("runtime_and_base_checksum"):
                runtime = _runtime_provenance(njoy_exec)
            if progress is not None:
                progress("generate_endf", 0)
            if backend == "njoy":
                # Preserve the first stochastic ID for early ACE. The reference
                # joins the same bounded generation/validation worker pool.
                export_ids = [*sample_ids, 0]
                with performance.measure("generation_and_validation"):
                    if workers > 1:
                        files = _generate_endf(data, metadata, export_ids, temperature, njoy_exec, work,
                                               n_jobs=n_jobs, ace_base=base_endf.resolve(), ace_results=ace_results)
                    else:
                        files = _generate_endf(data, metadata, export_ids, temperature, njoy_exec, work, n_jobs=n_jobs)
            else:
                with performance.measure("ncrystal_reference_reconstruction"):
                    parameters = _read_json(data.get_node(parameters_path))
                    spectrum = _read_reference(data, metadata)
                # Monoatomic graphite retains its original optimized route.
                component = ncrystal_mf7.selected_component(parameters)
                if component is not None and metadata["atom_label"] != component:
                    raise ValueError("Selected NCMAT component differs from dataset metadata.")
                callbacks = {"workers": workers} if workers > 1 else {}
                if progress is not None:
                    completed = []
                    def on_sample(sample_id, path):
                        completed.append(sample_id)
                        progress("generate_endf", 100 * len(completed) / len(sample_ids), "file_validation")
                    callbacks["on_sample"] = on_sample
                if _can_overlap_ncrystal_ace(sample_writer, count):
                    from concurrent.futures import ThreadPoolExecutor

                    executor = source_stack.enter_context(ThreadPoolExecutor(max_workers=1))
                    early_ace = _EarlyAce(executor, sample_ids[0], base_endf, temperature, njoy_exec, work)
                    callbacks["on_sample"] = early_ace.on_sample
                with performance.measure("generation_and_validation"):
                    files, reference, records, writer_info = ncrystal_mf7.export_samples(
                        parameters, spectrum, _reconstruct(data, metadata, sample_ids, reference=spectrum),
                        sample_ids, temperature, work, sample_writer, elastic_mode or "mixed", **callbacks,
                    )
                reference_path, ref_record = reference
                files[0] = (reference_path, ref_record["encoded_temperature_k"])
        if progress is not None:
            progress("validate_endf", None, "ace")
        if component is not None:
            from processing.core.config import AceGenerationConfig

            config = AceGenerationConfig.from_endf(
                base_endf_path=str(base_endf),
                tsl_endf_files={str(i): str(path) for i, (path, _) in files.items()},
                temperature=temperature, expected_component=component)
            if config.natom != 1:
                raise ValueError("Selected solid component must have one principal atom.")
        ace_id = sample_ids[0]
        ace_start = perf_counter()
        if early_ace is not None:
            ace_receipt, ace_seconds = early_ace.finish()
        elif ace_results:
            ace_receipt = ace_results[0]
            ace_seconds = perf_counter() - ace_start
        else:
            with performance.measure("ace_conversion_and_hash"):
                ace_receipt = _checked_ace(ace_id, files[ace_id][0], base_endf, temperature, njoy_exec, work)
            ace_seconds = perf_counter() - ace_start
        with performance.measure("dataset_checksum"):
            if _sha256(dataset) != dataset_sha256:
                raise ValueError("The dataset changed during export.")
        with performance.measure("runtime_and_base_checksum"):
            if _runtime_provenance(njoy_exec) != runtime:
                raise ValueError("Export and ACE runtimes changed during execution.")
        with performance.measure("ace_receipt_verification"):
            ace_hash = _accept_ace_receipt(ace_receipt, ace_id, files[ace_id][0], base_endf)
        manifest = _bundle_manifest(
            material, dataset_id, dataset_sha256, metadata, temperature, backend,
            sample_writer, runtime, seed, sample_ids, files, ace_hash, ace_receipt["base_endf_sha256"],
            plan=plan, base_endf_source=resolved.provenance,
        )
        reference_path = None
        if reference is not None:
            reference_path, ref_record = reference
            manifest["reference"].update(ref_record)
            manifest["ncrystal"] = {**writer_info, "complete": True}
            manifest["ace_validation"]["elapsed_seconds"] = ace_seconds
            for record in manifest["samples"]:
                record.update(records[record["sample_id"]])
        if component is not None:
            manifest.update(selected_component=component, xs_basis="selected_principal_atom")
        xs_summary = report_xs.calculate(manifest, files, base_endf, njoy_exec, work,
                                         n_jobs=xs_jobs, source_dataset=dataset)
        if progress is not None:
            progress("publish_results")
        with performance.measure("zip_packaging"):
            options = {"reference": reference_path, "source_dataset": dataset, "xs_summary": xs_summary}
            characterization = selection_plan.report_data(plan)
            if characterization is not None:
                options["characterization"] = characterization
            _publish_zip(output, work / "samples.zip", files, manifest, **options)
