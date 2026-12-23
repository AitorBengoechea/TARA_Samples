"""Export solid MF7 tapes and gate the isolated one-pass NCrystal writer."""

from time import perf_counter, process_time

_SCRIPT_STARTED = perf_counter()

import hashlib
import json
import math
import os
import subprocess
import sys
from filecmp import cmp
from pathlib import Path
from contextlib import ExitStack, nullcontext
from queue import Empty, Queue
from threading import Thread

# Preserve the isolated direct-script entry point and resolve project profiling.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tara_samples.execution import performance


NCRYSTAL_VERSION = "4.4.6"
PARSER_VERSION = "0.19.0"
WRITER_VERSION = 2


def resolve_workers(writer, requested, count):
    """Bound explicit NCrystal writers while reserving the concurrent ACE slot.

    Parameters
    ----------
    writer : str
        Native or experimental one-pass writer.
    requested : int
        Positive explicit writer count; the default is one.
    count : int
        Number of stochastic samples, including the first controlled sample.

    Returns
    -------
    int
        Maximum simultaneous writer processes after the first control.
    """
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        raise ValueError("NCrystal requires a positive explicit worker count.")
    if writer != "one_pass" and requested != 1:
        raise ValueError("Parallel NCrystal export requires the one_pass writer.")
    if requested == 1 or count <= 2:
        return 1
    from parallel_execution import get_n_cores

    return min(requested, count - 1, max(1, get_n_cores(reserve_cores=0) - 1))


def writer_runtime(writer):
    """Report the runtime versions and enforce the experimental compatibility pair."""
    import NCrystal
    import endf_parserpy

    versions = NCrystal.__version__, endf_parserpy.__version__
    if writer == "one_pass" and versions != (NCRYSTAL_VERSION, PARSER_VERSION):
        raise ValueError(
            f"one_pass requires NCrystal {NCRYSTAL_VERSION} and endf-parserpy {PARSER_VERSION}. "
            f"Found {versions[0]} and {versions[1]}. Select --sample-writer native."
        )
    return {"ncrystal_version": versions[0], "endf_parserpy_version": versions[1]}


def _write_once(self, endf_fn, *, force, outdir, serializer):
    """Write a fresh evaluation using the native-reference serializer."""
    if self._parser is not None:
        raise ValueError("one_pass requires a fresh NCrystal evaluation.")
    target = Path(outdir) / endf_fn
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force:
        raise FileExistsError(target)
    with performance.measure("compiled_render"):
        payload = serializer.render(self._endf_dict)
    with performance.measure("endf_file_write"):
        with target.open("wb" if force else "xb") as stream:
            stream.write(payload)


def _initialize_writer(payload):
    """Initialize the reference serializer and return a fresh-evaluation callable.

    Parameters
    ----------
    payload : dict
        Compact reference template.

    Returns
    -------
    callable
        One-request NCrystal conversion within the isolated interpreter.
    """
    with performance.measure("native_imports"):
        from NCrystal import _ncmat2endf_impl, ncmat2endf

        # Direct-script workers import the sibling module from their script directory.
        if __package__:
            from .reference_endf_writer import ReferenceTape, ReferenceWriter
        else:
            from reference_endf_writer import ReferenceTape, ReferenceWriter

    with performance.measure("worker_initialization"):
        writer_runtime("one_pass")
        reference = ReferenceTape.from_payload(payload)
        serializer = ReferenceWriter(reference)

    started = None

    def write(self, endf_fn, *, force, outdir):
        """Serialize the independently evaluated NCrystal dictionary."""
        report = performance.current()
        if report is not None:
            report.add("evaluation_before_writer", perf_counter() - started)
        with performance.measure("writer_inclusive"):
            _write_once(self, endf_fn, force=force, outdir=outdir, serializer=serializer)

    _ncmat2endf_impl.EndfFile.write = write

    def convert(options):
        """Create a new evaluation dictionary for every prepared NCMAT input."""
        nonlocal started
        with performance.measure("conversion_inclusive"):
            started = perf_counter() if performance.current() is not None else None
            ncmat2endf.ncmat2endf(**options)

    return convert


def _worker(request):
    """Retain the original single-request interface for standalone controls."""
    convert = _initialize_writer(request["reference"])
    convert(request["options"])


def _run_isolated(request, options):
    """Execute the original isolated writer and collect its optional sidecar."""
    report = performance.current()
    if report is not None:
        receipt = Path(options["outdir"]).parent / "writer_profile.json"
        request["profile_path"] = str(receipt)
        started = perf_counter()
    with performance.measure("ncrystal_isolated_subprocess"):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())],
            input=json.dumps(request), capture_output=True, text=True, check=False,
        )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"Isolated one_pass writer failed: {detail}")
    if report is not None:
        elapsed = perf_counter() - started
        data = json.loads(receipt.read_text())
        if data["schema_version"] != 1:
            raise ValueError("Unexpected isolated writer profiling schema.")
        for name, stage in data["stage_timings"].items():
            report.add("ncrystal_child_" + name, stage["wall_seconds"], stage["calls"])
        metrics = data["request"]
        # This residual includes interpreter launch, receipt transfer and process exit.
        report.add("ncrystal_child_launch_exit_and_receipt",
                   max(0.0, elapsed - metrics["script_elapsed_seconds"]))
        report.task("ncrystal_writer_child", {
            "pid": metrics["pid"], "wall_seconds": metrics["script_elapsed_seconds"],
            "process_cpu_seconds": metrics["process_cpu_seconds"],
            "child_cpu_seconds": None,
        })


class _PersistentWriter:
    """Own one isolated, serial writer process for one export batch.

    Parameters
    ----------
    reference : dict
        Compact native reference template, transferred once.
    timeout : float, optional
        Maximum seconds per protocol exchange, including blocked pipe I/O.
    limit_threads : bool, optional
        Limit numerical pools in explicitly parallel child interpreters only.
    """

    def __init__(self, reference, timeout=600.0, *, limit_threads=False):
        self.reference = reference
        self.timeout = timeout
        self.limit_threads = limit_threads
        self.process = None
        self.sequence = 0
        self.thread = None
        self.report = performance.current()

    def __enter__(self):
        """Start the isolated interpreter and require an initialization receipt."""
        try:
            with performance.measure("ncrystal_persistent_startup"):
                env = None
                if self.limit_threads:
                    env = {**os.environ, **dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                        "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"), "1")}
                self.process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--persistent"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, text=True, encoding="utf-8", env=env,
                )
                self._exchange("init", reference=self.reference, profile=self.report is not None)
        except BaseException:
            self._abort()
            raise
        return self

    def _exchange(self, command, *, record=True, **payload):
        """Send one framed request and return its matching completion receipt."""
        self.sequence += 1
        request = {"command": command, "request_id": self.sequence, **payload}
        result = Queue(maxsize=1)

        def exchange():
            """Perform pipe I/O outside the caller's bounded wait."""
            try:
                self.process.stdin.write(json.dumps(request) + "\n")
                self.process.stdin.flush()
                line = self.process.stdout.readline(1024 * 1024)
                if not line.endswith("\n"):
                    raise RuntimeError("Missing or oversized isolated writer receipt.")
                result.put(json.loads(line))
            except Exception as error:
                result.put(error)

        started = perf_counter()
        self.thread = Thread(target=exchange, daemon=True)
        self.thread.start()
        try:
            receipt = result.get(timeout=min(self.timeout, 5.0) if command == "close" else self.timeout)
        except Empty as error:
            raise RuntimeError(f"Persistent writer timed out during {command}.") from error
        self.thread.join()
        if isinstance(receipt, Exception):
            raise RuntimeError(f"Persistent writer failed during {command}: {receipt}") from receipt
        if not isinstance(receipt, dict) or receipt.get("request_id") != self.sequence:
            raise RuntimeError("Unexpected persistent writer receipt identity.")
        if receipt.get("status") != "ok":
            raise RuntimeError(f"Persistent writer failed during {command}: {receipt.get('error', 'invalid status')}")
        if receipt.get("pid") != self.process.pid:
            raise RuntimeError("Unexpected persistent writer process identity.")
        if record and self.report is not None and command != "close":
            self._record(receipt, command, perf_counter() - started)
        return receipt

    def _record(self, receipt, command, elapsed):
        """Merge child stage timings and distinguish startup from sample requests."""
        data = receipt["profile"]
        for name, stage in data["stages"].items():
            self.report.add("ncrystal_child_" + name, stage["wall_seconds"], stage["calls"])
        residual = max(0.0, elapsed - data["wall_seconds"])
        stage = "ncrystal_child_startup_receipt" if command == "init" else "ncrystal_child_request_receipt"
        self.report.add(stage, residual)
        if command == "convert":
            self.report.task("ncrystal_writer_child", {
                "pid": receipt["pid"], "wall_seconds": data["wall_seconds"],
                "process_cpu_seconds": data["cpu_seconds"], "child_cpu_seconds": None,
            })

    def convert(self, options):
        """Evaluate and write one fresh input, waiting for its completion."""
        with performance.measure("ncrystal_isolated_subprocess"):
            self._exchange("convert", options=options)

    def request(self, options):
        """Send one request from a scheduler thread without mutating the parent report."""
        started = perf_counter()
        receipt = self._exchange("convert", record=False, options=options)
        return receipt, perf_counter() - started

    def accept_request(self, result):
        """Merge the finished request's metrics only from the owning parent."""
        receipt, elapsed = result
        if self.report is not None:
            self.report.add("ncrystal_isolated_subprocess", elapsed)
            self.report.add("ncrystal_stochastic_conversion", elapsed)
            self._record(receipt, "convert", elapsed)

    def interrupt(self):
        """Stop a failed batch's interpreter to unblock request I/O before joining."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)

    def _abort(self):
        """Reap the process and close its communication handles on every path."""
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.thread is not None:
            self.thread.join(timeout=5)
        for stream in (self.process.stdin, self.process.stdout):
            try:
                stream.close()
            except OSError:
                # A broken pipe is already represented by the request failure.
                pass

    def __exit__(self, exc_type, exc, traceback):
        """Require orderly close on success; abort immediately on any failure."""
        try:
            if exc_type is None:
                with performance.measure("ncrystal_persistent_shutdown"):
                    self._exchange("close")
                    if self.process.wait(timeout=5) != 0:
                        raise RuntimeError("Persistent writer exited unsuccessfully.")
        finally:
            self._abort()


def _child_call(action, profile, startup=False):
    """Execute one action and return per-request, non-overlapping CPU/wall data."""
    if not profile:
        return action(), None
    report = performance.Report(workers=1, request={})
    started, cpu = perf_counter(), process_time()
    if startup:
        report.add("script_bootstrap", started - _SCRIPT_STARTED)
    with report.capture(sample_memory=False):
        result = action()
    return result, {"stages": report.stages,
                    "wall_seconds": perf_counter() - (_SCRIPT_STARTED if startup else started),
                    "cpu_seconds": process_time() if startup else process_time() - cpu}


def _serve_persistent(stream):
    """Serve exactly one initialized batch through a dedicated JSON channel."""
    convert = None
    profile = False
    sequence = 0
    for line in sys.stdin:
        request = json.loads(line)
        sequence += 1
        response = {"request_id": sequence, "pid": os.getpid(), "status": "ok"}
        try:
            if request["request_id"] != sequence:
                raise ValueError("Out-of-order writer request.")
            command = request["command"]
            if command == "init" and convert is None:
                profile = request["profile"]
                convert, metrics = _child_call(lambda: _initialize_writer(request["reference"]), profile, startup=True)
            elif command == "convert" and convert is not None:
                _, metrics = _child_call(lambda: convert(request["options"]), profile)
            elif command == "close" and convert is not None:
                stream.write(json.dumps(response) + "\n")
                stream.flush()
                return 0
            else:
                raise ValueError("Invalid persistent writer lifecycle request.")
            if profile:
                response["profile"] = metrics
        except Exception as error:
            response.update(status="error", error=f"{type(error).__name__}: {error}"[:8192])
        stream.write(json.dumps(response, allow_nan=False) + "\n")
        stream.flush()
        if response["status"] != "ok":
            return 1
    return 1


def _persistent_main():
    """Redirect native diagnostics away from the framed protocol pipe."""
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as stream:
        with open(os.devnull, "w") as quiet:
            os.dup2(quiet.fileno(), sys.stdout.fileno())
            os.dup2(quiet.fileno(), sys.stderr.fileno())
        return _serve_persistent(stream)


def _convert(options, *, writer, reference=None, worker=None, expected_component=None):
    """Return the sole monoatomic tape or the explicitly validated native component."""
    if expected_component is not None and writer != "native":
        raise ValueError("Selected solid components require native export.")
    if writer == "native":
        from NCrystal import ncmat2endf

        with performance.measure("ncrystal_native_conversion"):
            summary = ncmat2endf.ncmat2endf(**options)
        if expected_component is not None:
            from processing.backends.ncrystal_processor import select_solid_endf_component
            from processing.validators.endf_validator import EndfValidator

            path, za = select_solid_endf_component(
                summary, Path(options["outdir"]), options["ncmat_cfg"], expected_component)
            if not EndfValidator().validate_sab_tape(str(path), expected_za=za):
                raise ValueError(f"Invalid native MF7 tape for {expected_component}.")
            return path
    else:
        if reference is None:
            raise ValueError("one_pass requires a native reference template.")
        if worker is None:
            _run_isolated({"options": options, "reference": reference}, options)
        else:
            worker.convert(options)
    return _single_output(options)


def _single_output(options):
    """Return the sole generated tape after a successful writer receipt."""
    outputs = list(Path(options["outdir"]).glob("*.endf"))
    if len(outputs) != 1:
        raise ValueError(f"Expected one NCrystal ENDF tape, found {len(outputs)}.")
    return outputs[0]


def _make_tape_parser():
    """Construct the shared TARA full-tape parser.

    Returns
    -------
    EndfParserCpp or EndfParserPy
        TARA's strict parser, or the original Python parser on older TARA
        revisions which do not expose the shared factory.
    """
    from importlib import import_module

    validator = import_module("processing.validators.endf_validator")
    factory = getattr(validator, "make_endf_parser", None)
    if factory is None:
        from endf_parserpy import EndfParserPy
        return EndfParserPy()
    return factory()


def _validate_tape(path, requested):
    """Validate the complete tape and return its sole MF7/MT4 temperature.

    Parameters
    ----------
    path : pathlib.Path
        Staged ENDF tape, read without modification.
    requested : float
        Requested temperature in kelvin.

    Returns
    -------
    float
        Encoded temperature in kelvin, within the existing absolute tolerance.

    Raises
    ------
    ValueError
        If the required section or sole requested temperature is missing.
        Parser failures propagate without trying another parser.
    """
    with performance.measure("ncrystal_full_tape_validation"):
        parsed = _make_tape_parser().parsefile(str(path))
    try:
        inelastic = parsed[7][4]
        encoded = float(inelastic["T0"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path.name}: missing a readable MF7/MT4 temperature.") from error
    if inelastic.get("T") or not math.isclose(encoded, requested, rel_tol=0, abs_tol=1e-4):
        raise ValueError(f"{path.name}: expected a single MF7 evaluation at {requested} K.")
    return encoded


def selected_component(parameters):
    """Return the explicitly selected H/C principal atom of a supported compound."""
    if parameters["liquid"]:
        raise ValueError("NCrystal export currently requires a solid VDOS dataset.")
    atom = parameters["atom_label"]
    fractions = parameters["fractions"]
    if set(fractions) == {atom}:
        return None
    if len(fractions) < 2 or atom not in ("H", "C") or atom not in fractions:
        raise ValueError("Native polyatomic export requires a selected H or C component.")
    return atom


def _template(parameters, *, allow_polyatomic=False):
    """Check that the stored NCMAT structure contains one supported solid VDOS."""
    if allow_polyatomic:
        selected_component(parameters)
    elif parameters["liquid"] or set(parameters["fractions"]) != {parameters["atom_label"]}:
        raise ValueError("NCrystal export currently requires a monoatomic solid VDOS dataset.")
    sections = parameters["sections"]
    marked = [section for section in sections if section["sampled_vdos"]]
    if len(marked) != 1 or marked[0]["tag"] != "DYNINFO":
        raise ValueError("Expected one sampled NCMAT DYNINFO section.")
    if ["element", parameters["atom_label"]] not in marked[0]["records"]:
        raise ValueError("The sampled NCMAT element does not match the stored atom label.")
    if any(row[0] in ("vdos_egrid", "vdos_density") for row in marked[0]["records"] if row):
        raise ValueError("The sampled NCMAT section already contains a VDOS.")
    return marked[0]


def _prepare_ncmat(spectrum, parameters, sampled_section, target):
    """Insert TARA's prepared grid in eV and VDOS in inverse eV."""
    from NCrystal.ncmat import formatVectorForNCMAT
    from processing.backends.ncrystal_processor import prepare_ncrystal_vdos
    # Keep the isolated writer's direct-script entry point independent of package imports.
    from .._shared.format_records import ncmat_section_lines

    energy, density = prepare_ncrystal_vdos(spectrum)
    lines = [f"NCMAT v{parameters['version']}"]
    if parameters["material_config"]:
        lines.append("# NCRYSTALMATCFG[" + ";".join(parameters["material_config"]) + "]")
    for section in parameters["sections"]:
        lines.extend(ncmat_section_lines(section))
        if section is sampled_section:
            lines.append(formatVectorForNCMAT("vdos_egrid", energy))
            lines.append(formatVectorForNCMAT("vdos_density", density))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _digest(path):
    """Hash a staged artifact in bounded memory."""
    with performance.measure("ncrystal_artifact_hashes"):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()


def _conversion_options(sample_id, temperature, elastic_mode, source, work):
    """Build the unchanged native options for one prepared spectrum."""
    return dict(ncmat_cfg=f"{source};temp={temperature!r}K", material_name=f"sample_{sample_id:06d}",
                elastic_mode=elastic_mode, force=False, outdir=str(work / "candidate"), verbosity=0)


def _validated_record(sample_id, temperature, source, candidate, writer, ncmat_sha256, digest, started):
    """Fully validate the written tape and bind it to the original prepared input."""
    with performance.measure("ncrystal_validation_inclusive"):
        encoded = _validate_tape(candidate, temperature)
    if _digest(source) != ncmat_sha256:
        raise ValueError(f"Prepared NCMAT for sample {sample_id} changed during conversion.")
    record = {
        "sample_id": sample_id,
        "role": "reference" if sample_id == 0 else "stochastic",
        "encoded_temperature_k": encoded,
        "backend": "ncrystal",
        "writer": writer,
        "ncmat_sha256": ncmat_sha256,
        "sha256": digest,
        "elapsed_seconds": perf_counter() - started,
    }
    return record


def _export_sample(sample_id, temperature, elastic_mode, source, work, writer, *,
                   control=False, reference=None, worker=None, expected_component=None):
    """Convert one stable NCMAT input and require complete byte equality for the control."""
    started = perf_counter()
    options = _conversion_options(sample_id, temperature, elastic_mode, source, work)
    ncmat_sha256 = _digest(source)
    with performance.measure("ncrystal_reference_conversion" if sample_id == 0 else "ncrystal_stochastic_conversion"):
        component_options = {} if expected_component is None else {"expected_component": expected_component}
        candidate = _convert(options, writer=writer, reference=reference, worker=worker, **component_options)
    digest = _digest(candidate)
    comparison = None
    if control:
        with performance.measure("ncrystal_first_native_control"):
            native = _convert({**options, "outdir": str(work / "native")}, writer="native")
            native_digest = _digest(native)
            if digest != native_digest or not cmp(candidate, native, shallow=False):
                raise ValueError(f"Sample {sample_id} differs byte-for-byte from its native control.")
            comparison = {"sample_id": sample_id, "byte_identical": True,
                          "native_sha256": native_digest,
                          "one_pass_sha256": digest}
    record = _validated_record(sample_id, temperature, source, candidate, writer,
                               ncmat_sha256, digest, started)
    if expected_component is not None:
        record["selected_component"] = expected_component
    return candidate, record, comparison


def _dispatch_writer_requests(writers, jobs, accept):
    """Run at most one pending conversion per initialized writer.

    Parameters
    ----------
    writers : sequence of _PersistentWriter
        Dedicated interpreters initialized after the native control passes.
    jobs : iterable of dict
        Parent-prepared immutable request descriptions, in sample order.
    accept : callable
        Parent-only callback for validating and staging each completed tape.
    """
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    jobs = iter(jobs)
    pending = {}
    with ThreadPoolExecutor(max_workers=len(writers)) as executor:
        def submit(writer):
            """Admit one prepared sample into the newly available slot."""
            job = next(jobs, None)
            if job is not None:
                pending[executor.submit(writer.request, job["options"])] = (writer, job)

        try:
            for writer in writers:
                submit(writer)
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                completed = [(pending.pop(future), future.result()) for future in done]
                # Resolve every completed failure before submitting fresh work.
                for (writer, job), receipt in completed:
                    accept(writer, job, receipt)
                for (writer, _), _receipt in completed:
                    submit(writer)
        except BaseException:
            for future in pending:
                future.cancel()
            # Break blocked pipe reads before the executor joins its threads.
            for writer in writers:
                writer.interrupt()
            raise



def export_samples(parameters, reference, spectra, sample_ids, temperature, work, writer, elastic_mode, *, on_sample=None, workers=1):
    """Stage the native reference and ordered, fully validated stochastic tapes.

    Parameters
    ----------
    on_sample : callable, optional
        Parent-side callback accepting a stochastic sample ID and final staged
        path, called only after native comparison (when required), validation,
        artifact checks and rename. Never invoked for the reference.
    workers : int, optional
        Effective writer process count, with one preserving serial execution.
    """
    if workers < 1 or (workers > 1 and writer != "one_pass"):
        raise ValueError("Invalid NCrystal writer allocation.")
    sample_ids = tuple(sample_ids)
    component = selected_component(parameters)
    if component is not None and (writer != "native" or elastic_mode != "mixed"):
        raise ValueError("Selected solid components require native mixed-elastic export.")
    runtime = writer_runtime(writer)
    sampled_section = _template(parameters, allow_polyatomic=True) if component else _template(parameters)
    work = work.resolve()
    if ";" in str(work):
        raise ValueError("NCrystal workspace paths must not contain semicolons.")

    def prepare(sample_id, spectrum):
        """Prepare a unique immutable input path in the owning parent."""
        stage = work / f"ncrystal-{sample_id}"
        stage.mkdir()
        source = stage / f"sample_{sample_id:06d}.ncmat"
        preparation_start = perf_counter()
        with performance.measure("ncrystal_ncmat_preparation"):
            _prepare_ncmat(spectrum, parameters, sampled_section, source)
        return stage, source, perf_counter() - preparation_start

    def export_one(sample_id, spectrum, mode, control=False, template=None, worker=None):
        """Prepare the sample once and give both writers the same NCMAT path."""
        stage, source, preparation_seconds = prepare(sample_id, spectrum)
        candidate, record, comparison = _export_sample(
            sample_id, temperature, elastic_mode, source, stage, mode,
            control=control, reference=template, worker=worker,
            **({"expected_component": component} if component else {}),
        )
        record["prepare_seconds"] = preparation_seconds
        target = work / source.with_suffix(".endf").name
        if component:
            target.hardlink_to(candidate)
            candidate.unlink()
        else:
            candidate.rename(target)
        return target, record, comparison

    ref_path, ref_record, _ = export_one(0, reference, "native")
    template = None
    if writer == "one_pass":
        from .reference_endf_writer import ReferenceTape

        # Extract once in the parent; send only the compact template to each worker.
        with performance.measure("ncrystal_reference_template"):
            template = ReferenceTape.from_file(ref_path).to_payload()
    files, records, native_control = {}, {}, None
    def record_result(sample_id, path, record, comparison=None):
        """Retain sample identity and notify the parent-side acceptance callback."""
        nonlocal native_control
        if sample_id in files:
            raise ValueError(f"Duplicate generated sample ID {sample_id}.")
        files[sample_id] = (path, record["encoded_temperature_k"])
        records[sample_id] = record
        if comparison is not None:
            native_control = comparison
        if on_sample is not None:
            on_sample(sample_id, path)

    def checked_pairs():
        """Reconstruct in original sample order and reject missing or unexpected IDs."""
        for expected, (sample_id, spectrum) in zip(sample_ids, spectra, strict=True):
            if sample_id != expected:
                raise ValueError(f"Expected stored sample {expected}, reconstructed {sample_id}.")
            yield sample_id, spectrum

    def jobs(pairs):
        """Prepare no more than the scheduler's available writer slots."""
        for sample_id, spectrum in pairs:
            stage, source, preparation = prepare(sample_id, spectrum)
            started = perf_counter()
            yield dict(sample_id=sample_id, source=source, preparation=preparation, started=started,
                       options=_conversion_options(sample_id, temperature, elastic_mode, source, stage),
                       ncmat_sha256=_digest(source))

    def accept(writer_process, job, receipt):
        """Validate and stage a completed concurrent conversion in the parent."""
        writer_process.accept_request(receipt)
        sample_id, source = job["sample_id"], job["source"]
        candidate = _single_output(job["options"])
        digest = _digest(candidate)
        record = _validated_record(sample_id, temperature, source, candidate, writer,
                                   job["ncmat_sha256"], digest, job["started"])
        record["prepare_seconds"] = job["preparation"]
        target = work / source.with_suffix(".endf").name
        candidate.rename(target)
        record_result(sample_id, target, record)

    spectra = performance.timed_iter("ncrystal_spectrum_reconstruction", spectra)
    pairs = checked_pairs()
    session = _PersistentWriter(template, limit_threads=workers > 1) if writer == "one_pass" else nullcontext()
    with session as worker:
        for index, (sample_id, spectrum) in enumerate(pairs):
            path, record, comparison = export_one(
                sample_id, spectrum, writer, control=writer == "one_pass" and index == 0,
                template=template, worker=worker,
            )
            record_result(sample_id, path, record, comparison)
            if workers > 1:
                # Only the first accepted sample can unlock additional interpreters.
                if comparison is None or not comparison["byte_identical"]:
                    raise ValueError("Parallel export requires the accepted native control.")
                with performance.measure("ncrystal_parallel_sample_pipeline"), ExitStack() as stack:
                    writers = [worker] + [stack.enter_context(_PersistentWriter(template, limit_threads=True))
                                          for _ in range(workers - 1)]
                    _dispatch_writer_requests(writers, jobs(pairs), accept)
                break
    if set(files) != set(sample_ids):
        raise ValueError("One or more selected NCrystal samples were not generated and validated.")
    files = {sample_id: files[sample_id] for sample_id in sample_ids}
    records = {sample_id: records[sample_id] for sample_id in sample_ids}
    if writer_runtime(writer) != runtime:
        raise ValueError("NCrystal writer runtime changed during execution.")
    return files, (ref_path, ref_record), records, {
        **runtime,
        "elastic_mode": elastic_mode,
        "sample_writer": writer,
        "writer_version": WRITER_VERSION if writer == "one_pass" else None,
        "same_sample_control": native_control,
    }


def main():
    """Read the isolated writer request from standard input."""
    request = json.load(sys.stdin)
    if "profile_path" not in request:
        _worker(request)
        return
    report = performance.Report(workers=1, request={"pid": os.getpid()})
    report.add("script_bootstrap", perf_counter() - _SCRIPT_STARTED)
    # The parent already samples the complete process tree.
    with report.capture(sample_memory=False):
        _worker(request)
    report.request["script_elapsed_seconds"] = perf_counter() - _SCRIPT_STARTED
    report.request["process_cpu_seconds"] = process_time()
    with Path(request["profile_path"]).open("x", encoding="utf-8") as stream:
        report.write(stream)


if __name__ == "__main__":
    if sys.argv[1:] == ["--persistent"]:
        raise SystemExit(_persistent_main())
    main()
