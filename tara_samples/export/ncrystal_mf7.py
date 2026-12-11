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

# Preserve the isolated direct-script entry point and resolve project profiling.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tara_samples.execution import performance


NCRYSTAL_VERSION = "4.4.6"
PARSER_VERSION = "0.19.0"
WRITER_VERSION = 2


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


def _worker(request):
    """Install the compiler-backed hook inside this dedicated interpreter."""
    with performance.measure("native_imports"):
        from NCrystal import _ncmat2endf_impl, ncmat2endf

        # Direct-script workers import the sibling module from their script directory.
        if __package__:
            from .reference_endf_writer import ReferenceTape, ReferenceWriter
        else:
            from reference_endf_writer import ReferenceTape, ReferenceWriter

    with performance.measure("worker_initialization"):
        writer_runtime("one_pass")
        reference = ReferenceTape.from_payload(request["reference"])
        serializer = ReferenceWriter(reference)

    report = performance.current()
    started = None

    def write(self, endf_fn, *, force, outdir):
        """Serialize the independently evaluated NCrystal dictionary."""
        if report is not None:
            report.add("evaluation_before_writer", perf_counter() - started)
        with performance.measure("writer_inclusive"):
            _write_once(self, endf_fn, force=force, outdir=outdir, serializer=serializer)

    _ncmat2endf_impl.EndfFile.write = write
    with performance.measure("conversion_inclusive"):
        if report is not None:
            started = perf_counter()
        ncmat2endf.ncmat2endf(**request["options"])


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


def _convert(options, *, writer, reference=None):
    """Convert one prepared material and return its sole staged ENDF tape."""
    if writer == "native":
        from NCrystal import ncmat2endf

        with performance.measure("ncrystal_native_conversion"):
            ncmat2endf.ncmat2endf(**options)
    else:
        if reference is None:
            raise ValueError("one_pass requires a native reference template.")
        _run_isolated({"options": options, "reference": reference}, options)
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


def _template(parameters):
    """Check that the stored NCMAT structure contains one supported solid VDOS."""
    if parameters["liquid"] or set(parameters["fractions"]) != {parameters["atom_label"]}:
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


def _export_sample(sample_id, temperature, elastic_mode, source, work, writer, *,
                   control=False, reference=None):
    """Convert one stable NCMAT input and require complete byte equality for the control."""
    started = perf_counter()
    options = dict(
        ncmat_cfg=f"{source};temp={temperature!r}K", material_name=f"sample_{sample_id:06d}",
        elastic_mode=elastic_mode, force=False, outdir=str(work / "candidate"), verbosity=0,
    )
    ncmat_sha256 = _digest(source)
    with performance.measure("ncrystal_reference_conversion" if sample_id == 0 else "ncrystal_stochastic_conversion"):
        candidate = _convert(options, writer=writer, reference=reference)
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
    return candidate, record, comparison


def export_samples(parameters, reference, spectra, sample_ids, temperature, work, writer, elastic_mode):
    """Stage a native reference, then ordered stochastic tapes with a first-sample control."""
    runtime = writer_runtime(writer)
    sampled_section = _template(parameters)
    work = work.resolve()
    if ";" in str(work):
        raise ValueError("NCrystal workspace paths must not contain semicolons.")

    def export_one(sample_id, spectrum, mode, control=False, template=None):
        """Prepare the sample once and give both writers the same NCMAT path."""
        stage = work / f"ncrystal-{sample_id}"
        stage.mkdir()
        source = stage / f"sample_{sample_id:06d}.ncmat"
        preparation_start = perf_counter()
        with performance.measure("ncrystal_ncmat_preparation"):
            _prepare_ncmat(spectrum, parameters, sampled_section, source)
        preparation_seconds = perf_counter() - preparation_start
        candidate, record, comparison = _export_sample(
            sample_id, temperature, elastic_mode, source, stage, mode,
            control=control, reference=template,
        )
        record["prepare_seconds"] = preparation_seconds
        target = work / source.with_suffix(".endf").name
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
    spectra = performance.timed_iter("ncrystal_spectrum_reconstruction", spectra)
    for index, (expected, (sample_id, spectrum)) in enumerate(zip(sample_ids, spectra, strict=True)):
        if sample_id != expected:
            raise ValueError(f"Expected stored sample {expected}, reconstructed {sample_id}.")
        path, record, comparison = export_one(
            sample_id, spectrum, writer, control=writer == "one_pass" and index == 0,
            template=template,
        )
        files[sample_id] = (path, record["encoded_temperature_k"])
        records[sample_id] = record
        if comparison is not None:
            native_control = comparison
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
    main()
