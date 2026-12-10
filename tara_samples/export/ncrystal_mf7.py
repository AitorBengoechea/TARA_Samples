"""Export solid MF7 tapes and gate the isolated one-pass NCrystal writer."""

import hashlib
import json
import math
import subprocess
import sys
from filecmp import cmp
from pathlib import Path
from time import perf_counter


NCRYSTAL_VERSION = "4.4.6"
PARSER_VERSION = "0.19.0"
WRITER_VERSION = 1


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


def _directory_span(lines):
    """Return the single contiguous MF1/MT451 data-record span."""
    indices = [index for index, line in enumerate(lines) if line[70:75] == " 1451"]
    if not indices or indices[-1] - indices[0] + 1 != len(indices):
        raise ValueError("Expected one contiguous MF1/MT451 directory.")
    return indices[0], indices[-1] + 1


def _write_once(self, endf_fn, *, force, outdir):
    """Use native formatting with one full-tape pass and an updated MF1 directory."""
    import endf_parserpy
    from NCrystal._ncmat2endf_impl import ncwrite_text

    if self._parser is not None:
        raise ValueError("one_pass requires a fresh NCrystal evaluation.")
    target = Path(outdir) / endf_fn
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force:
        raise FileExistsError(target)

    parser = endf_parserpy.EndfParserPy(explain_missing_variable=True, cache_dir=False)
    data = self._endf_dict
    lines = parser.write(data, zero_as_blank=True)
    endf_parserpy.update_directory(data, lines=lines, read_opts=parser.read_opts)
    directory = parser.write(data, include=[(1, 451)], zero_as_blank=True)
    start, stop = _directory_span(lines)
    first, last = _directory_span(directory)
    corrected = directory[first:last]
    # Populating the directory adds records. MF7 has its own record sequence.
    original_controls = [line[66:] for line in lines[start:stop]]
    if ([line[66:] for line in corrected[:stop - start]] != original_controls
            or directory[last] != lines[stop]
            or any(line[66:70] != lines[start][66:70] for line in corrected)):
        raise ValueError("Unexpected MF1 directory layout after updating record counts.")
    lines[start:stop] = corrected
    ncwrite_text(target, "\n".join(lines))


def _worker(options):
    """Install the private writer hook only inside this dedicated interpreter."""
    from NCrystal import _ncmat2endf_impl, ncmat2endf

    writer_runtime("one_pass")
    _ncmat2endf_impl.EndfFile.write = _write_once
    ncmat2endf.ncmat2endf(**options)


def _convert(options, *, writer):
    """Convert one prepared material and return its sole staged ENDF tape."""
    if writer == "native":
        from NCrystal import ncmat2endf

        ncmat2endf.ncmat2endf(**options)
    else:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())],
            input=json.dumps(options), capture_output=True, text=True, check=False,
        )
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"Isolated one_pass writer failed: {detail}")
    outputs = list(Path(options["outdir"]).glob("*.endf"))
    if len(outputs) != 1:
        raise ValueError(f"Expected one NCrystal ENDF tape, found {len(outputs)}.")
    return outputs[0]


def _validate_tape(path, requested):
    """Parse the complete ENDF tape and return its sole MF7/MT4 temperature."""
    import endf_parserpy

    parsed = endf_parserpy.EndfParserPy().parsefile(str(path))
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
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _export_sample(sample_id, temperature, elastic_mode, source, work, writer, *, control=False):
    """Convert one stable NCMAT input and require complete byte equality for the control."""
    started = perf_counter()
    options = dict(
        ncmat_cfg=f"{source};temp={temperature!r}K", material_name=f"sample_{sample_id:06d}",
        elastic_mode=elastic_mode, force=False, outdir=str(work / "candidate"), verbosity=0,
    )
    ncmat_sha256 = _digest(source)
    candidate = _convert(options, writer=writer)
    digest = _digest(candidate)
    comparison = None
    if control:
        native = _convert({**options, "outdir": str(work / "native")}, writer="native")
        native_digest = _digest(native)
        if digest != native_digest or not cmp(candidate, native, shallow=False):
            raise ValueError(f"Sample {sample_id} differs byte-for-byte from its native control.")
        comparison = {"sample_id": sample_id, "byte_identical": True,
                      "native_sha256": native_digest,
                      "one_pass_sha256": digest}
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

    def export_one(sample_id, spectrum, mode, control=False):
        """Prepare the sample once and give both writers the same NCMAT path."""
        stage = work / f"ncrystal-{sample_id}"
        stage.mkdir()
        source = stage / f"sample_{sample_id:06d}.ncmat"
        preparation_start = perf_counter()
        _prepare_ncmat(spectrum, parameters, sampled_section, source)
        preparation_seconds = perf_counter() - preparation_start
        candidate, record, comparison = _export_sample(
            sample_id, temperature, elastic_mode, source, stage, mode, control=control,
        )
        record["prepare_seconds"] = preparation_seconds
        target = work / source.with_suffix(".endf").name
        candidate.rename(target)
        return target, record, comparison

    ref_path, ref_record, _ = export_one(0, reference, "native")
    files, records, native_control = {}, {}, None
    for index, (expected, (sample_id, spectrum)) in enumerate(zip(sample_ids, spectra, strict=True)):
        if sample_id != expected:
            raise ValueError(f"Expected stored sample {expected}, reconstructed {sample_id}.")
        path, record, comparison = export_one(
            sample_id, spectrum, writer, control=writer == "one_pass" and index == 0,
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
    _worker(json.load(sys.stdin))


if __name__ == "__main__":
    main()
