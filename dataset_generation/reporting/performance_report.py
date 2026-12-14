"""Write run-local computational reports outside the scientific datasets."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from io import StringIO
import os
from pathlib import Path
import platform
from dataset_generation.common.identifiers import MATERIAL_COMPONENT
import sys
import tempfile

from dataset_generation import __version__
from dataset_generation.reporting.performance import MaterialPerformance, RunPerformance


def _environment(run: RunPerformance) -> dict:
    cpu = platform.processor() or platform.machine()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as info:
                for line in info:
                    if line.startswith("model name") and ":" in line:
                        cpu = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    threads = None
    # Do not import Numba or initialize its thread pool solely for a report.
    if any("stream" in material.seconds for material in run.materials.values()):
        numba = sys.modules.get("numba")
        if numba is not None:
            try:
                threads = numba.get_num_threads()
            except Exception:
                pass
    return {
        "CPU": cpu,
        "Logical CPUs visible to process (affinity)": affinity,
        "Python version": run.software.get("python_version", platform.python_version()),
        "Generator version": run.software.get("generator_version", __version__),
        "Generator commit": run.software.get("generator_commit"),
        "TARA version": run.software.get("tara_version"),
        "Numba threads (active at report time)": threads,
        "NUMBA_NUM_THREADS environment": os.environ.get("NUMBA_NUM_THREADS"),
        "Slurm job ID": os.environ.get("SLURM_JOB_ID"),
    }


def _value(value, *, digits=6) -> str:
    if value is None:
        return "not available"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _ratio(n, d):
    return n / d if n is not None and d is not None and d > 0 else None


def _material_status(material: MaterialPerformance) -> str:
    if material.error or material.failed_calls or material.acceptance_failures:
        return "FAILED"
    if material.acceptance_checks_attempted is not None:
        if (material.acceptance_checks_attempted > 0
                and material.acceptance_checks_passed == material.acceptance_checks_attempted):
            return "ACCEPTANCE PASSED"
        return "ACCEPTANCE FAILED"
    if "generation_total" in material.seconds:
        return "GENERATION COMPLETED; ACCEPTANCE NOT RECORDED"
    return "GENERATION NOT STARTED"


def format_material_report(name: str, material: MaterialPerformance, run: RunPerformance,
                           environment: dict, finished_at: str) -> str:
    """Render a snapshot; never inspect a previously published HDF5 file."""
    lines = ["Dataset production performance report", f"Material: {name}",
             f"Run started (UTC): {run.started_at}", f"Report generated (UTC): {finished_at}",
             f"Dataset ID (current staging attempt): {_value(material.dataset_id)}",
             f"Material status: {_material_status(material)}",
             f"Run status: {'PUBLISHED' if run.published else 'PUBLICATION NOT CONFIRMED'}",
             f"Run error: {_value(run.error)}", f"Material error: {_value(material.error)}",
             "", "EXECUTION ENVIRONMENT"]
    lines.extend(f"{key}: {_value(value)}" for key, value in environment.items())
    lines.extend(["", "SAMPLING AND ACCEPTANCE"])
    statistics = {
        "Sampling method": material.sampling_method,
        "Batch size": material.batch_size,
        "Candidate cases": material.candidate_cases,
        "Stored cases": material.stored_cases,
        "Requested candidates": material.requested_candidates,
        "Evaluated candidates": material.evaluated_candidates,
        "Accepted by duplicate index": material.accepted_candidates,
        "Rejected duplicates": material.rejected_duplicates,
        "Duplicate rejection (%)": (100 * material.rejected_duplicates / material.evaluated_candidates
                                     if material.evaluated_candidates else None),
        "ENDF checks attempted": material.acceptance_checks_attempted,
        "ENDF checks passed": material.acceptance_checks_passed,
        "Acceptance failures": material.acceptance_failures,
    }
    lines.extend(f"{key}: {_value(value)}" for key, value in statistics.items())
    lines.extend(["", "MATERIAL TIMINGS (wall-clock seconds)",
                  "Stage durations are inclusive; parent and child stages must not be summed.",
                  "stream includes callback; thermodynamics_with_preparation includes spectrum preparation.",
                  "hdf5_multiplier_write measures multiplier compression/writing, not all HDF5 I/O.",
                  "Stage | seconds | calls | failed calls"])
    for key in sorted(material.seconds):
        lines.append(f"{key} | {material.seconds[key]:.6f} | {material.calls[key]} | "
                     f"{material.failed_calls.get(key, 0)}")
    material_total = sum(material.seconds.get(key, 0.0) for key in
                         ("configuration", "reference_preflight", "generation_total", "acceptance"))
    lines.extend([f"Stochastic sampling excluding callback (s): {_value(material.sampling_seconds)}",
                  f"Measured material work (s, excluding shared run stages): {material_total:.6f}",
                  "", "THROUGHPUT, MEMORY AND STORAGE"])
    resources = {
        "Evaluated candidates / generation second": _ratio(material.evaluated_candidates,
                                                              material.seconds.get("generation_total")),
        "Accepted candidates / generation second": _ratio(material.accepted_candidates,
                                                             material.seconds.get("generation_total")),
        "Peak Python process RSS (MiB, cumulative high-water mark, excludes child processes)":
            material.process_peak_rss_mib,
        "Completed staged HDF5 size (bytes)": material.staged_hdf5_bytes,
        "Completed staged HDF5 size (MiB)": (material.staged_hdf5_bytes / 2**20
                                             if material.staged_hdf5_bytes is not None else None),
        "HDF5 bytes per accepted stochastic sample (includes fixed metadata)":
            _ratio(material.staged_hdf5_bytes, material.accepted_candidates),
    }
    lines.extend(f"{key}: {_value(value)}" for key, value in resources.items())
    lines.extend(["", "SHARED RUN TIMINGS (wall-clock seconds; repeated in every material report)",
                  "Stage | seconds | calls | failed calls"])
    for key in sorted(run.seconds):
        lines.append(f"{key} | {run.seconds[key]:.6f} | {run.calls[key]} | {run.failed_calls.get(key, 0)}")
    lines.append("Run timing excludes writing performance reports. No Numba warm-up is subtracted.")
    return "\n".join(lines) + "\n"


# Stable column order; missing measurements are empty cells, not zero durations.
_MATERIAL_STAGES = (
    "configuration", "reference_preflight", "reference_preparation",
    "reconstruction_parameters", "reference_characterization",
    "reference_characterization_write", "case_preparation", "generation_total",
    "storage_workflow", "stream", "callback", "reference_thermodynamic_index",
    "thermodynamics_with_preparation", "duplicate_index", "hdf5_multiplier_write",
    "ensemble_thermodynamics", "ensemble_property_store", "ensemble_statistics",
    "ensemble_histograms", "ensemble_characterization_write",
    "ensemble_vdos_accumulator", "ensemble_vdos_statistics", "ensemble_vdos_write",
    "acceptance", "endf_generation_njoy", "endf_generation_ncrystal",
    "endf_check_njoy", "endf_check_ncrystal",
)


def format_summary(run: RunPerformance, environment: dict, finished_at: str) -> str:
    """One row per selected material in this run, including failed attempts.

    Shared run timings repeat on each row and must not be summed. Material
    stage times are inclusive, just as in the individual text reports.
    """
    columns = (
        "material", "dataset_id", "run_started_utc", "report_generated_utc",
        "material_status", "run_status", "material_error", "run_error",
        "cpu", "cpu_affinity_count", "python_version", "generator_version",
        "generator_commit", "tara_version", "numba_threads_at_report_time", "slurm_job_id",
        "sampling_method", "batch_size", "candidate_cases", "stored_cases",
        "requested_candidates", "evaluated_candidates", "accepted_candidates",
        "rejected_duplicates", "rejection_pct", "endf_checks_attempted",
        "endf_checks_passed", "acceptance_failures", "sampling_seconds",
        *(stage + "_seconds" for stage in _MATERIAL_STAGES),
        "measured_material_work_seconds", "evaluated_per_generation_second",
        "accepted_per_generation_second", "process_peak_rss_mib_cumulative",
        "staged_hdf5_bytes", "staged_hdf5_mib", "hdf5_bytes_per_accepted_sample",
        "shared_run_total_seconds", "shared_acceptance_all_seconds", "shared_publication_seconds",
    )
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for name, material in run.materials.items():
        row = {
            "material": name, "dataset_id": material.dataset_id,
            "run_started_utc": run.started_at, "report_generated_utc": finished_at,
            "material_status": _material_status(material),
            "run_status": "PUBLISHED" if run.published else "PUBLICATION NOT CONFIRMED",
            "material_error": material.error, "run_error": run.error,
            "cpu": environment.get("CPU"),
            "cpu_affinity_count": environment.get("Logical CPUs visible to process (affinity)"),
            "python_version": environment.get("Python version"),
            "generator_version": environment.get("Generator version"),
            "generator_commit": environment.get("Generator commit"),
            "tara_version": environment.get("TARA version"),
            "numba_threads_at_report_time": environment.get("Numba threads (active at report time)"),
            "slurm_job_id": environment.get("Slurm job ID"),
            "sampling_method": material.sampling_method, "batch_size": material.batch_size,
            "candidate_cases": material.candidate_cases, "stored_cases": material.stored_cases,
            "requested_candidates": material.requested_candidates,
            "evaluated_candidates": material.evaluated_candidates,
            "accepted_candidates": material.accepted_candidates,
            "rejected_duplicates": material.rejected_duplicates,
            "rejection_pct": _ratio(100 * material.rejected_duplicates, material.evaluated_candidates),
            "endf_checks_attempted": material.acceptance_checks_attempted,
            "endf_checks_passed": material.acceptance_checks_passed,
            "acceptance_failures": material.acceptance_failures,
            "sampling_seconds": material.sampling_seconds,
            "measured_material_work_seconds": sum(material.seconds.get(stage, 0.0) for stage in
                ("configuration", "reference_preflight", "generation_total", "acceptance")),
            "evaluated_per_generation_second": _ratio(material.evaluated_candidates,
                                                       material.seconds.get("generation_total")),
            "accepted_per_generation_second": _ratio(material.accepted_candidates,
                                                      material.seconds.get("generation_total")),
            "process_peak_rss_mib_cumulative": material.process_peak_rss_mib,
            "staged_hdf5_bytes": material.staged_hdf5_bytes,
            "staged_hdf5_mib": _ratio(material.staged_hdf5_bytes, 2**20),
            "hdf5_bytes_per_accepted_sample": _ratio(material.staged_hdf5_bytes, material.accepted_candidates),
            "shared_run_total_seconds": run.seconds.get("run_total"),
            "shared_acceptance_all_seconds": run.seconds.get("acceptance_all"),
            "shared_publication_seconds": run.seconds.get("publication"),
        }
        row.update({stage + "_seconds": material.seconds.get(stage) for stage in _MATERIAL_STAGES})
        writer.writerow({key: f"{value:.9f}" if isinstance(value, float) else value
                         for key, value in row.items()})
    return output.getvalue()


def _atomic_write(path: Path, text: str) -> None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Expected a regular performance report: {path}")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".performance-", delete=False) as report:
            temp = Path(report.name)
            report.write(text)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_material_reports(directory: Path, run: RunPerformance) -> None:
    """Best-effort reporting and latest-run CSV, without masking scientific results."""
    if not run.production or not run.materials:
        return
    try:
        if directory.is_symlink():
            raise ValueError(f"Performance report directory must not be a symbolic link: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        environment = _environment(run)
        finished_at = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        print(f"WARNING: Cannot prepare performance reports: {error}", file=sys.stderr, flush=True)
        return
    for name, material in run.materials.items():
        try:
            if MATERIAL_COMPONENT.fullmatch(name) is None:
                raise ValueError(f"Invalid material report name: {name!r}")
            _atomic_write(directory / f"{name}.txt",
                          format_material_report(name, material, run, environment, finished_at))
        except Exception as error:
            print(f"WARNING: Cannot write performance report for {name}: {error}",
                  file=sys.stderr, flush=True)
    # Replace the summary of the previous run, rather than mixing measurements
    # from different runs. A failed text report does not prevent the CSV.
    try:
        _atomic_write(directory / "summary.csv", format_summary(run, environment, finished_at))
    except Exception as error:
        print(f"WARNING: Cannot write performance summary: {error}", file=sys.stderr, flush=True)
