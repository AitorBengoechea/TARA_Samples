"""Measure statistical selection and optional NJOY export on one computer."""

import argparse
from itertools import product
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.samples_tests.compare_endf_bundles import compare


ROOT = Path(__file__).resolve().parents[1]
FRESH_CACHE = "fresh_cache"
REUSED_CACHE = "reused_cache"
PROFILED = "profiled"


def _trials(configurations, repeats):
    """Schedule an unprofiled cold-cache run and repeated unprofiled runs.

    Parameters
    ----------
    configurations : list of tuple
        Requested worker count and selection batch size per configuration.
    repeats : int
        Number of repeated unprofiled runs per configuration.

    Yields
    ------
    tuple
        Configuration, run kind and repetition number. Each configuration
        receives a separate profiled run.
    """
    yield configurations[0], FRESH_CACHE, 1
    for configuration in configurations:
        for repeat in range(1, repeats + 1):
            yield configuration, REUSED_CACHE, repeat
        yield configuration, PROFILED, 1


def _run(command, log, environment):
    """Run a fresh child process and retain its combined output.

    Parameters
    ----------
    command : list of str
        Exact argument vector for the child process.
    log : pathlib.Path
        New path for combined standard output and error.
    environment : dict
        Child environment, including the benchmark's Numba cache directory.

    Returns
    -------
    float
        Command wall time in seconds, including process startup and shutdown.
    """
    print(f"Running {log.stem}", flush=True)
    with log.open("x", encoding="utf-8") as output:
        start = perf_counter()
        status = subprocess.run(command, cwd=ROOT, env=environment,
                                stdout=output, stderr=subprocess.STDOUT, check=False)
        elapsed = perf_counter() - start
    if status.returncode:
        raise RuntimeError(f"{log.stem} exited with status {status.returncode}. See {log}.")
    return elapsed


def _command(args, workload, workers, batch_size, archive):
    """Build the existing diagnostic or exporter command for one run."""
    request = [args.material, str(args.temperature)]
    options = ["--seed", str(args.seed), "--n-jobs", str(workers)]
    if workload == "selection":
        return [sys.executable, "-m", "tara_samples.selection.statistical_selection", *request,
                str(args.candidates), str(args.count), "--batch-size", str(batch_size), *options]
    return [sys.executable, "-m", "tara_samples.export.generate_sample_endf", *request,
            str(args.count), str(archive), "--base-endf", str(args.base_endf), "--njoy", args.njoy, *options]


def _scientific_match(workload, result, baseline):
    """Compare selected IDs and inliers or the validated archive contents."""
    if workload == "selection":
        return all(result[name] == baseline[name]
                   for name in ("selected_ids", "inlier_mask_sha256", "policy"))
    return compare(baseline, result)["exact_match"]


def _benchmark(args, workload, configurations):
    """Run one workload, keeping fresh-cache and profiled data separate.

    Parameters
    ----------
    args : argparse.Namespace
        Validated benchmark request.
    workload : str
        Either selection diagnostics or the NJOY export workflow.
    configurations : list of tuple
        Worker count and selection batch size combinations.

    Returns
    -------
    list of dict
        Run measurements and comparison results against the first run.
    """
    directory = args.output / workload
    directory.mkdir()
    environment = {**os.environ, "NUMBA_CACHE_DIR": str(directory / "numba-cache")}
    records = []
    baseline = None
    for (workers, batch_size), kind, repeat in _trials(configurations, args.repeats):
        name = f"workers_{workers}_batch_{batch_size}_{kind}_{repeat}"
        log = directory / f"{name}.log"
        archive = directory / f"{name}.zip"
        profile = directory / f"{name}.json"
        command = _command(args, workload, workers, batch_size, archive)
        if kind == PROFILED:
            command.extend(("--profile", str(profile)))
        elapsed = _run(command, log, environment)
        result = json.loads(log.read_text(encoding="utf-8").splitlines()[-1]) if workload == "selection" else archive
        if baseline is None:
            baseline = result
        record = {
            "workload": workload, "kind": kind, "repeat": repeat,
            "requested_workers": workers, "batch_size": batch_size,
            "command_seconds": elapsed, "log": str(log),
            "matches_reference": _scientific_match(workload, result, baseline),
        }
        if workload == "selection":
            record["selection"] = result
        else:
            record["archive"] = str(archive)
        if kind == PROFILED:
            record["profile"] = json.loads(profile.read_text(encoding="utf-8"))
        records.append(record)
    return records


def _warm_medians(records):
    """Summarize repeated unprofiled runs by workload and configuration."""
    groups = {}
    for run in records:
        if run["kind"] == REUSED_CACHE:
            key = (run["workload"], run["requested_workers"], run["batch_size"])
            groups.setdefault(key, []).append(run["command_seconds"])
    return [
        {"workload": workload, "requested_workers": workers, "batch_size": batch_size,
         "median_command_seconds": median(times), "repeats": len(times)}
        for (workload, workers, batch_size), times in groups.items()
    ]


def main():
    """Benchmark a published ensemble and optionally validate export parity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", help="Material ID in materials/manifest.json")
    parser.add_argument("temperature", type=float, help="Calculation temperature in kelvin")
    parser.add_argument("--candidates", type=int, default=100_000, help="Candidate count for the selection sweep")
    parser.add_argument("--count", type=int, default=10, help="Number of representative IDs or ENDF files")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, -1],
                        help="Requested worker counts, starting with the reference configuration")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[256, 512, 1024],
                        help="Batch sizes for selection diagnostics")
    parser.add_argument("--repeats", type=int, default=3, help="Unprofiled repetitions per configuration")
    parser.add_argument("--output", type=Path, required=True, help="New directory for logs and results")
    parser.add_argument("--base-endf", type=Path, help="Enable full-dataset NJOY export with this base evaluation")
    parser.add_argument("--njoy", default="njoy", help="NJOY executable name or path for the export runs")
    args = parser.parse_args()
    args.workers = list(dict.fromkeys(args.workers))
    args.batch_sizes = list(dict.fromkeys(args.batch_sizes))

    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("Temperature must be finite and positive.")
    if not 1 <= args.count <= args.candidates or args.repeats < 1 or args.seed < 0:
        parser.error("Provide valid candidate, output and repeat counts and a nonnegative seed.")
    if any(n != -1 and n < 1 for n in args.workers) or any(n < 1 for n in args.batch_sizes):
        parser.error("Use positive batch sizes and worker counts, or -1 for automatic workers.")
    if args.base_endf is not None:
        args.base_endf = args.base_endf.expanduser().resolve()
        if not args.base_endf.is_file():
            parser.error(f"Cannot find the base ENDF file {args.base_endf}.")
        njoy = Path(args.njoy).expanduser()
        if njoy.is_file():
            args.njoy = str(njoy.resolve())

    args.output = args.output.expanduser().resolve()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        records = _benchmark(args, "selection", list(product(args.workers, args.batch_sizes)))
        if args.base_endf is not None:
            records.extend(_benchmark(args, "endf", [(workers, None) for workers in args.workers]))
        summary = {
            "material": args.material, "temperature_k": args.temperature,
            "selection_candidates": args.candidates, "count": args.count, "seed": args.seed,
            "calibration": "selector default", "platform": platform.platform(),
            "python": sys.version, "processor": platform.processor(),
            "process_cpu_count": os.process_cpu_count(), "runs": records,
            "reused_cache_medians": _warm_medians(records),
            "all_outputs_match": all(run["matches_reference"] for run in records),
        }
        path = args.output / "summary.json"
        with path.open("x", encoding="utf-8") as output:
            json.dump(summary, output, indent=2, allow_nan=False)
            output.write("\n")
        if not summary["all_outputs_match"]:
            raise ValueError(f"Scientific outputs differ from their reference. See {path}.")
        print(f"Benchmark report written to {path}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
