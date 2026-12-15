"""Export selected published samples and validate one by ACE conversion."""

import argparse
import secrets
from pathlib import Path

from ..execution import parallel_tasks, performance
from . import ncrystal_mf7
from ..selection import selection_plan
from ..dataset import (
    ROOT, _sha256, _validate_temperature, _read_json, _ids_in_range,
    _read_reference, _reconstruct, _reconstruct_case, _dataset_path,
    _dataset_metadata,
)
# Keep the existing Python entry point and private compatibility imports.
# Implementation and worker functions belong to pipeline, not the CLI.
from .pipeline import (
    _select_ids, _leapr_template, _leapr_calls, _write_leapr,
    _execute_leapr_task, _generate_raw_endf, _validate_endf_file,
    _validate_endf_task, _validated_files, _sample_batch, _sample_batches,
    _generate_endf, _validate_ace, _checked_ace, _accept_ace_receipt,
    _runtime_provenance, _publish_zip, _check_writer, _bundle_manifest,
    generate_bundle,
)


def main() -> None:
    """Run the local sample distribution pipeline with a mandatory ACE spot check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", help="Material ID in materials/manifest.json")
    parser.add_argument("temperature", type=float, help="ENDF calculation temperature in kelvin")
    parser.add_argument("count", type=int, help="Number of stochastic samples (1–1000)")
    parser.add_argument("output", type=Path, help="Path to a new ZIP file")
    parser.add_argument("--base-endf", type=Path,
                        help="Local neutron ENDF override (otherwise use dataset source provenance)")
    parser.add_argument("--njoy", default="njoy", help="NJOY executable name or path")
    parser.add_argument("--seed", type=int, help="Seed for sample selection")
    parser.add_argument("--n-jobs", type=int,
                        help="NJOY: -1 (automatic), or a positive count; NCrystal one_pass: positive writer count (default 1)")
    parser.add_argument("--profile", type=Path, help="Write an opt-in JSON performance report to a new file")
    parser.add_argument("--backend", choices=("njoy", "ncrystal"), default="njoy")
    parser.add_argument("--sample-writer", choices=("native", "one_pass"), default="native")
    parser.add_argument("--elastic-mode", choices=("mixed", "greater", "scaled"),
                        help="NCrystal elastic mode (default: mixed)")
    args = parser.parse_args()
    requested_jobs = args.n_jobs
    if args.n_jobs is None:
        args.n_jobs = -1 if args.backend == "njoy" else 1
    seed = secrets.randbits(64) if args.seed is None else args.seed

    def run():
        generate_bundle(
            args.material, args.temperature, args.count, args.output, seed=seed,
            base_endf=args.base_endf, njoy_exec=args.njoy,
            backend=args.backend, sample_writer=args.sample_writer, elastic_mode=args.elastic_mode,
            n_jobs=requested_jobs, statistical=True,
        )

    try:
        selection_plan.validate_request_count(args.count)
        if args.profile is None:
            run()
        else:
            if args.profile.resolve() == args.output.resolve():
                raise ValueError("The profile and ZIP must be different files.")
            workers = (ncrystal_mf7.resolve_workers(args.sample_writer, args.n_jobs, args.count)
                       if args.backend == "ncrystal" else parallel_tasks.worker_count(args.n_jobs, args.count + 1))
            report = performance.Report(workers=workers,
                request={"material": args.material, "temperature_k": args.temperature,
                         "count": args.count, "seed": seed, "n_jobs": args.n_jobs,
                         "backend": args.backend, "sample_writer": args.sample_writer,
                         "elastic_mode": args.elastic_mode})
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
