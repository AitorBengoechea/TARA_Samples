#!/usr/bin/env python3
"""Compare pre/post-refactoring production outputs; not a performance benchmark.

Execute each checkout in its own Python process using identical current input
configuration and a private output directory. No production files are edited.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
# Version is deliberately NOT ignored: P17.8 must precede the version bump.
PROVENANCE_EXCEPTIONS = {"generator_commit", "generator_dirty", "generator_sha256"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def generator_module(code):
    """Select the historical script or the consolidated package entry point."""
    if (code / "dataset_generation/create_dataset.py").is_file():
        return "dataset_generation.create_dataset"
    require((code / "create_dataset.py").is_file(), "Invalid generator checkout")
    return "create_dataset"


def load_configuration(name, code):
    """Inject identical current settings into the appropriate module namespace."""
    packaged = generator_module(code) == "dataset_generation.create_dataset"
    module_name = f"dataset_generation.{name}" if packaged else name
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "dataset_generation" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if packaged:
        setattr(importlib.import_module("dataset_generation"), name, module)
    return module


def check_checkout_imports(code):
    """Reject generator or shared imports resolved outside the intended checkout."""
    for name, module in tuple(sys.modules.items()):
        # Only the two deliberately shared configuration files may originate
        # in the current checkout when exercising a historical packaged baseline.
        if name in ("dataset_generation.dataset_parameters", "dataset_generation.sampling_parameters"):
            expected = ROOT / "dataset_generation" / (name.rsplit(".", 1)[-1] + ".py")
            source = getattr(module, "__file__", None)
            if source is not None and Path(source).resolve() == expected.resolve():
                continue
        if (name in ("create_dataset", "dataset_generation", "tara_samples")
                or name.startswith(("dataset_generation.", "tara_samples._shared"))):
            source = getattr(module, "__file__", None)
            require(source is not None and Path(source).resolve().is_relative_to(code),
                    f"Imported {name} outside the intended checkout: {source}")
    if (code / "tara_samples/_shared").is_dir():
        require("tara_samples._shared" in sys.modules,
                "The candidate did not import its shared implementation")


def worker(args):
    code = args.code_root.resolve()
    sys.path.insert(0, str(code))
    dataset = load_configuration("dataset_parameters", code)
    sampling = load_configuration("sampling_parameters", code)
    generator = importlib.import_module(generator_module(code))
    import dataset_generation
    import tables
    require(Path(generator.__file__).resolve().is_relative_to(code) and
            Path(dataset_generation.__file__).resolve().parents[1] == code,
            "Imported the wrong generator checkout")
    require(dataset_generation.SCHEMA_VERSION == 6, "Unexpected schema version")
    args.output.mkdir()
    with patch.object(dataset, "DATASET_ROOT", args.output), \
         patch.object(dataset, "MATERIALS_ROOT", args.output / "materials"), \
         patch.object(dataset, "SELECTED_MATERIALS", (args.material,)), \
         patch.object(sampling, "N_SAMPLES", args.samples), \
         patch.object(sampling, "RANDOM_SEED", args.seed), \
         patch.object(sampling, "BATCH_SIZE", args.batch_size), \
         patch.object(sys, "argv", ["create_dataset.py", "--validation-temperature-k", "293.6"]):
        settings = generator._settings(args.material, generator._material_templates(args.material))
        require(settings.n_samples == args.samples and settings.random_seed == args.seed
                and settings.batch_size == args.batch_size and settings.material_state == "solid",
                "Material override changed the controlled validation settings")
        generator.main()
    check_checkout_imports(code)
    # Historical pre-refactoring checkouts only provide the flat module.
    if (code / "dataset_generation/persistence/ensemble_thermodynamics.py").is_file():
        from dataset_generation.persistence.ensemble_thermodynamics import read_ensemble_thermodynamics
    else:
        from dataset_generation.ensemble_thermodynamics_storage import read_ensemble_thermodynamics
    with tables.open_file(args.output / "materials" / f"{args.material}.h5") as h:
        meta = json.loads(h.root._v_attrs.metadata_json)
        summaries, histograms = read_ensemble_thermodynamics(h, accepted_samples=meta["n_samples"])
        require(len(summaries) == len(histograms) == 30, "Incomplete ensemble thermodynamics")
        require(meta["thermodynamic_validation"]["candidate_samples"] == args.samples,
                "Candidate budget mismatch")
        require(meta["random_seed"] == args.seed, "Effective seed mismatch")


def compare_datasets(left, right):
    """Require exact equality of every scientific leaf and attribute.

    Compare both reference and ensemble characterization, not only multipliers.
    Only dataset identity and generator Git/source provenance may differ.
    Reads are bounded to 16 MiB (or one row if a single row is larger).
    """
    import numpy as np
    import tables

    def paths(h):
        return {node._v_pathname for node in h.walk_nodes("/")}

    counts = dict(nodes=0, leaves=0, ensemble_leaves=0, reference_leaves=0)
    with tables.open_file(left) as a, tables.open_file(right) as b:
        pa, pb = paths(a), paths(b)
        require(pa == pb, f"HDF5 node paths differ: {sorted(pa ^ pb)}")
        for name in sorted(pa):
            na, nb = a.get_node(name), b.get_node(name)
            require(type(na) is type(nb), f"Different node types: {name}")
            aa, ab = na._v_attrs, nb._v_attrs
            keys_a, keys_b = set(aa._f_list("user")), set(ab._f_list("user"))
            require(keys_a == keys_b, f"Different attribute keys: {name}")
            for key in sorted(keys_a):
                if name == "/" and key == "dataset_id":
                    require(bool(aa[key]) and bool(ab[key]), "Missing dataset identity")
                    continue
                if name == "/" and key == "metadata_json":
                    ma, mb = json.loads(aa[key]), json.loads(ab[key])
                    require(ma.keys() == mb.keys(), "Metadata keys differ")
                    for field in PROVENANCE_EXCEPTIONS:
                        ma.pop(field, None)
                        mb.pop(field, None)
                    require(ma == mb, "Scientific, sampling or dependency provenance differs")
                else:
                    np.testing.assert_array_equal(aa[key], ab[key], err_msg=f"{name}:{key}")
            counts["nodes"] += 1
            if isinstance(na, tables.Leaf):
                require(na.shape == nb.shape and na.dtype == nb.dtype,
                        f"Different array layout: {name}")
                require(na.chunkshape == nb.chunkshape and na.filters == nb.filters,
                        f"Different HDF5 chunk/filter layout: {name}")
                if not na.shape:
                    np.testing.assert_array_equal(na.read(), nb.read(), err_msg=name)
                else:
                    row_bytes = max(1, math.prod(na.shape[1:]) * na.dtype.itemsize)
                    chunk = max(1, min(8192, (16 * 2**20) // row_bytes))
                    for start in range(0, na.shape[0], chunk):
                        stop = min(start + chunk, na.shape[0])
                        np.testing.assert_array_equal(na.read(start, stop), nb.read(start, stop), err_msg=name)
                counts["leaves"] += 1
                counts["ensemble_leaves"] += name.startswith("/ensemble/thermodynamics/")
                counts["reference_leaves"] += name.startswith("/reference/")
        ma = json.loads(a.root._v_attrs.metadata_json)
        counts.update(accepted=ma["n_samples"], schema_version=int(a.root._v_attrs.schema_version))
    return counts


def compare_reports(left, right, material):
    def acceptance(root):
        text = (root / "validation_report" / f"{material}.txt").read_text(encoding="utf-8")
        require("Overall acceptance: PASSED" in text and "Ensemble thermodynamic acceptance: PASS" in text,
                "Scientific acceptance did not pass")
        text = re.sub(r"^Scientific acceptance report \| .*", "Scientific acceptance report", text, flags=re.M)
        text = re.sub(r"\b(dataset_id|generator_commit)=[^\s|]+", r"\1=<run-specific>", text)
        return text

    require(acceptance(left) == acceptance(right), "Scientific acceptance reports differ")
    def summary(root):
        with (root / "performance_report" / "summary.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        require(len(rows) == 1, "Expected one performance summary row")
        row = rows[0]
        require(row["run_status"] == "PUBLISHED" and row["material_status"] == "ACCEPTANCE PASSED"
                and int(row["endf_checks_attempted"]) == int(row["endf_checks_passed"]) > 0
                and int(row["acceptance_failures"]) == 0, "Production acceptance failed")
        return row
    a, b = summary(left), summary(right)
    require(a.keys() == b.keys(), "Performance report schema changed")
    excluded = {"dataset_id", "run_started_utc", "report_generated_utc", "generator_commit",
                "process_peak_rss_mib_cumulative", "staged_hdf5_bytes", "staged_hdf5_mib",
                "hdf5_bytes_per_accepted_sample"}
    for key in a:
        if key.endswith(("_seconds", "_second")):
            require(bool(a[key]) == bool(b[key]), f"Timing stage presence changed: {key}")
        elif key not in excluded:
            require(a[key] == b[key], f"Performance report field changed: {key}")
    def call_counts(root):
        text = (root / "performance_report" / f"{material}.txt").read_text(encoding="utf-8")
        return [(m[0], int(m[1]), int(m[2])) for m in re.findall(
            r"^([a-z_]+) \| [\d.]+ \| (\d+) \| (\d+)$", text, flags=re.M)]
    require(call_counts(left) == call_counts(right) and bool(call_counts(left)),
            "Performance stage invocation counts changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--material", default="graphite")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--code-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.worker:
        worker(args)
        return
    require(args.baseline_root is not None, "Supply the pre-refactor Git worktree")
    baseline = args.baseline_root.resolve()
    require(baseline != ROOT, "Invalid baseline checkout")
    generator_module(baseline)
    require(args.samples > 0 and args.batch_size > 0 and 0 <= args.seed < 2**32, "Invalid settings")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.material) is not None, "Invalid material identifier")
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(status="FAIL", material=args.material, candidates=args.samples, seed=args.seed,
                  batch_size=args.batch_size, baseline=str(baseline), current=str(ROOT))
    try:
        # CLI contract, including argument help, must remain identical.
        def help_text(code):
            module = generator_module(code)
            invocation = ["-m", module] if "." in module else ["create_dataset.py"]
            return subprocess.check_output([sys.executable, "-E", "-s", "-B", *invocation, "--help"],
                                           cwd=code, text=True)
        require(help_text(baseline) == help_text(ROOT), "CLI help changed")
        for label, code in (("baseline", baseline), ("refactored", ROOT)):
            with (args.output / f"{label}.log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker",
                    "--code-root", str(code), "--output", str(args.output / label),
                    "--material", args.material, "--samples", str(args.samples), "--seed", str(args.seed),
                    "--batch-size", str(args.batch_size)], cwd=code, stdout=log, stderr=subprocess.STDOUT, check=True)
        left, right = args.output / "baseline", args.output / "refactored"
        hdf5 = compare_datasets(left / "materials" / f"{args.material}.h5",
                                right / "materials" / f"{args.material}.h5")
        require(hdf5["ensemble_leaves"] > 0 and hdf5["reference_leaves"] > 2, "Missing characterization")
        require((left / "materials/manifest.json").read_bytes() ==
                (right / "materials/manifest.json").read_bytes(), "Manifest differs")
        compare_reports(left, right, args.material)
        result.update(status="PASS", hdf5=hdf5, manifest="exact", cli="exact", acceptance_reports="exact except run identity",
                      performance_report_contract="identical; timings and resource measurements excluded")
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (args.output / "equivalence.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
