"""Optionally calibrate thermodynamic scan resources on the current computer."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from statistics import median
from time import perf_counter

from .. import dataset as published
from ..execution import worker_calibration as calibration
from . import thermodynamic_scan as scan


# Focused shortlist derived from INT-11d, not a full hardware search.
_SMALL_LAYOUTS = ((1, 1), (1, 3), (1, 5), (1, 7))
_LARGE_LAYOUTS = ((1, 1), (1, 5), (2, 2), (4, 2), (5, 2), (6, 1),
                  (6, 2), (8, 1), (4, 3), (8, 2))
_NEAR_BEST = 1.05


def _shortlist(batch_count, small, context, portable):
    """Include the portable default and serial reference within actual limits."""
    default = (portable[0], min(portable[1], context["numba_ceiling"]))
    layouts = _SMALL_LAYOUTS if small else _LARGE_LAYOUTS
    return default, tuple(dict.fromkeys(
        layout for layout in ((1, 1), default, *layouts)
        if calibration.eligible(layout, batch_count, small, context)
    ))


class _CalibrationScan(scan.ThermodynamicScan):
    """Use the production scan and hash its ordered scientific values."""

    def __init__(self, dataset, temperature, count, batch_size, layout):
        super().__init__(dataset, temperature, scan.QUALIFICATION_PROPERTIES, count,
                         batch_size=batch_size, n_jobs=1)
        # Private diagnostic override. No new public worker/thread API.
        self.workers, self.numba_threads = layout
        self.ids_digest = sha256()
        self.features_digest = sha256()

    def batches(self):
        with closing(super().batches()) as batches:
            for ids, features in batches:
                self.ids_digest.update(ids.tobytes())
                self.features_digest.update(features.tobytes())
                yield ids, features


def _trial(dataset, temperature, count, batch_size, layout, dataset_id, batch_count):
    """Measure the native scan and existing selection pipeline without profiling."""
    from .statistical_selection import select_from_scan

    plan = _CalibrationScan(dataset, temperature, count, batch_size, layout)
    if (plan.calculation.dataset_id != dataset_id or plan.batch_count != batch_count):
        raise ValueError("The calibration dataset changed during measurement.")
    started = perf_counter()
    selection = select_from_scan(plan, 11, seed=42,
                                 calibration_size=min(count, 1024))
    elapsed = perf_counter() - started
    science = {
        "ids_sha256": plan.ids_digest.hexdigest(),
        "features_sha256": plan.features_digest.hexdigest(),
        "inlier_mask_sha256": sha256(selection.inlier_mask.tobytes()).hexdigest(),
        "selected_ids": selection.selected_ids, "policy": selection.policy,
    }
    return {"seconds": elapsed, "scan_seconds": selection.timings["scan"], "science": science}


def _screen(layouts, default, trial, progress):
    """Warm the reference, screen once, repeat the best two and portable default."""
    reference = trial((1, 1))["science"]  # untimed for ranking: warm disk/parent kernels
    times = {layout: [] for layout in layouts}
    records = []

    def measure(layout):
        progress(f"Measuring {layout[0]} worker(s) x {layout[1]} thread(s)")
        record = trial(layout)
        if record["science"] != reference:
            raise ValueError(f"Scientific outputs differ from the serial reference for {layout}.")
        seconds = record["seconds"]
        times[layout].append(seconds)
        records.append({"layout": layout, "seconds": seconds, "scan_seconds": record["scan_seconds"]})

    for layout in layouts:
        measure(layout)
    finalists = tuple(dict.fromkeys((*sorted(layouts, key=lambda x: times[x][0])[:2], default)))
    # Reverse the order in one repeat to reduce systematic order bias.
    for order in (reversed(finalists), finalists):
        for layout in order:
            measure(layout)
    medians = {layout: median(times[layout]) for layout in finalists}
    best = min(medians.values())
    near = [layout for layout in finalists if medians[layout] <= _NEAR_BEST * best]
    winner = min(near, key=lambda x: (x[0] * x[1], x[0], medians[x], x[1]))
    return winner, reference, records, [{"layout": layout, "median_seconds": medians[layout]}
                                        for layout in finalists]


def optimize(dataset, temperature, count, batch_size, *, save=True, progress=print):
    """Run the bounded calibration for one real dataset and workload class."""
    if type(count) is not int or count < 32:
        raise ValueError("Provide at least 32 candidates for representative selection.")
    # An explicit serial plan cannot consult a previous calibration receipt.
    plan = scan.ThermodynamicScan(dataset, temperature, scan.QUALIFICATION_PROPERTIES, count,
                                  batch_size=batch_size, n_jobs=1)
    small = plan.batch_count <= scan._SMALL_SCAN_BATCHES
    context = calibration.runtime_context()
    default, layouts = _shortlist(plan.batch_count, small, context,
                                  scan._scan_layout(-1, plan.batch_count))
    if len(layouts) < 2:
        raise ValueError("The current allocation offers only one feasible layout; calibration is unnecessary.")
    dataset_id = plan.calculation.dataset_id
    progress(f"Calibrating {plan.batch_count} actual batches; portable default {default}.")
    progress("Warming serial reference and checking scientific outputs.")
    started = perf_counter()
    winner, reference, records, medians = _screen(
        layouts, default,
        lambda layout: _trial(dataset, temperature, count, batch_size, layout, dataset_id, plan.batch_count),
        progress,
    )
    if calibration.runtime_context() != context:
        raise ValueError("The runtime or CPU allocation changed during calibration; no receipt saved.")
    receipt = {
        "runtime": context, "batch_size": batch_size, "small": small,
        "dataset_id": dataset_id, "temperature_k": temperature, "candidates": count,
        "batch_count": plan.batch_count, "properties": scan.QUALIFICATION_PROPERTIES,
        "portable_layout": default, "layout": winner, "all_outputs_match": True,
        "reference": reference, "measurements": records, "finalists": medians,
        "calibration_seconds": perf_counter() - started,
    }
    path = calibration.save_receipt(receipt) if save else None
    return receipt, path


def main():
    """Run explicitly; neither installation nor automatic scans run calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", help="Material ID in materials/manifest.json")
    parser.add_argument("temperature", type=float, help="Calculation temperature in kelvin")
    parser.add_argument("--candidates", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--no-save", action="store_true", help="Measure without changing the local receipt")
    args = parser.parse_args()
    try:
        receipt, path = optimize(published._dataset_path(args.material), args.temperature,
                                 args.candidates, args.batch_size, save=not args.no_save,
                                 progress=lambda message: print(message, flush=True))
        print(json.dumps({**receipt, "receipt": str(path) if path is not None else None},
                         allow_nan=False))
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
