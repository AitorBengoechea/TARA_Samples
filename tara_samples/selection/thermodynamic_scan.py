"""Stream native TARA thermodynamics from a published compact HDF5 dataset."""

import argparse
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from itertools import islice, tee
import json
import math
from pathlib import Path
from time import perf_counter

from ..execution import parallel_tasks, performance
from .. import dataset as published
from .._shared.replay import restore_sampler, read_multipliers
from .._shared.thermodynamics import checked_native_values


QUALIFICATION_PROPERTIES = ("cv", "teff", "entropy", "zero_point_energy")
_BATCH_STAGES = ("hdf5_read", "reconstruction", "thermodynamics")
# INT-11d: 20 batches were the measured small workload; 196 and 1,957
# favored moderate concurrent pools. This is a conservative transition,
# not a fitted crossover or a machine-specific optimum.
_SMALL_SCAN_BATCHES = 20


def _scan_layout(n_jobs, batch_count):
    """Return the process count and planned Numba threads per scan process."""
    if type(n_jobs) is not int or n_jobs != -1:
        return parallel_tasks.worker_count(n_jobs, batch_count), 1
    if batch_count < 1:
        raise ValueError("At least one task is required.")
    from parallel_execution import resolve_n_jobs

    # Retain TARA's automatic CPU reservation, affinity and scheduler policy.
    budget = resolve_n_jobs(-1)
    if batch_count <= _SMALL_SCAN_BATCHES:
        return 1, min(5, budget)
    workers = min(4, budget, batch_count)
    return workers, min(2, budget // workers)


@dataclass(frozen=True)
class _BlockRange:
    """Identify a contiguous interval of candidate IDs inside one stored block."""

    path: str
    block_first: int
    start: int
    stop: int


def _scan_ranges(data, first, stop):
    """Plan a contiguous ID interval and reject missing or overlapping blocks.

    Parameters
    ----------
    data : tables.File
        Read-only schema-6 dataset.
    first, stop : int
        Inclusive first ID and exclusive end of the requested candidate interval.

    Returns
    -------
    list of _BlockRange
        Non-overlapping block intervals in ascending candidate order.
    """
    ranges = []
    for row in data.root.case_index:
        if row["stop_sample_id"] <= first or row["first_sample_id"] >= stop:
            continue
        case = data.get_node(data.root.samples, f"case_{row['case_id']:06d}")
        for block in case._f_iter_nodes("Group"):
            block_first = int(block._v_attrs.first_sample_id)
            start = max(first, block_first)
            end = min(stop, int(block._v_attrs.stop_sample_id))
            if start < end:
                ranges.append(_BlockRange(block._v_pathname, block_first, start, end))
    ranges.sort(key=lambda block: block.start)
    next_id = first
    for block in ranges:
        if block.start != next_id:
            raise ValueError(f"Missing or overlapping topology block at sample ID {next_id}.")
        next_id = block.stop
    if next_id != stop:
        raise ValueError(f"No topology block for sample ID {next_id}.")
    return ranges


@dataclass(frozen=True)
class _Calculation:
    """Hold only serializable settings for reading and evaluating worker batches."""

    dataset: Path
    dataset_id: str
    temperature_k: float
    properties: tuple
    mass_amu: float


@lru_cache(maxsize=1)
def _calculator(grid_bytes, temperature_k, properties, mass_amu):
    """Reuse one prepared TARA calculator per process for an identical grid.

    Parameters
    ----------
    grid_bytes : bytes
        Exact ordered float64 energy values in eV.
    temperature_k : float
        Calculation temperature in kelvin.
    properties : tuple of str
        Requested output columns, in order.
    mass_amu : float
        Atomic mass used by mass-dependent properties.

    Returns
    -------
    ThermodynamicBatchCalculator
        Calculator with weights for this grid and these settings.
    """
    import numpy as np
    from analyzer.physics.thermodynamics import ThermodynamicBatchCalculator

    grid = np.frombuffer(grid_bytes, dtype=np.float64)
    return ThermodynamicBatchCalculator(grid, temperature_k, properties=properties, mass_amu=mass_amu)


def _read_replay(calculation, block_range, start, stop):
    """Read one multiplier slice with its stored case and reference.

    Parameters
    ----------
    calculation : _Calculation
        Dataset path and identity expected by the scan.
    block_range : _BlockRange
        Topology block containing all requested rows.
    start, stop : int
        Half-open range of original candidate IDs.

    Returns
    -------
    tuple
        Original IDs, standardized reference, case settings and replay arguments.
    """
    import numpy as np
    import tables

    with tables.open_file(calculation.dataset, mode="r") as data:
        if data.root._v_attrs.dataset_id != calculation.dataset_id:
            raise ValueError("The dataset identity changed during the scan.")
        block = data.get_node(block_range.path)
        case = block._v_parent
        reference = published._read_reference(data, json.loads(data.root._v_attrs.metadata_json))
        cfg = published._read_json(case.config_json)
        generation = published._read_json(case.generation_json)
        rows = slice(start - block_range.block_first, stop - block_range.block_first)
        ids = block.sample_id[rows]
        if ids.dtype.kind not in "iu" or not np.array_equal(ids, np.arange(start, stop, dtype=np.int64)):
            raise ValueError(f"Stored sample IDs differ from the requested range [{start}, {stop}).")
        amplitude = getattr(block, "amplitude_multipliers", None)
        boundaries = block.boundaries_ev.read()
        spatial, amplitudes = read_multipliers(block, rows, amplitude)
        replay = {
            "boundaries": boundaries,
            "spatial_multipliers": spatial,
            "amplitude_multipliers": amplitudes,
            "mode": str(case._v_attrs.evaluation_mode),
        }
    return ids, reference, cfg, generation, replay


def _validate_batch(ids, values, start, stop, columns):
    """Validate a batch before exposing it or assigning rows to sample IDs.

    Parameters
    ----------
    ids, values : array_like
        Integer sample IDs and real numeric features in native TARA units.
    start, stop : int
        Expected half-open sample ID interval.
    columns : int
        Number of requested properties in their original order.

    Returns
    -------
    tuple of numpy.ndarray
        Ordered IDs and finite float64 features with shape (stop-start, columns).

    Raises
    ------
    ValueError
        If IDs, shape, dtype or finiteness violate the batch contract.
    """
    import numpy as np

    ids, values = np.asarray(ids), np.asarray(values)
    if ids.dtype.kind not in "iu" or not np.array_equal(ids, np.arange(start, stop, dtype=np.int64)):
        raise ValueError(f"Thermodynamic sample IDs differ from the expected range [{start}, {stop}).")
    values = checked_native_values(
        values, (stop - start, columns),
        invalid=f"Invalid thermodynamic feature shape or type in sample range [{start}, {stop}).",
        nonfinite=f"Nonfinite thermodynamic properties in sample range [{start}, {stop}).",
    )
    return ids, values


def _evaluate(calculation, block_range, start, stop, parallel, numba_threads, profile):
    """Evaluate one batch and return only IDs, features and optional timings.

    Parameters
    ----------
    calculation : _Calculation
        Dataset identity, properties and calculation settings.
    block_range : _BlockRange
        Topology block for this batch.
    start, stop : int
        Half-open candidate ID range.
    parallel : bool
        True in a dedicated worker process.
    numba_threads : int
        Planned active Numba thread limit, subject to the initialized maximum.
    profile : bool
        Collect diagnostics by stage.

    Returns
    -------
    tuple
        Sample IDs, float64 property rows and optional stage wall times.
    """
    if parallel:
        parallel_tasks.configure_sample_worker_threads(numba_threads)

    import numba
    from core.config import TaraConfig
    from core.sampler.concrete_samplers import TaraSampler
    from threadpoolctl import threadpool_limits

    clock = perf_counter if profile else None
    stamps = [clock()] if profile else []
    previous_threads = numba.get_num_threads()
    with threadpool_limits(limits=1):
        try:
            if parallel:
                parallel_tasks.limit_loaded_python_pools(numba_threads)
            else:
                numba.set_num_threads(min(numba_threads, numba.config.NUMBA_NUM_THREADS))
            ids, reference, cfg, generation, replay = _read_replay(calculation, block_range, start, stop)
            if profile:
                stamps.append(clock())
            sampler = restore_sampler(reference, cfg, generation)
            batch = sampler.reconstruct_batch(**replay, batch_size=len(ids))
            if profile:
                stamps.append(clock())
            calculator = _calculator(
                batch.energy_grid.tobytes(), calculation.temperature_k,
                calculation.properties, calculation.mass_amu,
            )
            values = calculator.evaluate(batch.density, batch.sample_lengths)
            if profile:
                stamps.append(clock())
        finally:
            if not parallel:
                numba.set_num_threads(previous_threads)
    timings = tuple(end - begin for begin, end in zip(stamps, stamps[1:]))
    return ids, values, timings


def _run_batch(args):
    """Return one pickleable worker result and its optional process metrics.

    Parameters
    ----------
    args : tuple
        Positional arguments to the batch evaluator, ending in the profile flag.

    Returns
    -------
    tuple
        Evaluated batch and optional process timings.
    """
    return performance.measured_call(_evaluate, args) if args[-1] else (_evaluate(*args), None)


def _ordered_calls(calls, workers):
    """Yield in order while bounding submitted but unconsumed futures.

    Parameters
    ----------
    calls : iterable of tuple
        Lazy batch arguments in candidate order.
    workers : int
        Effective number of workers and maximum number of outstanding batches.

    Yields
    ------
    tuple
        Worker results in the same order as the input calls.
    """
    if workers == 1:
        for args in calls:
            yield _run_batch(args)
        return

    from parallel_execution import create_executor

    calls = iter(calls)
    with create_executor(max_workers=workers) as executor:
        pending = deque()
        try:
            for args in islice(calls, workers):
                pending.append(executor.submit(_run_batch, args))
            while pending:
                # A finished later batch still occupies its slot until emitted.
                result = pending[0].result()
                pending.popleft()
                yield result
                args = next(calls, None)
                if args is not None:
                    pending.append(executor.submit(_run_batch, args))
        finally:
            for future in pending:
                future.cancel()


class ThermodynamicScan:
    """Plan and stream thermodynamic feature batches in ascending stored ID order.

    Parameters
    ----------
    dataset : pathlib.Path
        HDF5 dataset using the published schema-6 layout.
    temperature_k : float
        Requested calculation temperature in kelvin.
    properties : sequence of str
        TARA property names in output column order.
    count : int
        Number of consecutive candidates to evaluate, before any selection.
    first_id : int, optional
        First positive stochastic sample ID to evaluate.
    batch_size : int, optional
        Maximum spectra in a single topology-aware batch.
    n_jobs : int, optional
        Use -1 for bounded automatic scan allocation, or a positive worker
        count with one numerical thread per process (1 is the serial reference).
    mass_amu : float or None, optional
        Explicit physical atomic mass for the mass-dependent MSD feature.
    """

    def __init__(
        self, dataset, temperature_k, properties, count, *, first_id=1,
        batch_size=512, n_jobs=-1, mass_amu=None,
    ):
        import tables

        for name, value in (("count", count), ("first_id", first_id), ("batch_size", batch_size)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if isinstance(properties, str) or not properties:
            raise ValueError("Specify a sequence of TARA property names.")
        properties = tuple(properties)
        if "msd" in properties and mass_amu is None:
            raise ValueError("Specify the physical atomic mass in amu when requesting msd.")
        mass_amu = 1.0 if mass_amu is None else float(mass_amu)
        if not math.isfinite(mass_amu) or mass_amu <= 0.0:
            raise ValueError("The atomic mass must be finite and positive.")

        dataset = Path(dataset).resolve()
        stop = first_id + count
        with tables.open_file(dataset, mode="r") as data:
            attrs = data.root._v_attrs
            if attrs.schema_version != 6:
                raise ValueError(f"Unsupported HDF5 schema version: {attrs.schema_version}.")
            metadata = json.loads(attrs.metadata_json)
            published._validate_temperature(metadata, temperature_k)
            if stop > metadata["n_samples"] + 1:
                raise ValueError(f"The candidate interval exceeds {metadata['n_samples']} stochastic samples.")
            self._ranges = _scan_ranges(data, first_id, stop)
            self.calculation = _Calculation(dataset, str(attrs.dataset_id), temperature_k, properties, mass_amu)

        self.count = count
        self.first_id = first_id
        self.batch_size = batch_size
        self.n_jobs = n_jobs
        batch_count = sum(math.ceil((block.stop - block.start) / batch_size) for block in self._ranges)
        self.batch_count = batch_count
        self.workers, self.numba_threads = _scan_layout(n_jobs, batch_count)
        self.layout_source = "portable" if n_jobs == -1 else "explicit"
        if n_jobs == -1 and properties == QUALIFICATION_PROPERTIES:
            from ..execution.worker_calibration import load_layout

            calibrated = load_layout(batch_count, batch_size, batch_count <= _SMALL_SCAN_BATCHES)
            if calibrated is not None:
                self.workers, self.numba_threads = calibrated
                self.layout_source = "calibrated"

    def batches(self):
        """Yield one ID array and float64 feature matrix per ordered batch.

        Yields
        ------
        tuple of numpy.ndarray
            Original sample IDs and feature rows, in corresponding order.

        Notes
        -----
        Close the iterator when terminating early so queued work is cancelled
        where possible and running tasks finish before worker teardown.
        """
        report = performance.current()
        calls = (
            (self.calculation, block, start, min(block.stop, start + self.batch_size),
             self.workers > 1, self.numba_threads, report is not None)
            for block in self._ranges
            for start in range(block.start, block.stop, self.batch_size)
        )
        # The lead iterator is bounded by the submitted worker slots.
        calls, expected = tee(calls)
        with closing(_ordered_calls(calls, self.workers)) as batches:
            for (_, _, start, stop, _, _, _), ((ids, values, timings), process) in zip(
                    expected, batches, strict=True):
                ids, values = _validate_batch(ids, values, start, stop, len(self.calculation.properties))
                if report is not None:
                    report.task("thermodynamic_batch", process)
                    for stage, seconds in zip(_BATCH_STAGES, timings):
                        report.add(stage, seconds)
                yield ids, values


def main():
    """Benchmark a headless scan and optionally save a P03-style profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", help="Material ID in materials/manifest.json")
    parser.add_argument("temperature", type=float, help="Calculation temperature in kelvin")
    parser.add_argument("count", type=int, help="Number of candidates to evaluate")
    parser.add_argument("--first-id", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--properties", nargs="+", default=QUALIFICATION_PROPERTIES)
    parser.add_argument("--mass-amu", type=float, help="Physical atomic mass for MSD")
    parser.add_argument("--profile", type=Path, help="Write diagnostics to a new JSON file")
    args = parser.parse_args()
    try:
        if args.profile is not None and args.profile.exists():
            raise ValueError("Choose a new profiling output file.")
        scan = ThermodynamicScan(
            published._dataset_path(args.material), args.temperature, args.properties, args.count,
            first_id=args.first_id, batch_size=args.batch_size, n_jobs=args.n_jobs, mass_amu=args.mass_amu,
        )
        request = {
            "material": args.material, "dataset_id": scan.calculation.dataset_id,
            "temperature_k": args.temperature, "properties": scan.calculation.properties,
            "mass_amu": args.mass_amu, "first_sample_id": scan.first_id, "candidates": scan.count,
            "batch_size": scan.batch_size, "requested_workers": scan.n_jobs,
            "max_outstanding_batches": scan.workers, "tara_version": version("tara"),
            "planned_numba_threads_per_worker": scan.numba_threads,
            "worker_layout_source": scan.layout_source,
        }
        report = performance.Report(workers=scan.workers, request=request) if args.profile else None
        start = perf_counter()
        if report is None:
            evaluated = sum(len(ids) for ids, _ in scan.batches())
        else:
            with report.capture():
                evaluated = sum(len(ids) for ids, _ in scan.batches())
            with args.profile.open("x", encoding="utf-8") as file:
                report.write(file)
        seconds = report.elapsed if report is not None else perf_counter() - start
        print(json.dumps({**request, "evaluated": evaluated, "allocated_workers": scan.workers,
                          "profiled": report is not None, "scan_wall_seconds": seconds,
                          "spectra_per_second": evaluated / seconds}))
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
