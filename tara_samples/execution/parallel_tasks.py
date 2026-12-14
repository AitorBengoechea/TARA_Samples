"""Stream bounded independent tasks through TARA's CPU and process policy."""

import os
import sys
from concurrent.futures import FIRST_COMPLETED, wait

from . import performance


def worker_count(n_jobs, count):
    """Resolve a worker request, capped by the number of independent tasks."""
    if type(n_jobs) is not int or (n_jobs != -1 and n_jobs < 1):
        raise ValueError("n_jobs must be -1 (automatic) or a positive integer.")
    if count < 1:
        raise ValueError("At least one task is required.")
    if n_jobs == 1:
        return 1
    from parallel_execution import resolve_n_jobs

    return min(count, resolve_n_jobs(n_jobs))


def configure_sample_worker_threads(numba_threads=1):
    """Set dedicated worker limits; only Numba may use more than one thread."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    # Numba cannot change its initialized maximum; its active limit is set below.
    if "numba" not in sys.modules:
        os.environ["NUMBA_NUM_THREADS"] = str(numba_threads)


def limit_loaded_python_pools(numba_threads=1):
    """Limit numerical runtimes not covered by threadpoolctl, if initialized."""
    for name in ("numba", "numexpr"):
        module = sys.modules.get(name)
        if module is not None:
            limit = (min(numba_threads, module.config.NUMBA_NUM_THREADS)
                     if name == "numba" and numba_threads > 1 else 1)
            module.set_num_threads(limit)


def completed_calls(worker, calls, workers, *, stage="tasks"):
    """Yield completed results without transferring open HDF5 objects.

    At most one submitted call per worker is retained. The producer and all
    progress callbacks stay in the parent; failures propagate to the caller.
    TARA supplies the safe process context and CPU allocation policy.
    """
    report = performance.current()
    if workers == 1:
        for args in calls:
            if report is None:
                yield worker(*args)
            else:
                result, info = performance.measured_call(worker, args)
                report.task(stage, info)
                yield result
        return
    from parallel_execution import create_executor

    calls = iter(calls)
    with create_executor(max_workers=workers) as executor:
        pending = set()

        def submit_one():
            args = next(calls, None)
            if args is not None:
                pending.add(executor.submit(worker, *args) if report is None else
                            executor.submit(performance.measured_call, worker, args))

        try:
            for _ in range(workers):
                submit_one()
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                # Resolve every completed result before admitting further work.
                results = [future.result() for future in done]
                for result in results:
                    if report is not None:
                        result, info = result
                        report.task(stage, info)
                    submit_one()
                    yield result
        finally:
            for future in pending:
                future.cancel()
            # The executor context waits for running tasks before workspace cleanup.
