"""Stream bounded independent tasks through TARA's CPU and process policy."""

from concurrent.futures import FIRST_COMPLETED, wait

if __package__:
    from . import performance
else:
    import performance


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
