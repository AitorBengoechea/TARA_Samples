"""Opt-in wall-clock and worker measurements; no scientific dependencies."""

import json
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter, process_time

_active = ContextVar("performance_report", default=None)


def current():
    return _active.get()


@contextmanager
def measure(name):
    report = current()
    if report is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        report.add(name, perf_counter() - start)


def timed_iter(name, values):
    """Time iterator advancement, excluding time spent consuming its results."""
    if current() is None:
        yield from values
        return
    values = iter(values)
    while True:
        with measure(name):
            try:
                value = next(values)
            except StopIteration:
                return
        yield value


def _child_cpu():
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        return usage.ru_utime + usage.ru_stime
    except (ImportError, OSError):
        return None


def measured_call(worker, args):
    """Top-level, pickleable worker wrapper. Includes waited-for NJOY children."""
    start, cpu, child = perf_counter(), process_time(), _child_cpu()
    result = worker(*args)
    child_end = _child_cpu()
    return result, {"pid": os.getpid(), "wall_seconds": perf_counter() - start,
                    "process_cpu_seconds": process_time() - cpu,
                    "child_cpu_seconds": None if child is None or child_end is None else child_end - child}


def call(name, worker, *args):
    """Record a serial task in the same format as a completed parallel task."""
    report = current()
    if report is None:
        return worker(*args)
    result, info = measured_call(worker, args)
    report.task(name, info)
    return result


def _tree_rss(root_pid, proc=Path('/proc')):
    """Sample summed RSS of the current descendant tree (shared pages may repeat)."""
    entries = {}
    for path in proc.iterdir():
        if not path.name.isdigit():
            continue
        try:
            # comm can contain spaces and parentheses; parse after the last ')'.
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            entries[int(path.name)] = (int(fields[1]), int(fields[21]) * os.sysconf('SC_PAGE_SIZE'))
        except (OSError, ValueError, IndexError):
            continue
    if root_pid not in entries:
        return None
    descendants = {root_pid}
    while True:
        new = {pid for pid, (parent, _) in entries.items() if parent in descendants} - descendants
        if not new:
            break
        descendants.update(new)
    return sum(entries[pid][1] for pid in descendants), len(descendants)


class Report:
    def __init__(self, *, workers, request, interval=0.25):
        self.workers = workers
        self.request = request
        self.interval = interval
        self.stages = {}
        self.tasks = {}
        self.memory = {"method": "sampled process-tree summed RSS; shared pages may be counted repeatedly",
                       "interval_seconds": interval, "samples": 0, "peak_rss_bytes": None,
                       "peak_process_count": None}
        self._stop = threading.Event()
        self._thread = None

    def add(self, name, seconds, calls=1):
        stage = self.stages.setdefault(name, {"wall_seconds": 0.0, "calls": 0})
        stage['wall_seconds'] += seconds
        stage['calls'] += calls

    def task(self, name, info):
        pid = str(info['pid'])
        stats = self.tasks.setdefault(name, {}).setdefault(pid, {
            "tasks": 0, "wall_seconds": 0.0, "process_cpu_seconds": 0.0,
            "child_cpu_seconds": 0.0})
        stats['tasks'] += 1
        for key in ('wall_seconds', 'process_cpu_seconds', 'child_cpu_seconds'):
            if info[key] is None or stats[key] is None:
                stats[key] = None
            else:
                stats[key] += info[key]

    def _sample(self):
        try:
            sample = _tree_rss(os.getpid())
        except (OSError, ValueError):
            return
        if sample is not None:
            rss, count = sample
            self.memory['samples'] += 1
            self.memory['peak_rss_bytes'] = max(self.memory['peak_rss_bytes'] or 0, rss)
            self.memory['peak_process_count'] = max(self.memory['peak_process_count'] or 0, count)

    def _monitor(self):
        while not self._stop.wait(self.interval):
            self._sample()

    @contextmanager
    def capture(self, *, sample_memory=True):
        token = _active.set(self)
        start = perf_counter()
        if sample_memory and Path('/proc/self/stat').is_file():
            self._sample()
            self._thread = threading.Thread(target=self._monitor, daemon=True)
            self._thread.start()
        try:
            yield self
        finally:
            self._stop.set()
            if self._thread is not None:
                self._thread.join()
                self._sample()
            self.elapsed = perf_counter() - start
            _active.reset(token)

    def write(self, stream):
        json.dump({"schema_version": 1, "request": self.request,
                   "allocated_workers": self.workers, "total_wall_seconds": self.elapsed,
                   "stage_timings": self.stages, "worker_tasks_by_pid": self.tasks,
                   "memory": self.memory,
                   "notes": ["Stage timings are inclusive/nested and must not be summed.",
                             "Worker task wall times overlap; CPU times exclude unobserved descendants.",
                             "RSS sampling can miss transient peaks; null means unavailable."]},
                  stream, indent=2, allow_nan=False)
        stream.write('\n')
