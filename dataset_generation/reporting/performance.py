"""Lightweight, run-local wall-clock instrumentation (no scientific output).

Stage durations are inclusive unless explicitly derived. The synchronous
stream callback executes inside stream_ensemble; subtract its duration to
estimate time spent outside the consumer. Never sum parent and child stages.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import perf_counter
import sys

try:
    import resource
except ImportError:  # Non-Unix Python installations.
    resource = None


@dataclass
class StageTimings:
    seconds: dict[str, float] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    failed_calls: dict[str, int] = field(default_factory=dict)

    def add(self, stage: str, elapsed: float, failed: bool) -> None:
        self.seconds[stage] = self.seconds.get(stage, 0.0) + elapsed
        self.calls[stage] = self.calls.get(stage, 0) + 1
        if failed:
            self.failed_calls[stage] = self.failed_calls.get(stage, 0) + 1


@dataclass
class MaterialPerformance(StageTimings):
    requested_candidates: int | None = None
    sampling_method: str | None = None
    batch_size: int | None = None
    candidate_cases: int | None = None
    stored_cases: int | None = None
    dataset_id: str | None = None
    staged_hdf5_bytes: int | None = None
    error: str | None = None
    evaluated_candidates: int = 0
    accepted_candidates: int = 0
    acceptance_checks_passed: int | None = None
    acceptance_checks_attempted: int | None = None
    acceptance_failures: int | None = None
    process_peak_rss_mib: float | None = None

    @property
    def rejected_duplicates(self) -> int:
        return self.evaluated_candidates - self.accepted_candidates

    @property
    def sampling_seconds(self) -> float | None:
        if "stream" not in self.seconds:
            return None
        return max(0.0, self.seconds["stream"] - self.seconds.get("callback", 0.0))


@dataclass
class RunPerformance(StageTimings):
    materials: dict[str, MaterialPerformance] = field(default_factory=dict)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    production: bool = False
    published: bool = False
    error: str | None = None
    software: dict = field(default_factory=dict)


_run: ContextVar[RunPerformance | None] = ContextVar("performance_run", default=None)
_material: ContextVar[MaterialPerformance | None] = ContextVar("performance_material", default=None)


@contextmanager
def collect_performance():
    """Collect a fresh run; restore previous context even on failure."""
    run = RunPerformance()
    run_token = _run.set(run)
    material_token = _material.set(None)
    try:
        with measure("run_total"):
            yield run
    finally:
        _material.reset(material_token)
        _run.reset(run_token)


@contextmanager
def material_scope(name: str):
    """Reuse a material's measurements across preflight, generation and acceptance."""
    run = _run.get()
    if run is None:
        yield None
        return
    if name not in run.materials:
        run.materials[name] = MaterialPerformance()
    material = run.materials[name]
    token = _material.set(material)
    try:
        yield material
    except BaseException as error:
        material.error = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            if resource is not None and (sys.platform.startswith("linux") or sys.platform == "darwin"):
                # ru_maxrss is a process-lifetime high-water mark, not a
                # material-local peak; Linux reports KiB, macOS reports bytes.
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                material.process_peak_rss_mib = rss / (2**20 if sys.platform == "darwin" else 1024)
        finally:
            _material.reset(token)


@contextmanager
def measure(stage: str):
    """Accumulate elapsed time, including failed calls, at stage/batch granularity."""
    target = _material.get()
    if target is None:
        target = _run.get()
    if target is None:
        yield
        return
    start = perf_counter()
    failed = True
    try:
        yield
        failed = False
    finally:
        target.add(stage, perf_counter() - start, failed)


def record_batch(evaluated: int, accepted: int) -> None:
    """Count candidates whose uniqueness decision completed, not published rows."""
    material = _material.get()
    if material is not None:
        material.evaluated_candidates += evaluated
        material.accepted_candidates += accepted


def record_dataset(*, dataset_id: str | None = None, candidate_cases: int | None = None,
                   stored_cases: int | None = None) -> None:
    """Record identity and case counts for the current staging file only."""
    material = _material.get()
    if material is not None:
        if dataset_id is not None:
            material.dataset_id = dataset_id
        if candidate_cases is not None:
            material.candidate_cases = candidate_cases
        if stored_cases is not None:
            material.stored_cases = stored_cases
