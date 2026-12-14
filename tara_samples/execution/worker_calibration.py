"""Machine-local, opt-in thermodynamic worker calibration receipts.

No benchmarking or writes occur when an automatic scan reads a receipt.
A missing, incompatible or invalid receipt leaves the portable policy in force.
"""

import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import sys
import tempfile


_SCHEMA = 1
_MAX_WORKERS = 8
_MAX_THREADS = 7
_DISTRIBUTIONS = (
    "tara", "numpy", "numba", "llvmlite", "tables", "scipy", "scikit-learn",
    "joblib", "threadpoolctl", "numexpr", "pandas", "spglib", "ncrystal",
)
_THREAD_ENV = (
    "NUMBA_NUM_THREADS", "NUMBA_THREADING_LAYER", "NUMBA_THREADING_LAYER_PRIORITY",
    "NUMBA_CPU_NAME", "NUMBA_CPU_FEATURES", "NUMBA_DISABLE_JIT", "NUMBA_CACHE_DIR",
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "SLURM_CPUS_PER_TASK",
    "SLURM_MEM_PER_CPU", "SLURM_MEM_PER_NODE", "JOBLIB_MULTIPROCESSING",
)


def cache_root():
    """Use a per-user cache outside the source checkout by default."""
    configured = Path(os.environ.get("XDG_CACHE_HOME", ""))
    root = configured if configured.is_absolute() else Path.home() / ".cache"
    return root / "tara_samples" / "worker-calibration"


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _source_digest():
    """Fingerprint actual Python sources, including editable TARA installations."""
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    groups = [("tara_samples", root, sorted(root.rglob("*.py")))]
    # These are TARA's reconstruction, thermodynamics, shared I/O and CPU policy domains.
    for name in ("core", "analyzer", "common", "input_output", "parallel_execution"):
        spec = util.find_spec(name)
        if spec is None or spec.origin is None:
            raise ImportError(f"Cannot identify TARA source: {name}")
        origin = Path(spec.origin).resolve()
        if spec.submodule_search_locations is not None:
            groups.append((name, origin.parent, sorted(origin.parent.rglob("*.py"))))
        else:
            groups.append((name, origin.parent, [origin]))
    for name, directory, paths in groups:
        for path in paths:
            digest.update(_json_bytes([name, path.relative_to(directory).as_posix(),
                                       hashlib.sha256(path.read_bytes()).hexdigest()]))
    return digest.hexdigest()


def _cpu_model():
    """Use stable model descriptions on Linux/WSL, not fluctuating CPU clocks."""
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
        names = {line.partition(":")[2].strip() for line in lines
                 if line.partition(":")[0].strip() in ("model name", "Hardware")}
    except (OSError, UnicodeError):
        names = set()
    return sorted(names) or [platform.processor()]


def runtime_context():
    """Identify the current machine, allocation, numerical runtime and sources."""
    from parallel_execution import get_mp_context, resolve_n_jobs
    import numba

    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    versions = {}
    for package in _DISTRIBUTIONS:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "host": platform.node(), "platform": platform.platform(), "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(), "affinity": affinity,
        "budget": resolve_n_jobs(-1), "numba_ceiling": int(numba.config.NUMBA_NUM_THREADS),
        "numba_config": json.loads(_json_bytes({
            name: getattr(numba.config, name, None) for name in (
                "THREADING_LAYER", "THREADING_LAYER_PRIORITY", "CPU_NAME", "CPU_FEATURES",
                "DISABLE_JIT", "CACHE_DIR",
            )
        })),
        "process_context": get_mp_context().get_start_method(),
        "slurm_job": bool(os.environ.get("SLURM_JOB_ID")),
        "python": sys.version, "interpreter": str(Path(sys.executable).absolute()),
        "environment": {name: os.environ.get(name) for name in _THREAD_ENV},
        "versions": versions, "source_sha256": _source_digest(),
    }


def eligible(layout, batch_count, small, context):
    """A calibrated layout must remain bounded by the current TARA allocation."""
    if not isinstance(layout, (tuple, list)) or len(layout) != 2:
        return False
    workers, threads = layout
    return (type(workers) is int and type(threads) is int
            and 1 <= workers <= min(_MAX_WORKERS, batch_count)
            and 1 <= threads <= min(_MAX_THREADS, context["numba_ceiling"])
            and workers * threads <= context["budget"]
            and (not small or workers == 1))


def profile_path(root, context, batch_size, small):
    """Separate machines, runtimes, allocations, batch sizes and workload classes."""
    identity = hashlib.sha256(_json_bytes(context)).hexdigest()
    return root / identity / f"{batch_size}-{'small' if small else 'large'}.json"


def load_layout(batch_count, batch_size, small):
    """Return a compatible calibrated pair, or None without changing any files."""
    try:
        root = cache_root()
        # No source hashing or NumPy/Numba import on an uncalibrated installation.
        if not root.is_dir():
            return None
        context = runtime_context()
        path = profile_path(root, context, batch_size, small)
        with path.open(encoding="utf-8") as stream:
            receipt = json.load(stream)
        if (receipt.get("schema") != _SCHEMA or receipt.get("runtime") != context
                or receipt.get("batch_size") != batch_size or receipt.get("small") is not small
                or receipt.get("all_outputs_match") is not True):
            return None
        layout = receipt.get("layout")
        return tuple(layout) if eligible(layout, batch_count, small, context) else None
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError, RuntimeError):
        return None


def save_receipt(receipt):
    """Atomically replace only the receipt for this successful calibration."""
    context = receipt["runtime"]
    if (receipt.get("all_outputs_match") is not True
            or not eligible(receipt.get("layout"), receipt["batch_count"], receipt["small"], context)):
        raise ValueError("Cannot save an unqualified worker calibration receipt.")
    path = profile_path(cache_root(), context, receipt["batch_size"], receipt["small"])
    payload = _json_bytes({**receipt, "schema": _SCHEMA}) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".calibration-", suffix=".tmp",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path
