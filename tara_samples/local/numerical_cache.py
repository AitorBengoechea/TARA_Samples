"""Prepare and select the managed runtime's optional Numba disk cache."""

import os
import sys
from pathlib import Path


RECEIPT = "cache-receipt.json"
CACHE_ROOT = "numba-cache"
HOOK_MODULE = "_tara_samples_managed_cache"
RUNTIME_NUMBA_OPTIONS = {"NUMBA_NUM_THREADS", "NUMBA_DEBUG_CACHE"}
KERNEL_SOURCES = (
    "analyzer/physics/thermodynamics.py",
    "common/validation.py",
    "core/math_engine/batch_normalization.py",
)


def _stamp(path):
    """Return local file identity and change indicators without reading its contents."""
    stat = os.stat(path)
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _host():
    """Identify the Linux host without recording the machine ID in plain text."""
    import hashlib

    host = os.uname()
    try:
        machine_id = Path("/etc/machine-id").read_bytes().strip()
    except OSError:
        machine_id = b""
    return hashlib.sha256(b"\0".join((host.nodename.encode(), host.machine.encode(), machine_id))).hexdigest()


def _read_receipt(runtime):
    """Return a usable receipt and cache path, or None for normal Numba fallback."""
    import json

    try:
        record = json.loads((runtime / RECEIPT).read_text(encoding="utf-8"))
        identity = record["identity"]
        installed = json.loads((runtime / "installed.json").read_text(encoding="utf-8"))
        direct_url = identity["tara_direct_url"]
        if (not installed["tara_commit"] or installed["tara_commit"] != identity["tara_commit"]
                or direct_url not in identity["files"]
                or json.loads(Path(direct_url).read_text(encoding="utf-8"))["vcs_info"]["commit_id"]
                != identity["tara_commit"]):
            return None
        cache_name = record["cache"]
        if Path(cache_name).name != cache_name or not cache_name.startswith("prepared-"):
            return None
        cache = runtime / CACHE_ROOT / cache_name
        if (identity["python"] != sys.version or identity["host"] != _host()
                or identity["runtime"] != str(runtime) or not identity["files"]
                or cache.is_symlink() or cache.parent.is_symlink()
                or not (cache.is_dir() and os.access(cache, os.W_OK | os.X_OK))
                or any(_stamp(path) != stamp for path, stamp in identity["files"].items())):
            return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return record, cache


def configure():
    """Set the managed cache before Numba imports, respecting caller configuration."""
    if ("numba" in sys.modules or Path(".numba_config.yaml").is_file()
            or any(name.startswith("NUMBA_") and name not in RUNTIME_NUMBA_OPTIONS
                   for name in os.environ)):
        return
    runtime = Path(sys.prefix).resolve().parent
    prepared = _read_receipt(runtime)
    if prepared is not None:
        os.environ["NUMBA_CACHE_DIR"] = str(prepared[1])


def _identity(runtime, pin):
    """Capture the installed build and dependencies that can affect cached machine code."""
    import hashlib
    import json
    from importlib.metadata import distribution

    tara = distribution("tara")
    direct_urls = [file.locate() for file in tara.files or ()
                   if file.name == "direct_url.json" and file.parent.name.endswith(".dist-info")]
    if (len(direct_urls) != 1 or json.loads(direct_urls[0].read_text(encoding="utf-8"))
            .get("vcs_info", {}).get("commit_id") != pin):
        raise RuntimeError("Cannot prepare a cache for an unverified TARA revision.")
    direct_url = direct_urls[0]
    watched = [Path(sys.executable).resolve(), direct_url,
               *(tara.locate_file(name) for name in KERNEL_SOURCES)]
    versions = {}
    for name in ("tara", "numba", "llvmlite", "numpy", "scipy"):
        package = distribution(name)
        versions[name] = package.version
        watched.extend(file.locate() for file in package.files or ()
                       if file.name == "RECORD" and file.parent.name.endswith(".dist-info"))
    return {
        "runtime": str(runtime), "python": sys.version, "tara_commit": pin,
        "tara_direct_url": str(direct_url),
        "host": _host(), "dependencies": versions,
        "recipe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files": {str(path): _stamp(path) for path in watched},
    }


def _exercise_kernels():
    """Exercise reusable TARA signatures with short synthetic float64 spectra."""
    import numpy as np
    from analyzer.physics.thermodynamics import ThermodynamicBatchCalculator
    from core.math_engine.batch_normalization import normalize_batch_support
    from dataset_generation.analysis.duplicate_descriptors import thermodynamic_properties
    from dataset_generation.analysis.physical_thermodynamics import characterize_reference

    energy = np.linspace(0.0, 0.1, 16)
    density = np.stack((energy**2, energy**2 * np.exp(-energy / 0.03)))
    lengths = np.array([energy.size, energy.size - 1], dtype=np.int64)
    normalize_batch_support(density, lengths, np.diff(energy), normalize=True)
    # TARA's reference arrays are read-only. Streamed rows retain a read-only
    # common grid but have writable normalized densities.
    reference_grid = np.frombuffer(energy.tobytes(), dtype=np.float64)
    reference_density = np.frombuffer(density[0].tobytes(), dtype=np.float64)
    thermodynamic_properties(reference_grid, reference_density)
    thermodynamic_properties(reference_grid, density[0])
    characterize_reference(reference_grid, reference_density, mass_amu=12.011, atom_label="C")
    for grid in (energy, reference_grid):
        values = ThermodynamicBatchCalculator(grid, 293.6, 12.011).evaluate(density, lengths)
        if not np.isfinite(values).all():
            raise RuntimeError("The numerical cache probe returned nonfinite thermodynamics.")


def _atomic_write(path, content):
    """Publish one complete file by replacing it from the same directory."""
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _prepare_generation(runtime, root, identity):
    """Compile in a new directory and publish only a completed cache generation."""
    import json
    import shutil
    from tempfile import mkdtemp
    from time import perf_counter

    cache_root = runtime / CACHE_ROOT
    if cache_root.is_symlink():
        raise RuntimeError("The managed numerical cache directory must be local to the runtime.")
    cache_root.mkdir(mode=0o700, exist_ok=True)
    cache = Path(mkdtemp(prefix="prepared-", dir=cache_root))
    start = perf_counter()
    try:
        # The child has a clean working directory and no caller Numba options.
        os.chdir(cache)
        os.environ["NUMBA_CACHE_DIR"] = str(cache)
        os.environ["NUMBA_NUM_THREADS"] = "1"
        sys.path.append(str(root))
        _exercise_kernels()
        artifacts = sorted(str(path.relative_to(cache)) for path in cache.rglob("*.nb[ci]"))
        if not any(path.endswith(".nbc") for path in artifacts):
            raise RuntimeError("Numba did not write reusable numerical cache entries.")
        record = {"identity": identity, "cache": cache.name, "artifacts": artifacts}
        _atomic_write(runtime / RECEIPT, (json.dumps(record, indent=2) + "\n").encode())
    except BaseException:
        os.chdir(runtime)
        shutil.rmtree(cache)
        raise
    print(f"Numerical cache prepared in {perf_counter() - start:.2f} s.", flush=True)


def prepare(runtime, root, pin):
    """Prepare or reuse a verified cache inside the current managed interpreter."""
    import fcntl
    import sysconfig

    site = Path(sysconfig.get_path("purelib")).resolve()
    venv = (runtime / "venv").resolve()
    if Path(sys.prefix).resolve() != venv or not site.is_relative_to(venv):
        raise RuntimeError("Numerical cache preparation requires the managed Python interpreter.")
    if "numba" in sys.modules:
        raise RuntimeError("Numerical cache preparation requires Numba to start in isolation.")
    with (runtime / ".cache-preparation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity = _identity(runtime, pin)
        prepared = _read_receipt(runtime)
        if (prepared is None or prepared[0]["identity"] != identity
                or not prepared[0].get("artifacts")
                or not all((prepared[1] / path).is_file() for path in prepared[0]["artifacts"])):
            _prepare_generation(runtime, root, identity)
        else:
            print("Managed numerical cache is ready.", flush=True)
        hook = site / f"{HOOK_MODULE}.py"
        entry = site / f"{HOOK_MODULE}.pth"
        for path, content in ((hook, Path(__file__).read_bytes()),
                              (entry, f"import {HOOK_MODULE}; {HOOK_MODULE}.configure()\n".encode())):
            if not path.is_file() or path.read_bytes() != content:
                _atomic_write(path, content)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3])
