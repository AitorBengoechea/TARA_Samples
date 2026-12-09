"""Install the Linux/WSL TARA_Samples runtime in an isolated local directory."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / ".tara-local"
TARA_URL = "https://github.com/AitorBengoechea/TARA.git"
NJOY_URL = "https://github.com/njoy/NJOY2016.git"
# Same NJOY release as TARA's reference CI Dockerfile.
NJOY_RELEASE = "2016.78"
TOOLS = ("git", "cmake", "gcc", "g++", "gfortran", "make")


def tara_revision(root=ROOT):
    """Use the scientific source pin already maintained by the hosted workflow."""
    workflow = (root / ".github/workflows/generate-endf.yml").read_text(encoding="utf-8")
    pins = re.findall(r"^\s*TARA_REVISION:\s*([0-9a-f]{40})\s*$", workflow, re.MULTILINE)
    if len(pins) != 1:
        raise ValueError("Cannot identify exactly one TARA source pin in generate-endf.yml.")
    return pins[0]


def runtime_paths(runtime=RUNTIME):
    return runtime / "venv/bin/python", runtime / "njoy-build/njoy"


def runtime_environment(runtime=RUNTIME):
    """Keep inherited Python/pip settings and hosted provenance out of the managed runtime."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("PYTHON", "PIP_", "TARA_SAMPLES_RUNTIME_"))
           and key not in ("TARA_SAMPLES_TARA_COMMIT", "NJOY_EXEC", "TARA_NJOY_EXEC", "VIRTUAL_ENV")}
    env["PATH"] = str(runtime / "venv/bin") + os.pathsep + env.get("PATH", os.defpath)
    env["VIRTUAL_ENV"] = str(runtime / "venv")
    env["MPLBACKEND"] = "Agg"
    return env


def _verify_installed_tara(python, pin, runtime):
    """Check managed TARA's pinned VCS receipt and installed Python source bytes.

    Parameters
    ----------
    python : pathlib.Path
        Interpreter in the managed virtual environment.
    pin : str
        Expected full TARA commit ID.
    runtime : pathlib.Path
        Root of the managed runtime providing the isolated environment.

    Raises
    ------
    ValueError
        If the distribution identity or recorded source hashes do not match.
    """
    probe = """
import base64
import hashlib
from importlib.metadata import distribution
import json
import sys

dist = distribution("tara")
install = json.loads(dist.read_text("direct_url.json") or "{}")
if install.get("vcs_info", {}).get("commit_id") != sys.argv[1]:
    sys.exit("Installed TARA commit does not match the reference pin")
sources = [file for file in dist.files or () if file.suffix == ".py"]
if not sources:
    sys.exit("Installed TARA source hashes are unavailable")
for file in sources:
    if file.hash is None:
        sys.exit(f"Installed TARA source hash is unavailable: {file}")
    with file.locate().open("rb") as stream:
        actual = hashlib.file_digest(stream, file.hash.mode).digest()
    encoded = base64.urlsafe_b64encode(actual).rstrip(b"=").decode("ascii")
    if encoded != file.hash.value:
        sys.exit(f"Installed TARA source changed: {file}")
"""
    result = subprocess.run(
        [str(python), "-I", "-B", "-c", probe, pin],
        env=runtime_environment(runtime), capture_output=True, text=True,
    )
    if result.returncode:
        # Keep interpreter tracebacks and environment paths out of the launcher message.
        detail = result.stderr.strip().splitlines()
        raise ValueError(detail[-1] if detail else "Cannot verify the installed TARA distribution")


def _njoy_sha256(njoy):
    """Return the SHA-256 digest of the installed NJOY executable."""
    with njoy.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def installed_runtime(root=ROOT, runtime=RUNTIME):
    """Return managed executables, or None if no installation has been attempted."""
    if not runtime.exists() and not runtime.is_symlink():
        return None
    try:
        record = json.loads((runtime / "installed.json").read_text(encoding="utf-8"))
        pin = tara_revision(root)
        if record["tara_commit"] != pin or record["njoy_release"] != NJOY_RELEASE:
            raise ValueError("Runtime pins have changed.")
        python, njoy = runtime_paths(runtime)
        for path in (python, njoy):
            if not path.is_file() or not os.access(path, os.X_OK):
                raise ValueError(f"Missing executable: {path}")
        _verify_installed_tara(python, pin, runtime)
        if "njoy_sha256" in record and _njoy_sha256(njoy) != record["njoy_sha256"]:
            raise ValueError("Managed NJOY executable changed.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"Managed runtime is incomplete or incompatible: {error}. "
                           "Move .tara-local aside and run python -m tara_samples.local.setup_local again, "
                           "or launch with --active-env to use your own installation.") from error
    return python, njoy


def _prepare_numerical_cache(python, root, runtime, pin):
    """Prepare the optional numerical cache in a clean managed Python process."""
    env = {key: value for key, value in runtime_environment(runtime).items()
           if not key.startswith("NUMBA_")}
    # Skip auto-selection in the preparation process, which stages its own cache.
    env["NUMBA_CACHE_DIR"] = ""
    script = Path(__file__).with_name("numerical_cache.py").resolve()
    try:
        subprocess.run([str(python), "-I", "-B", str(script), str(runtime), str(root), pin],
                       cwd=root, env=env, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("Numerical cache preparation failed. Rerun setup to retry "
                           "with the verified runtime.") from error


def _python_candidates():
    """Prefer the current interpreter, then versioned Python executables on PATH."""
    if sys.version_info >= (3, 13):
        yield sys.executable
    names = {"python3.13"}
    for directory in os.get_exec_path():
        try:
            entries = os.listdir(directory or os.curdir)
        except OSError:
            continue
        for name in entries:
            match = re.fullmatch(r"python3\.(\d+)", name)
            if match and int(match.group(1)) >= 13:
                names.add(name)
    for name in (*sorted(names, key=lambda name: int(name.split(".")[1])), "python3", "python"):
        yield shutil.which(name)


def _scientific_python():
    """Find an installed Python >=3.13 with venv and ensurepip support."""
    probe = 'import sys, venv, ensurepip; print(*sys.version_info[:2], sep=".")'
    seen = set()
    for candidate in _python_candidates():
        if not candidate:
            continue
        # Keep the executable's own path (including virtual-environment symlinks).
        executable = os.path.abspath(candidate)
        if executable in seen:
            continue
        seen.add(executable)
        try:
            result = subprocess.run([executable, "-I", "-c", probe],
                                    capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired, UnicodeError):
            continue
        match = re.fullmatch(r"(\d+)\.(\d+)", result.stdout.strip())
        if result.returncode == 0 and match and tuple(map(int, match.groups())) >= (3, 13):
            return executable
    raise RuntimeError("No compatible scientific Python found. Install Python 3.13 or newer "
                       "with venv and ensurepip support and make it available on PATH, "
                       "or run setup directly with that interpreter. "
                       "You do not need to change your default Python.")


def setup(root=ROOT, runtime=RUNTIME):
    """Build the pinned runtime or prepare the cache for a verified installation."""
    if sys.platform != "linux":
        raise RuntimeError("Automated installation currently supports Linux and WSL only.")
    if sys.version_info < (3, 11):
        raise RuntimeError("Run setup with Python 3.11 or newer.")
    pin = tara_revision(root)
    managed = installed_runtime(root, runtime)
    if managed is not None:
        print("Managed runtime already installed. Checking the numerical cache.", flush=True)
        _prepare_numerical_cache(managed[0], root, runtime, pin)
        return
    missing = [tool for tool in TOOLS if shutil.which(tool) is None]
    if missing:
        raise RuntimeError("Install the missing system tools first: " + ", ".join(missing))
    scientific_python = _scientific_python()
    # Never overwrite an existing runtime or touch a sibling TARA checkout.
    runtime.mkdir(exist_ok=False)
    python, njoy = runtime_paths(runtime)
    env = runtime_environment(runtime)

    def run(*args, capture=False):
        result = subprocess.run([str(arg) for arg in args], cwd=root, env=env,
                                check=True, text=True, capture_output=capture)
        return result.stdout.strip() if capture else None

    print(f"[1/4] Create isolated Python environment using {scientific_python}", flush=True)
    run(scientific_python, "-I", "-m", "venv", runtime / "venv")
    print("[2/4] Install pinned TARA and scientific dependencies", flush=True)
    run(python, "-I", "-m", "pip", "--isolated", "--require-virtualenv", "install",
        f"tara[plot] @ git+{TARA_URL}@{pin}")
    run(python, "-I", "-m", "pip", "--isolated", "check")
    print("[3/4] Build NJOY " + NJOY_RELEASE, flush=True)
    source, build = runtime / "njoy-source", runtime / "njoy-build"
    run("git", "clone", "--depth", "1", "--branch", NJOY_RELEASE, NJOY_URL, source)
    njoy_commit = run("git", "-C", source, "rev-parse", "HEAD", capture=True)
    run("cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release")
    run("cmake", "--build", build, "--parallel", "2")
    if not njoy.is_file() or not os.access(njoy, os.X_OK):
        raise RuntimeError(f"NJOY build did not produce the expected executable: {njoy}")
    print("[4/4] Verify runtime imports and record installed versions", flush=True)
    # The same entry points that launch.py checks, without needing the dataset or base ENDF yet.
    probe = '''import json, sys
from importlib import import_module
from importlib.metadata import distribution
from tara_samples.local.launch import TARA_APIS
import numpy, tables
for module, name in TARA_APIS:
    if not callable(getattr(import_module(module), name)):
        raise TypeError(f"{module}.{name} is not callable")
from processing.backends.njoy_executable import resolve_njoy_executable
resolve_njoy_executable(sys.argv[2])
record = json.loads(distribution("tara").read_text("direct_url.json") or "{}")
if record.get("vcs_info", {}).get("commit_id") != sys.argv[1]:
    raise RuntimeError("Installed TARA commit does not match the reference pin")
'''
    run(python, "-E", "-s", "-c", probe, pin, njoy)
    _verify_installed_tara(python, pin, runtime)
    freeze = run(python, "-I", "-m", "pip", "--isolated", "freeze", capture=True)
    (runtime / "requirements-installed.txt").write_text(freeze + "\n", encoding="utf-8")
    record = {"tara_commit": pin, "njoy_release": NJOY_RELEASE, "njoy_commit": njoy_commit,
              "njoy_sha256": _njoy_sha256(njoy)}
    # Keep the verified runtime available for retry if optional cache preparation fails.
    (runtime / "installed.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("Preparing the managed numerical cache", flush=True)
    _prepare_numerical_cache(python, root, runtime, pin)
    print("Local runtime installed. Launch with python -m tara_samples.local.launch --base-endf /path/to/C12.endf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        setup()
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"Local setup failed: {error}", file=sys.stderr)
        if not (RUNTIME / "installed.json").is_file():
            print("If setup created .tara-local, move it aside before retrying.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
