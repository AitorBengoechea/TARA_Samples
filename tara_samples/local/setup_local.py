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

from . import numerical_cache


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / ".tara-local"
TARA_URL = "https://github.com/AitorBengoechea/TARA.git"
NJOY_URL = "https://github.com/njoy/NJOY2016.git"
# Same NJOY release as TARA's reference CI Dockerfile.
NJOY_RELEASE = "2016.78"
TOOLS = ("git", "cmake", "gcc", "g++", "gfortran", "make")


def tara_revision(root=ROOT):
    """Resolve official TARA main once, before changing the environment."""
    result = subprocess.run(
        ["git", "ls-remote", "--exit-code", TARA_URL, "refs/heads/main"],
        cwd=root, check=True, stdout=subprocess.PIPE, text=True, timeout=60,
    )
    match = re.fullmatch(r"([0-9a-f]{40})\s+refs/heads/main", result.stdout.strip())
    if match is None or match[1] == "0" * 40:
        raise ValueError("Cannot resolve exactly one TARA main revision.")
    return match[1]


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
    """Check managed TARA's VCS receipt and installed Python source bytes.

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
from pathlib import Path

if Path(sys.prefix).resolve() != Path(sys.argv[3]).resolve():
    sys.exit("Installed TARA is not in the managed virtual environment")
dist = distribution("tara")
install = json.loads(dist.read_text("direct_url.json") or "{}")
vcs = install.get("vcs_info", {})
if install.get("url") != sys.argv[2] or vcs.get("vcs") != "git":
    sys.exit("Installed TARA does not come from the official Git repository")
if vcs.get("commit_id") != sys.argv[1]:
    sys.exit("Installed TARA commit does not match the expected revision")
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
        [str(python), "-I", "-B", "-c", probe, pin, TARA_URL, str(runtime / "venv")],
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


def _runtime_record(runtime):
    """Check reusable executables and NJOY provenance, even during a TARA update."""
    record = json.loads((runtime / "installed.json").read_text(encoding="utf-8"))
    if record["njoy_release"] != NJOY_RELEASE:
        raise ValueError("Managed NJOY release has changed.")
    if not re.fullmatch(r"[0-9a-f]{40}", record["njoy_commit"]):
        raise ValueError("Invalid managed NJOY source revision.")
    for path in runtime_paths(runtime):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"Missing executable: {path}")
    if "njoy_sha256" in record and _njoy_sha256(runtime_paths(runtime)[1]) != record["njoy_sha256"]:
        raise ValueError("Managed NJOY executable changed.")
    return record


def _incomplete_runtime(error):
    return RuntimeError(f"Managed runtime is incomplete or incompatible: {error}. "
                        "Run python -m tara_samples.local.setup_local to update or repair TARA. "
                        "If the runtime or NJOY is incomplete, move .tara-local aside before setup. "
                        "Or launch with --active-env to use your own installation.")


def installed_runtime(root=ROOT, runtime=RUNTIME):
    """Verify the installed snapshot offline, never resolve or update main at launch."""
    if not runtime.exists() and not runtime.is_symlink():
        return None
    try:
        record = _runtime_record(runtime)
        pin = record["tara_commit"]
        if not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{40}", pin):
            raise ValueError("TARA installation or update is incomplete.")
        python, njoy = runtime_paths(runtime)
        _verify_installed_tara(python, pin, runtime)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _incomplete_runtime(error) from error
    return python, njoy


def _write_record(runtime, record):
    """Publish the runtime receipt only as a complete atomic file."""
    numerical_cache._atomic_write(runtime / "installed.json", (json.dumps(record, indent=2) + "\n").encode())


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
    """Install or update to the current TARA main; reuse an unchanged runtime."""
    if sys.platform != "linux":
        raise RuntimeError("Automated installation currently supports Linux and WSL only.")
    if sys.version_info < (3, 11):
        raise RuntimeError("Run setup with Python 3.11 or newer.")
    pin = tara_revision(root)
    print(f"TARA main revision: {pin}", flush=True)
    python, njoy = runtime_paths(runtime)
    env = runtime_environment(runtime)
    existing = runtime.exists() or runtime.is_symlink()

    def run(*args, capture=False):
        result = subprocess.run([str(arg) for arg in args], cwd=root, env=env,
                                check=True, text=True, capture_output=capture)
        return result.stdout.strip() if capture else None

    if existing:
        try:
            record = _runtime_record(runtime)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise _incomplete_runtime(error) from error
        if record.get("tara_commit") == pin:
            try:
                _verify_installed_tara(python, pin, runtime)
            except ValueError:
                # Explicit setup can repair a changed or manually replaced TARA.
                pass
            else:
                print("Managed runtime already current. Checking the numerical cache.", flush=True)
                _prepare_numerical_cache(python, root, runtime, pin)
                return
        if runtime.is_symlink() or (runtime / "venv").is_symlink():
            raise _incomplete_runtime("Refusing to update a linked managed runtime")
        if "njoy_sha256" not in record:
            raise _incomplete_runtime("Cannot preserve an older NJOY build without its recorded checksum")
        njoy_commit = record["njoy_commit"]
        print("Updating TARA in the managed runtime; retaining verified NJOY.", flush=True)
        # Invalidate the old startup cache (including hooks from older setups) and
        # mark the runtime incomplete before any in-place Python package changes.
        (runtime / numerical_cache.RECEIPT).unlink(missing_ok=True)
        _write_record(runtime, {**record, "tara_commit": None})
    else:
        missing = [tool for tool in TOOLS if shutil.which(tool) is None]
        if missing:
            raise RuntimeError("Install the missing system tools first: " + ", ".join(missing))
        scientific_python = _scientific_python()
        # Never overwrite an existing runtime or touch a sibling TARA checkout.
        runtime.mkdir(exist_ok=False)
        print(f"[1/4] Create isolated Python environment using {scientific_python}", flush=True)
        run(scientific_python, "-I", "-m", "venv", runtime / "venv")

    print("[2/4] Install current TARA and scientific dependencies", flush=True)
    install = (python, "-I", "-m", "pip", "--isolated", "--require-virtualenv", "install")
    requirement = f"tara[plot] @ git+{TARA_URL}@{pin}"
    run(*install, "--upgrade", requirement)
    try:
        _verify_installed_tara(python, pin, runtime)
    except ValueError:
        if not existing:
            raise
        # Pip may keep an installed VCS distribution with the same version even
        # when its commit differs. Replace TARA only; dependencies were resolved above.
        run(*install, "--force-reinstall", "--no-deps", requirement)
        _verify_installed_tara(python, pin, runtime)
        run(*install, "--upgrade", requirement)
    run(python, "-I", "-m", "pip", "--isolated", "check")
    if not existing:
        print("[3/4] Build NJOY " + NJOY_RELEASE, flush=True)
        source, build = runtime / "njoy-source", runtime / "njoy-build"
        run("git", "clone", "--depth", "1", "--branch", NJOY_RELEASE, NJOY_URL, source)
        njoy_commit = run("git", "-C", source, "rev-parse", "HEAD", capture=True)
        run("cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release")
        run("cmake", "--build", build, "--parallel", "2")
        if not njoy.is_file() or not os.access(njoy, os.X_OK):
            raise RuntimeError(f"NJOY build did not produce the expected executable: {njoy}")
    elif _njoy_sha256(njoy) != record["njoy_sha256"]:
        raise RuntimeError("Managed NJOY executable changed during TARA update.")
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
    raise RuntimeError("Installed TARA commit does not match the expected revision")
'''
    run(python, "-E", "-s", "-c", probe, pin, njoy)
    _verify_installed_tara(python, pin, runtime)
    freeze = run(python, "-I", "-m", "pip", "--isolated", "freeze", capture=True)
    (runtime / "requirements-installed.txt").write_text(freeze + "\n", encoding="utf-8")
    record = {"tara_commit": pin, "njoy_release": NJOY_RELEASE, "njoy_commit": njoy_commit,
              "njoy_sha256": _njoy_sha256(njoy)}
    # Keep the verified runtime available for retry if optional cache preparation fails.
    _write_record(runtime, record)
    print("Preparing the managed numerical cache", flush=True)
    _prepare_numerical_cache(python, root, runtime, pin)
    print("Local runtime ready. Launch with python -m tara_samples.local.launch --base-endf /path/to/C12.endf")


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
