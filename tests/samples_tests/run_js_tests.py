"""Run the browser adapter tests using a verified, locally cached Node release."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".tara-local" / "test-runtime"
NODE_VERSION = "24.23.0"
# Official release archive hashes: https://nodejs.org/en/blog/release/v24.23.0
ARCHIVES = {
    "x86_64": ("x64", "2fc22187ff0f84142061112bb34fa8e1f5161172f0735b8aa98ba45917fa2369"),
    "aarch64": ("arm64", "2887a787e600588c0bac69748f8544b5627aff1e6957634225e6f59940297d7b"),
}


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _archive(cache):
    """Fetch only the pinned archive, or reuse its verified local copy."""
    if sys.platform != "linux" or platform.machine() not in ARCHIVES:
        raise RuntimeError("Managed JavaScript tests support Linux/WSL x86-64 and ARM64.")
    arch, expected = ARCHIVES[platform.machine()]
    stem = f"node-v{NODE_VERSION}-linux-{arch}"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f"{stem}.tar.xz"
    if not archive.exists():
        url = f"https://nodejs.org/dist/v{NODE_VERSION}/{archive.name}"
        print(f"Downloading {url}", flush=True)
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            incoming = Path(directory) / archive.name
            with urlopen(url, timeout=120) as response, incoming.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if _sha256(incoming) != expected:
                raise ValueError("Downloaded Node.js archive SHA-256 mismatch.")
            os.replace(incoming, archive)
    if _sha256(archive) != expected:
        raise ValueError(f"Node.js cache SHA-256 mismatch: {archive}. Move it aside and retry.")
    return archive, stem


def run(cache=CACHE):
    """Execute only the verified Node binary; never fall back to the system PATH."""
    archive, stem = _archive(cache)
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        node = Path(directory) / "node"
        # Extract one regular file, not archive paths, links or npm packages.
        with tarfile.open(archive, "r:xz") as bundle:
            member = bundle.getmember(f"{stem}/bin/node")
            if not member.isfile():
                raise ValueError("Node.js archive does not contain a regular executable.")
            with bundle.extractfile(member) as source, node.open("wb") as target:
                shutil.copyfileobj(source, target)
        node.chmod(0o700)
        env = {key: value for key, value in os.environ.items() if not key.startswith("NODE_")}
        version = subprocess.run([str(node), "--version"], env=env, check=True,
                                 capture_output=True, text=True).stdout.strip()
        if version != f"v{NODE_VERSION}":
            raise ValueError(f"Unexpected Node.js version: {version}")
        print(f"Managed Node.js: {version}", flush=True)
        return subprocess.run([str(node), "--test", "tests/samples_tests/test_request_backend.mjs"],
                              cwd=ROOT, env=env).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Separate cache for lightweight CI runners")
    args = parser.parse_args()
    try:
        if args.cache is None and not (CACHE.parent / "installed.json").is_file():
            raise RuntimeError("Install the managed scientific runtime first, or specify --cache for CI.")
        return run(args.cache.resolve() if args.cache is not None else CACHE)
    except (OSError, ValueError, RuntimeError, tarfile.TarError, KeyError,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"JavaScript validation failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
