"""Check the public HDF5 catalogue and strictly validate new dataset bytes.

Unchanged historical schema-6 files retain their readable storage contract.
This read-only check neither updates the manifest nor executes TARA. A Git
baseline is required for publication checks, including uncommitted replacements.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import tables

from dataset_generation.persistence.inspection import inspect_dataset
from tools.update_materials_readme import material_ids

_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError,
           tables.HDF5ExtError, tables.NoSuchNodeError)


def _git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True)
    if result.returncode:
        raise ValueError(f"Git {' '.join(args)} failed: {os.fsdecode(result.stderr).strip()}")
    return result.stdout


def _base_files(root, base):
    """Read exact baseline blob identities, without downloading file contents."""
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", base):
        raise ValueError("Publication baseline must be a full Git commit hash.")
    if _git(root, "rev-parse", "--verify", base + "^{commit}").strip().decode() != base:
        raise ValueError("Publication baseline must identify an exact commit.")
    previous = {}
    for row in _git(root, "ls-tree", "--full-tree", "-r", "-z", base, "--", "materials/").split(b"\0"):
        if not row:
            continue
        header, path = row.split(b"\t", 1)
        mode, kind, oid = header.split()
        if kind == b"blob" and mode in (b"100644", b"100755"):
            previous[os.fsdecode(path)] = oid.decode()
    return previous


def _inventory(materials):
    """Reject hidden/nested publication candidates and linked public paths."""
    if materials.is_symlink() or not materials.is_dir():
        raise ValueError("Expected a regular public materials directory.")
    files = {}

    def fail(error):
        raise error

    for directory, dirs, names in os.walk(materials, onerror=fail, followlinks=False):
        for name in sorted(dirs + names):
            path = Path(directory) / name
            if path.is_symlink():
                raise ValueError(f"Symbolic link in public materials: {path}.")
            if path.suffix.lower() != ".h5":
                continue
            if (path.parent != materials or path.suffix != ".h5"
                    or not path.is_file() or path.name.startswith(".")):
                raise ValueError(f"Expected a regular, direct public .h5 file: {path}.")
            files[path.stem] = path
    return files


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def check_collection(root, *, base=None):
    """Return material validation modes; fail on any catalogue or dataset error.

    A non-None base identifies the exact previously accepted Git tree. A new
    filename or different file bytes require strict DATA-01 inspection. Hash
    the actual working file, not just HEAD, to include unstaged/new datasets.
    Without a base, only catalogue consistency and legacy structure are checked.
    """
    root = Path(root).resolve()
    materials = root / "materials"
    files = _inventory(materials)
    manifest = materials / "manifest.json"
    if not manifest.is_file():
        raise ValueError("Missing public materials/manifest.json.")
    entries = json.loads(manifest.read_text(encoding="utf-8"))["materials"]
    ids = material_ids(entries)
    missing = sorted(set(ids) - files.keys())
    extra = sorted(files.keys() - set(ids))
    if missing or extra:
        raise ValueError(f"Public catalogue/file mismatch: missing HDF5={missing}; unlisted HDF5={extra}.")
    previous = None if base is None else _base_files(root, base)
    modes = {}
    for identifier, entry in zip(ids, entries):
        path = files[identifier]
        relative = path.relative_to(root).as_posix()
        strict = previous is not None and (
            previous.get(relative) != _git(root, "hash-object", "--no-filters", "--", relative).strip().decode())
        try:
            expected = {"material_id": identifier, **inspect_dataset(path, identifier, for_publication=strict)}
            if _canonical(expected) != _canonical(entry):
                fields = sorted(key for key in expected.keys() | entry.keys()
                                if key not in expected or key not in entry
                                or _canonical(expected[key]) != _canonical(entry[key]))
                raise ValueError(f"Manifest differs from HDF5: {', '.join(fields)}.")
        except _ERRORS as error:
            raise ValueError(f"{relative}: {error}") from error
        modes[identifier] = "publication" if strict else "catalogue"
    return modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base", help="Exact previous Git commit for changed-dataset validation")
    mode.add_argument("--catalogue-only", action="store_true", help="Explicit maintenance check, not new publication acceptance")
    args = parser.parse_args()
    try:
        modes = check_collection(Path(__file__).resolve().parents[1], base=args.base)
    except _ERRORS as error:
        parser.exit(1, f"Material publication check FAILED: {error}\n")
    if args.catalogue_only:
        print("Catalogue-only maintenance: no changed-dataset publication qualification.", flush=True)
    for identifier, mode in modes.items():
        print(f"{identifier}: {mode} validation PASS", flush=True)
    print(f"Public catalogue PASS: {len(modes)} datasets; "
          f"{sum(mode == 'publication' for mode in modes.values())} strict publication checks.", flush=True)


if __name__ == "__main__":
    main()
