"""Build a lightweight catalog of individual compact material datasets."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import suppress
import json
import os
from pathlib import Path
import tempfile
from dataset_generation.common.identifiers import MATERIAL_COMPONENT
import tables
from dataset_generation.persistence.inspection import inspect_dataset as _dataset_summary


def _material_entry(path: Path, *, required: bool = False) -> dict | None:
    """Inspect one compact file for the catalog.

    Parameters
    ----------
    path : pathlib.Path
        Candidate compact dataset.
    required : bool, optional
        Propagate inspection failure for a selected publication output.

    Returns
    -------
    dict or None
        Catalog entry, or None for an unusable optional file.

    Raises
    ------
    RuntimeError
        If a required file cannot be catalogued.
    """
    try:
        return {"material_id": path.stem, **_dataset_summary(path, path.stem)}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError,
            tables.HDF5ExtError, tables.NoSuchNodeError) as error:
        if required:
            raise RuntimeError(f"Cannot catalogue selected material {path.stem}: {error}") from error
        print(f"Manifest: {path.name} unavailable: {error}", flush=True)
        return None


def write_manifest(root: Path, *, required_materials: Iterable[str] = ()) -> Path:
    """Atomically refresh the catalog from direct schema-6 .h5 files only.

    Parameters
    ----------
    root : pathlib.Path
        Published materials directory. Old material subdirectories are ignored.
    required_materials : iterable of str, optional
        Selected publication outputs that must appear in the new catalog.
        Manual refreshes leave this empty and skip unusable files.

    Returns
    -------
    pathlib.Path
        Path to the published manifest.json.

    Raises
    ------
    RuntimeError
        If a selected publication output is absent or unusable.
    """
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a materials directory: {root}")
    paths = sorted(path for path in root.glob("*.h5")
                   if not path.is_symlink() and path.is_file()
                   and MATERIAL_COMPONENT.fullmatch(path.stem))
    required = set(required_materials)
    entries = [_material_entry(path, required=path.stem in required) for path in paths]
    materials = [entry for entry in entries if entry is not None]
    missing = required.difference(entry["material_id"] for entry in materials)
    if missing:
        raise RuntimeError(f"Missing selected materials in catalogue: {', '.join(sorted(missing))}")
    catalog = {"materials": materials}
    destination = root / "manifest.json"
    if destination.is_symlink() or (destination.exists() and not destination.is_file()):
        raise ValueError(f"Expected a regular manifest file: {destination}")
    # Stage in the same filesystem so readers never see partially written JSON.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root,
                                         prefix=".manifest-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(catalog, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, destination)
    except BaseException:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
        raise
    return destination
