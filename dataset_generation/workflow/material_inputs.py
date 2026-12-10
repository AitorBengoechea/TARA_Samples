"""Discover and validate the configured material input paths."""
from __future__ import annotations

from pathlib import Path
from dataset_generation.common.identifiers import MATERIAL_COMPONENT
import stat

from dataset_generation import dataset_parameters as dataset
from dataset_generation.workflow import material_catalog
from dataset_generation.workflow.material_definition import discover_definitions


def _prune_missing_material_parameters() -> set[str]:
    """Remove configurations without a corresponding source directory.

    Returns
    -------
    set of str
        Names removed from the in-memory MATERIAL_PARAMETERS dictionary.

    Raises
    ------
    ValueError
        If the configuration dictionary or a material name is invalid,
        or a configured source directory is a symbolic link.
    OSError
        If a source directory cannot be inspected.
    """
    parameters = getattr(dataset, "MATERIAL_PARAMETERS", {})
    if not isinstance(parameters, dict):
        raise ValueError("MATERIAL_PARAMETERS must be a dictionary.")

    missing = set()
    for name in parameters:
        if not isinstance(name, str) or MATERIAL_COMPONENT.fullmatch(name) is None:
            raise ValueError(f"Invalid MATERIAL_PARAMETERS material name: {name!r}.")
        directory = dataset.SOURCE_MATERIALS_ROOT / name
        if directory.is_symlink():
            raise ValueError(f"Expected a regular material directory: {directory}")
        # Distinguish missing paths from access errors; never prune on an
        # unreadable filesystem. The source root is checked by the caller.
        try:
            mode = directory.stat().st_mode
        except FileNotFoundError:
            missing.add(name)
        else:
            if not stat.S_ISDIR(mode):
                missing.add(name)

    for name in sorted(missing):
        del parameters[name]
        print(
            f"WARNING: Removed {name!r} from MATERIAL_PARAMETERS for this run: "
            f"no source directory at {dataset.SOURCE_MATERIALS_ROOT / name}.",
            flush=True,
        )
    return missing


def _selected_materials() -> tuple[str, ...]:
    """Resolve selected source directories after pruning stale configurations.

    Returns
    -------
    tuple of str
        Unique directory names, sorted for automatic discovery or in the
        supplied order for explicit selection.

    Raises
    ------
    ValueError
        If the materials root, selection or a selected directory is invalid.
    """
    if dataset.SOURCE_MATERIALS_ROOT.is_symlink() or not dataset.SOURCE_MATERIALS_ROOT.is_dir():
        raise ValueError(f"Expected a source materials directory: {dataset.SOURCE_MATERIALS_ROOT}")
    root = dataset.SOURCE_MATERIALS_ROOT
    # Do not silently prune an explicit older Python definition when a flat
    # TOML definition of the same material exists.
    parameters = getattr(dataset, "MATERIAL_PARAMETERS", {})
    if isinstance(parameters, dict):
        for name in parameters:
            if isinstance(name, str) and MATERIAL_COMPONENT.fullmatch(name) and flat_definition_path(name):
                raise ValueError(f"Ambiguous Python and flat TOML definitions for {name!r}.")
    removed = _prune_missing_material_parameters()
    selection = dataset.SELECTED_MATERIALS
    if selection is None:
        flat = discover_definitions(root)
        legacy = material_catalog.discover(root)
        if set(flat) & set(legacy):
            raise ValueError("Ambiguous flat TOML and legacy material directories.")
        names = tuple(sorted((*flat, *legacy)))
    elif isinstance(selection, str):
        names = (selection,)
    elif isinstance(selection, (list, tuple)):
        names = tuple(selection)
    else:
        raise ValueError("SELECTED_MATERIALS must be None, a folder name, or a list/tuple of names.")
    if not names:
        raise ValueError(f"No material directories selected under {dataset.SOURCE_MATERIALS_ROOT}.")
    for name in names:
        if not isinstance(name, str) or MATERIAL_COMPONENT.fullmatch(name) is None:
            raise ValueError("Select materials by folder name, for example 'graphite'.")
    if len(set(names)) != len(names):
        raise ValueError("SELECTED_MATERIALS must not contain duplicate names.")
    names = tuple(name for name in names if name not in removed)
    if not names:
        raise ValueError(f"No material directories selected under {dataset.SOURCE_MATERIALS_ROOT}.")
    for name in names:
        directory = root / name
        definition = flat_definition_path(name)
        if definition is not None:
            if directory.exists() or directory.is_symlink():
                raise ValueError(f"Ambiguous flat TOML and legacy material directory for {name!r}.")
            if definition.is_symlink() or not definition.is_file():
                raise ValueError(f"Expected a regular material definition: {definition}")
        elif directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"Expected a material directory: {directory}")
    return names


def flat_definition_path(material: str) -> Path | None:
    """Return the flat declaration path if present (including invalid links).

    The reserved root material.toml never participates in discovery.
    """
    if not isinstance(material, str) or not MATERIAL_COMPONENT.fullmatch(material):
        raise ValueError("Invalid material identifier.")
    path = dataset.SOURCE_MATERIALS_ROOT / f"{material}.toml"
    return path if material != "material" and (path.exists() or path.is_symlink()) else None


def _material_templates(material: str) -> dict[str, Path]:
    """Find one or both inputs in a selected source material directory.

    Parameters
    ----------
    material : str
        Name of a validated directory under ``source_materials/``.

    Returns
    -------
    dict of str to pathlib.Path
        Template paths keyed by lowercase extension, including the leading dot.

    Raises
    ------
    ValueError
        If the material name is unsafe or the templates are missing,
        ambiguous, empty, or symbolic links.
    OSError
        If the directory or a template cannot be read.
    """
    if MATERIAL_COMPONENT.fullmatch(material) is None:
        raise ValueError("Select a material by folder name, for example 'graphite'.")
    directory = material_catalog.material_directory(dataset.SOURCE_MATERIALS_ROOT, material)
    # Require the material inputs to live in the selected directory.
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Expected a material directory: {directory}")

    entries = tuple(directory.iterdir())
    sources = {
        suffix: _check_template(entries, directory, suffix)
        for suffix in (".leapr", ".ncmat")
        if any(path.suffix.lower() == suffix for path in entries)
    }
    if not sources:
        raise ValueError(f"{directory} must contain a LEAPR or NCMAT input (or both).")
    return sources


def _check_template(entries: tuple[Path, ...], directory: Path, suffix: str) -> Path:
    """Check that one readable, nonempty template matches the extension.

    Parameters
    ----------
    entries : tuple of pathlib.Path
        Direct entries of the selected material directory.
    directory : pathlib.Path
        Material directory, used in validation messages.
    suffix : str
        Required lowercase file extension.

    Returns
    -------
    pathlib.Path
        Path to the validated template.

    Raises
    ------
    ValueError
        If the match is missing, ambiguous, empty, or is not a regular file.
    OSError
        If the template cannot be read.
    """
    matches = sorted(path for path in entries if path.suffix.lower() == suffix)
    if len(matches) != 1:
        raise ValueError(f"{directory} must contain exactly one {suffix} file. Found {len(matches)}.")
    path = matches[0]
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular template file: {path}")
    with path.open("rb") as template:
        if not template.read(1):
            raise ValueError(f"Template file is empty: {path}")
    return path
