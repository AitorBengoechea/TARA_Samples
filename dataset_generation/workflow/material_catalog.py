"""Discover material directories and load their TOML settings."""

from pathlib import Path
import tomllib
from dataset_generation.common.identifiers import MATERIAL_COMPONENT as _COMPONENT


def _directory(path: Path) -> Path:
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Expected a regular material directory: {path}")
    return path


def material_directory(root: Path, identifier: str) -> Path:
    """Resolve a material name directly beneath the source root."""
    _directory(root)
    if not isinstance(identifier, str) or not _COMPONENT.fullmatch(identifier):
        raise ValueError(f"Invalid material identifier: {identifier!r}.")
    return _directory(root / identifier)


def discover(root: Path) -> tuple[str, ...]:
    """Discover direct material directories, never infer a library from paths."""
    _directory(root)
    return tuple(material_directory(root, path.name).name
                 for path in sorted(root.iterdir())
                 if not path.name.startswith(".") and (path.is_dir() or path.is_symlink()))


def load_configuration(root: Path, identifier: str, constructor) -> dict:
    """Read and validate a selected evaluation's configuration (no code execution)."""
    directory = material_directory(root, identifier)
    path = directory / f"{identifier}.toml"
    legacy = directory / "material.toml"
    if path != legacy and (legacy.exists() or legacy.is_symlink()):
        if path.exists() or path.is_symlink():
            raise ValueError(f"Ambiguous material configuration: {path} and {legacy}")
        path = legacy
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular material configuration: {path}")
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        if set(data) - {"material", "sampling", "sampling_provenance"}:
            raise ValueError("Unknown configuration table.")
        material = data.get("material")
        overrides = data.get("sampling", {})
        provenance = data.get("sampling_provenance", {})
        if not all(isinstance(table, dict) for table in (material, overrides, provenance)):
            raise ValueError("Expected [material], optional [sampling] and [sampling_provenance] tables.")
        if set(material) & {"sampling_overrides", "sampling_basis", "scientific_justification"}:
            raise ValueError("Sampling options must use the sampling tables.")
        if set(provenance) - {"basis", "scientific_justification"}:
            raise ValueError("Unknown sampling_provenance key.")
        return constructor(**material, sampling_overrides=overrides,
                           sampling_basis=provenance.get("basis"),
                           scientific_justification=provenance.get("scientific_justification"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid material configuration {path}: {error}") from error
