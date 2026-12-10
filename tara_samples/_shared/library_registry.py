"""Resolve explicit library/release/file identities to verified source declarations.

The registry is maintainer-controlled data, not a discovery service. No network
access is performed here. Utilization uses the resolved HDF5 provenance instead.
"""
from dataclasses import replace
from pathlib import Path
import tomllib

from .source_inputs import ACQUISITION_FIELDS, DISTRIBUTION_FIELDS, _filename, _public_url, _string, parse_source

REGISTRY = Path(__file__).with_name("nuclear_data_libraries.toml")


def load_registry(path=None):
    with Path(REGISTRY if path is None else path).open("rb") as stream:
        data = tomllib.load(stream)
    if set(data) != {"libraries"} or not isinstance(data["libraries"], dict):
        raise ValueError("Expected a nuclear data library registry with [libraries].")
    return data["libraries"]


def resolve_source(table, *, role, base_dir, registry=None):
    """Resolve a registry reference or retain the explicit URL/path contract."""
    if not isinstance(table, dict):
        raise ValueError("Expected a scientific source table.")
    if not set(table) & {"version", "file", "local_path"}:
        return parse_source(table, base_dir=base_dir)
    if set(table) - {"library", "version", "file", "local_path"}:
        raise ValueError("Registered sources accept library, version, file and optional local_path only.")
    library = _string(table.get("library"), "library identifier")
    version = _string(table.get("version"), "library version")
    if version.casefold() == "latest":
        raise ValueError("Select an explicit registered library release, not latest.")
    filename = _filename(table.get("file"))
    registry = load_registry() if registry is None else registry
    try:
        release = registry[library]["releases"][version]
        label = _string(release["label"], "release label")
    except (KeyError, TypeError):
        raise ValueError(f"Unknown library release: {library} {version}; select an explicit registered release.") from None
    try:
        record = release["files"][role][filename]
    except (KeyError, TypeError):
        raise ValueError(f"No verified registry entry for {library} {version}/{role}/{filename}; "
                         "qualify the official file first, or use an explicit local path declaration.") from None
    if not isinstance(record, dict) or set(record) - ({"url", "sha256"} | ACQUISITION_FIELDS | DISTRIBUTION_FIELDS):
        raise ValueError("Invalid verified library file record.")
    # The record must specify an exact public locator, even when a local copy
    # is used. It is not permissible to learn the expected digest on first use.
    _public_url(record.get("url"))
    spec = parse_source(dict(record, library=label, filename=filename), base_dir=base_dir)
    local = None
    if "local_path" in table:
        path = Path(_string(table["local_path"], "local_path")).expanduser()
        local = (Path(base_dir).absolute() / path).absolute()
    return replace(spec, registry_library=library, registry_version=version, path=local)
