"""Flat material declarations for GEN-01; no source acquisition or scientific I/O."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tomllib

from dataset_generation.common.identifiers import MATERIAL_COMPONENT
from dataset_generation.dataset_parameters import material_parameters
from tara_samples._shared.source_inputs import ROLES, SourceSpec
from tara_samples._shared.library_registry import load_registry, resolve_source


@dataclass(frozen=True)
class MaterialDefinition:
    material_id: str
    parameters: dict
    sources: dict[str, SourceSpec]
    configuration_sha256: str


def _identifier(path):
    identifier = path.stem
    if path.suffix != ".toml" or not MATERIAL_COMPONENT.fullmatch(identifier):
        raise ValueError("Expected a portable material identifier followed by .toml.")
    if identifier == "material":
        raise ValueError("material.toml is reserved for the configuration template.")
    return identifier


def discover_definitions(root):
    """List direct flat definitions, excluding the reserved template and hidden files.

    Legacy material directories are not interpreted by this new reader. The
    production migration must explicitly handle old and new layouts.
    """
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a regular material definitions directory.")
    definitions = []
    for path in sorted(root.iterdir()):
        if path.name.startswith(".") or path.name == "material.toml" or path.suffix != ".toml":
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular material definition: {path.name}")
        definitions.append(_identifier(path))
    return tuple(definitions)


def load_definition(path):
    """Validate source declarations and reuse the current scientific constructor."""
    path = Path(path)
    identifier = _identifier(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular material definition file.")
    contents = path.read_bytes()
    data = tomllib.loads(contents.decode("utf-8"))
    if set(data) - {"material", "sources", "sampling", "sampling_provenance"}:
        raise ValueError("Unknown material definition table.")
    material, tables = data.get("material"), data.get("sources")
    sampling, provenance = data.get("sampling", {}), data.get("sampling_provenance", {})
    if not all(isinstance(table, dict) for table in (material, tables, sampling, provenance)):
        raise ValueError("Expected [material], [sources] and optional sampling tables.")
    if set(material) - {"material_state", "atom_label", "reference_format", "temperature_k",
                        "reference_temperature_k", "secondary_label"}:
        raise ValueError("Unknown material key; source libraries belong in [sources].")
    if set(provenance) - {"basis", "scientific_justification"}:
        raise ValueError("Unknown sampling_provenance key.")
    if set(tables) - ROLES or "neutron_endf" not in tables or not set(tables) & {"leapr", "ncmat"}:
        raise ValueError("Declare neutron_endf and at least one LEAPR or NCMAT source.")
    # One registry snapshot per definition, loaded only for registered sources.
    registry = load_registry() if any(isinstance(table, dict) and set(table) & {"version", "file", "local_path"}
                                      for table in tables.values()) else None
    sources = {role: resolve_source(table, role=role, base_dir=path.parent, registry=registry)
               for role, table in tables.items()}
    formats = set(sources) & {"leapr", "ncmat"}
    # Existing backend adapters require these suffixes on their input paths.
    for role in formats:
        if Path(sources[role].filename).suffix.lower() != "." + role:
            raise ValueError(f"Source filename for {role} must end in .{role}.")
    chosen = material.get("reference_format")
    if chosen is None and len(formats) == 1:
        chosen = next(iter(formats))
    if chosen not in ("leapr", "ncmat") or chosen not in formats:
        raise ValueError("Select an available reference_format; required when both formats exist.")
    if material.get("reference_temperature_k") is not None and "leapr" not in formats:
        raise ValueError("reference_temperature_k requires a LEAPR source.")
    fields = dict(material, reference_format=chosen)
    try:
        parameters = material_parameters(
            **fields, nuclear_data_library=sources[chosen].library,
            source_libraries={role: sources[role].library for role in sorted(formats)},
            sampling_overrides=sampling, sampling_basis=provenance.get("basis"),
            scientific_justification=provenance.get("scientific_justification"))
    except TypeError as error:
        raise ValueError(f"Incomplete material declaration: {error}") from error
    # Bind resolved identities (including registry entries) to the private HPC
    # receipt; unrelated registry edits do not invalidate a queued run.
    identity = hashlib.sha256(contents)
    if registry is not None:
        resolved = {role: asdict(spec) for role, spec in sources.items()}
        identity.update(json.dumps(resolved, sort_keys=True, default=str).encode("utf-8"))
    return MaterialDefinition(identifier, parameters, sources, identity.hexdigest())
