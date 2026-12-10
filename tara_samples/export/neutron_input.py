"""Resolve the exact neutron evaluation needed by the mandatory ACE check.

Only trusted published dataset metadata can supply a download URL. The public
Pages simulation never invokes this module. Thermal reconstruction does not
need the original source files.
"""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from .. import dataset
from .._shared.source_inputs import ACQUISITION_FIELDS, DISTRIBUTION_FIELDS, REGISTRY_FIELDS, SourceSpec, acquire_sources, validate_external_sources


@dataclass(frozen=True)
class ResolvedNeutron:
    """An ACE input path and observed acquisition provenance (if declared)."""
    path: Path
    provenance: dict | None
    plan_binding: tuple[str, str, str] | None = None


def expected_source(metadata):
    """Return the validated neutron source declaration, or None for legacy data."""
    sources = validate_external_sources(metadata)
    return None if sources is None else sources["neutron_endf"]


def source_spec(metadata, base_endf=None):
    """Validate the requested route without downloading or opening source files."""
    record = expected_source(metadata)
    if record is None:
        if base_endf is None:
            raise ValueError("Historical dataset has no neutron ENDF source declaration; supply --base-endf.")
        return None
    if base_endf is None and "url" not in record:
        raise ValueError("Dataset requires the recorded local neutron ENDF; supply --base-endf.")
    return SourceSpec(library=record["nuclear_data_library"], filename=record["filename"],
                      sha256=record["sha256"],
                      **{key: record[key] for key in REGISTRY_FIELDS | DISTRIBUTION_FIELDS if key in record},
                      **({key: record[key] for key in {"url"} | ACQUISITION_FIELDS if key in record} if base_endf is None else
                         {"path": Path(base_endf).expanduser().absolute()}))


@contextmanager
def resolve(metadata, base_endf=None, *, parent=None):
    """Keep the verified new-format snapshot alive for all caller operations.

    Historical files retain the explicit local-path contract and ACE input
    digest checks. No unrecorded library or expected digest is invented.
    """
    spec = source_spec(metadata, base_endf)
    if spec is None:
        path = Path(base_endf).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Base neutron ENDF file does not exist: {path}.")
        yield ResolvedNeutron(path, None)
        return
    with acquire_sources({"neutron_endf": spec}, parent=parent) as acquired:
        source = acquired["neutron_endf"]
        yield ResolvedNeutron(source.path, source.provenance())


def metadata_for_plan(plan):
    """Read the selected HDF5 metadata, bound to the exact selection-plan bytes."""
    import tables

    path = dataset._dataset_path(plan["material"])
    with tables.open_file(path, mode="r") as data:
        metadata, identity = dataset._dataset_metadata(
            data, plan["material"], plan["temperature_k"], "njoy")
    if identity != plan["dataset_id"] or dataset._sha256(path) != plan["dataset_sha256"]:
        raise ValueError("The dataset changed after selection.")
    return metadata


@contextmanager
def resolve_for_plan(plan, base_endf=None, *, legacy_base_endf=None, parent=None):
    """Resolve from the selection-bound dataset, not an untrusted request URL."""
    if base_endf is not None and legacy_base_endf is not None:
        raise ValueError("Specify either an explicit base ENDF or a historical fallback, not both.")
    metadata = metadata_for_plan(plan)
    if expected_source(metadata) is None and base_endf is None:
        base_endf = legacy_base_endf
    with resolve(metadata, base_endf, parent=parent) as resolved:
        yield replace(resolved, plan_binding=plan_binding(plan))


def plan_binding(plan):
    """The selection plan identifies the dataset whose source was resolved."""
    return plan["material"], plan["dataset_id"], plan["dataset_sha256"]


def validate_ace_source(metadata, provenance, digest):
    """Bind actual acquisition provenance to the declared source and ACE digest.

    This is also the read-only staged-publication check. Legacy receipts do
    not acquire a fictional declared source identity.
    """
    record = expected_source(metadata)
    if record is None:
        if provenance is not None:
            raise ValueError("Unexpected neutron source provenance for a historical dataset.")
        return
    if not isinstance(provenance, dict):
        raise ValueError("Missing neutron ENDF acquisition provenance.")
    mode = provenance.get("acquisition")
    fields = {"filename", "nuclear_data_library", "sha256", "acquisition"} | (set(record) & (REGISTRY_FIELDS | DISTRIBUTION_FIELDS))
    if mode == "remote":
        locator = {"url"} | (set(record) & ACQUISITION_FIELDS)
        fields.update(locator)
        if ("url" not in record
                or any(provenance.get(key) != record[key] for key in locator)):
            raise ValueError("Neutron ENDF source URL or archive locator differs from dataset provenance.")
    if (mode not in ("remote", "local") or set(provenance) != fields
            or any(provenance.get(key) != record[key] for key in
                   {"filename", "nuclear_data_library", "sha256"} | (set(record) & (REGISTRY_FIELDS | DISTRIBUTION_FIELDS)))
            or digest != record["sha256"]):
        raise ValueError("Neutron ENDF source or ACE digest differs from dataset provenance.")
