"""Bind flat material declarations to verified run-lifetime source snapshots."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

from tara_samples._shared.source_inputs import (
    EXTERNAL_SOURCES_VERSION, acquire_sources, remote_location, registry_identity, validate_external_sources,
)


class PreparedTemplates(dict):
    """Existing extension-to-path interface plus separately owned source identity.

    Only LEAPR/NCMAT are passed to scientific adapters. The base neutron ENDF
    is acquired to establish its identity for future ACE processing; it is
    not used as a reconstruction input or a new generator acceptance check.
    """

    def __init__(self, definition, acquired):
        super().__init__(("." + role, source.path) for role, source in acquired.items()
                         if role != "neutron_endf")
        self.definition = definition
        self.acquired = acquired
        self.records = {role: dict(source.provenance(),
                                  acquisition="local" if definition.sources[role].path is not None else "remote")
                        for role, source in acquired.items()}
        # Staged sources are copied locally on the compute node. Preserve the
        # declared original URL and acquisition mode, not the staging path.
        for role, spec in definition.sources.items():
            self.records[role].update(remote_location(spec))
            self.records[role].update(registry_identity(spec))

    def verify(self):
        for role, source in self.acquired.items():
            if source.path.is_symlink() or not source.path.is_file():
                raise ValueError(f"Missing regular verified scientific source: {role}.")
            with source.path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != source.sha256:
                raise ValueError(f"Verified scientific source changed: {role} ({source.filename}).")

    def extend_metadata(self, metadata):
        metadata["external_sources"] = {"version": EXTERNAL_SOURCES_VERSION,
                                        "sources": self.records}
        validate_external_sources(metadata)


def _regular_directory(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Expected a regular staged source directory: {path}")
    return path


def read_stage(path, selected):
    """Load a private staging receipt; never acquire a remote file in this mode."""
    path = _regular_directory(Path(path))
    receipt_path = path / "receipt.json"
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError("Missing regular staged input receipt.")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (not isinstance(receipt, dict) or set(receipt) != {"version", "selected", "materials"}
            or type(receipt["version"]) is not int or receipt["version"] != 1
            or receipt["selected"] != list(selected) or not isinstance(receipt["materials"], dict)
            or not set(receipt["materials"]) <= set(selected)):
        raise ValueError("Staged input receipt does not match the selected materials.")
    return path, receipt["materials"]


def prepare_templates(definition, stack, stage=None):
    """Acquire each source once; a supplied stage is an exclusive offline route."""
    specs = definition.sources
    if stage is not None:
        root, entries = stage
        receipt = entries.get(definition.material_id)
        if (not isinstance(receipt, dict) or set(receipt) != {"configuration_sha256", "sha256"}
                or receipt["configuration_sha256"] != definition.configuration_sha256
                or not isinstance(receipt["sha256"], dict) or set(receipt["sha256"]) != set(specs)):
            raise ValueError(f"Staged sources do not match material definition: {definition.material_id}.")
        material_dir = _regular_directory(root / definition.material_id)
        local = {}
        for role, spec in specs.items():
            digest = receipt["sha256"][role]
            if not isinstance(digest, str) or (spec.sha256 is not None and digest != spec.sha256):
                raise ValueError(f"Staged source checksum does not match declared SHA-256: {role}.")
            role_dir = _regular_directory(material_dir / role)
            local[role] = replace(spec, url=None, path=(role_dir / spec.filename).absolute(), sha256=digest,
                                  archive_member=None, archive_sha256=None, zip_ranges=False)
        specs = local
    acquired = stack.enter_context(acquire_sources(specs))
    return PreparedTemplates(definition, acquired)


def write_stage(path, selected, runs):
    """Copy verified snapshots into a new private shared staging directory.

    Only this newly created directory is removed on failure. Legacy inputs
    are still read from their original shared paths on the compute node.
    """
    path = Path(path)
    path.mkdir(mode=0o700)
    try:
        receipts = {}
        for material, _, templates, _ in runs:
            if not isinstance(templates, PreparedTemplates):
                continue
            templates.verify()
            receipts[material] = {"configuration_sha256": templates.definition.configuration_sha256,
                                  "sha256": {role: source.sha256 for role, source in templates.acquired.items()}}
            for role, source in templates.acquired.items():
                target = path / material / role / source.filename
                target.parent.mkdir(parents=True, mode=0o700)
                with source.path.open("rb") as origin, target.open("xb") as output:
                    shutil.copyfileobj(origin, output)
                with target.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != source.sha256:
                        raise ValueError(f"Staged source checksum mismatch: {material}/{role}.")
        (path / "receipt.json").write_text(json.dumps({"version": 1, "selected": list(selected),
                                                       "materials": receipts}, sort_keys=True), encoding="utf-8")
    except BaseException:
        shutil.rmtree(path)
        raise
