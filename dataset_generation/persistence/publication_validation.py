"""Read-only acceptance of current generator files before public transfer.

This storage/provenance gate requires no TARA import, original evaluation,
network access or nuclear-data engine. Native generation acceptance is still
required; persisted claims cannot prove that the underlying physics was run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import tables

from dataset_generation import SCHEMA_VERSION
from dataset_generation.persistence.json_arrays import decode_json_array
from tara_samples._shared.source_inputs import validate_external_sources


def _digest(value, length=64):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def _validate_provenance(info, metadata):
    """Check the existing production provenance fields without relabeling them."""
    for field in ("generator_version", "tara_version"):
        value = metadata.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing publication provenance: {field}.")
    # TARA is installed from an exact official main revision under the current
    # dependency policy. Generator Git metadata can be unknown in an exported
    # checkout, but its source fingerprint is still required.
    if not _digest(metadata.get("tara_commit"), 40):
        raise ValueError("Missing or invalid TARA commit provenance.")
    commit = metadata.get("generator_commit")
    if commit is not None and not (_digest(commit, 40) or _digest(commit)):
        raise ValueError("Invalid generator commit provenance.")
    for field in ("generator_sha256", "tara_python_source_sha256", "source_sha256"):
        if not _digest(metadata.get(field)):
            raise ValueError(f"Missing or invalid publication provenance: {field}.")
    if "tara_source_manifest_json" not in info.root._v_children:
        raise ValueError("Missing TARA source manifest provenance.")
    hashes = decode_json_array(info.root.tara_source_manifest_json[:])
    if (not isinstance(hashes, dict) or not hashes
            or any(not name or not _digest(value) for name, value in hashes.items())):
        raise ValueError("Invalid TARA source manifest provenance.")
    # Match the canonical serialization used by reporting.provenance, without
    # importing the native scientific modules used to collect that provenance.
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != metadata["tara_python_source_sha256"]:
        raise ValueError("TARA source manifest fingerprint mismatch.")
    sources = metadata["sources"]
    if any(not _digest(source.get("sha256")) for source in sources.values()):
        raise ValueError("Invalid source evaluation digest provenance.")
    if sources["." + metadata["reference_format"]]["sha256"] != metadata["source_sha256"]:
        raise ValueError("Selected reference source digest mismatch.")
    validate_external_sources(metadata)
    if type(metadata.get("random_seed")) is not int:
        raise ValueError("Missing or invalid effective random seed provenance.")
    if not isinstance(metadata.get("sampling_configuration"), dict):
        raise ValueError("Missing sampling configuration provenance.")


def validate_current_storage(info, metadata, summary, energy, density):
    """Validate complete storage on the same read-only handle as the inspector."""
    from dataset_generation.acceptance.integrity import (
        validate_reference, _check_sample_ids, _check_multipliers,
    )
    from dataset_generation.analysis.duplicate_descriptors import (
        VALIDATION_TEMPERATURE_K, RELATIVE_TOLERANCE, MSD_MASS_AMU, PROPERTY_NAMES,
    )
    from dataset_generation.persistence.reference_thermodynamics import validate_stored_reference
    from dataset_generation.persistence.ensemble_thermodynamics import validate_stored_ensemble
    from dataset_generation.persistence.ensemble_vdos import validate_stored_vdos

    if (metadata.get("state") != "solid" or metadata.get("temperature_model") != "fixed_vdos"
            or metadata.get("evaluation_mode") != "stochastic"
            or metadata.get("spectra_storage") != "tara_reference_and_original_multipliers"
            or getattr(info.root._v_attrs, "dataset_kind", None) == "selected_ensemble"):
        raise ValueError("New publication requires a complete fixed-VDOS solid production dataset.")
    validate_reference(energy, density)
    # Existing storage readers enforce the 30 physical properties, units,
    # temperature grid, reference identity, statistical conventions, histograms
    # and population count. Do not recalculate or invent missing data.
    validate_stored_reference(info, metadata, lambda _: None, required=True)
    validate_stored_ensemble(info, metadata, lambda _: None,
                             accepted_samples=summary["n_samples"], required=True)
    validate_stored_vdos(info, metadata, lambda _: None,
                         accepted_samples=summary["n_samples"], required=True)
    if info.root.reference.thermodynamics._v_attrs.tara_version != metadata.get("tara_version"):
        raise ValueError("Reference characterization TARA version differs from dataset provenance.")
    validation = summary.get("thermodynamic_validation")
    expected = dict(temperature_k=VALIDATION_TEMPERATURE_K, relative_tolerance=RELATIVE_TOLERANCE,
                    properties=list(PROPERTY_NAMES), msd_mass_amu=MSD_MASS_AMU,
                    equality="symmetric_relative", policy="keep_first_no_replacement",
                    includes_reference=True)
    if not isinstance(validation, dict) or any(validation.get(key) != value for key, value in expected.items()):
        raise ValueError("Missing or inconsistent thermodynamic duplicate-validation provenance.")
    _validate_provenance(info, metadata)
    _check_sample_ids(info)
    _check_multipliers(info)
    from dataset_generation.persistence.ensemble_cross_sections import validate_stored_xs
    validate_stored_xs(info, metadata, lambda _: None,
                       accepted_samples=summary["n_samples"], required=True)


def validate_publication_dataset(path: Path) -> dict:
    """Validate one immutable publication candidate; return its catalogue entry."""
    from dataset_generation.persistence.inspection import inspect_dataset

    path = Path(path)
    return {"material_id": path.stem, **inspect_dataset(path, path.stem, for_publication=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+", help="New or replaced material .h5 files")
    args = parser.parse_args()
    for path in args.datasets:
        try:
            entry = validate_publication_dataset(path)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError,
                tables.HDF5ExtError, tables.NoSuchNodeError) as error:
            parser.exit(1, f"Publication validation FAILED: {path}: {error}\n")
        print(f"Publication storage PASS: {path} | schema={SCHEMA_VERSION} | "
              f"accepted samples={entry['n_samples']}", flush=True)


if __name__ == "__main__":
    main()
