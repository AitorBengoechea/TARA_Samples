"""Read-only access to the published catalogue and supported schema-6 datasets.

The sparse replay path assumes ordered requested IDs and retains its existing
per-case sampler reuse. Full-scan interval and ID validation belong to selection;
producer acceptance and backend-specific export eligibility remain separate.
"""

import hashlib
import json
import math
import os
from bisect import bisect_left
from pathlib import Path

from ._shared.replay import restore_reference, restore_sampler, read_multipliers

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_temperature(metadata: dict, temperature: float) -> None:
    """Check that the solid dataset supports the requested temperature in kelvin."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Calculation temperature must be finite and positive.")
    if metadata["state"] != "solid":
        raise ValueError("This pipeline supports solid datasets.")
    model = metadata.get("temperature_model")
    if model is not None and model != "fixed_vdos":
        raise ValueError(f"Unsupported solid temperature model: {model!r}.")
    if model is None and temperature != metadata.get("temperature_k"):
        raise ValueError(
            "Legacy dataset requires its recorded temperature "
            f"({metadata.get('temperature_k')} K)."
        )


def _read_json(node) -> dict:
    """Decode a published JSON byte array, retaining historical bytes decoding.

    The producer explicitly decodes UTF-8; json.loads(bytes) also recognizes
    other encodings. Do not silently tighten either existing read policy.
    """
    return json.loads(node.read().tobytes())


def _ids_in_range(sample_ids, first, stop):
    """Return selected IDs in the stored half-open interval."""
    return sample_ids[bisect_left(sample_ids, first):bisect_left(sample_ids, stop)]


def _read_reference(data, metadata):
    """Restore the explicit sample-zero reference from its standardized eV arrays."""
    source = data.root.reference
    if source._v_attrs.sample_id != 0:
        raise ValueError("The schema-6 reference must have sample ID 0.")
    return restore_reference(
        source,
        original_starts_at_zero=bool(source._v_attrs.original_starts_at_zero),
        normalized=metadata["auto_normalize_reference"],
    )


def _reconstruct(data, metadata, sample_ids, *, reference=None):
    """Yield the selected ID and TARA spectrum using only the selected HDF5 rows."""
    if reference is None:
        reference = _read_reference(data, metadata)
    for row in data.root.case_index:
        case_ids = _ids_in_range(sample_ids, row["first_sample_id"], row["stop_sample_id"])
        if not case_ids:
            continue
        case = data.get_node(data.root.samples, f"case_{row['case_id']:06d}")
        generation = _read_json(case.generation_json)
        sampler = restore_sampler(reference, _read_json(case.config_json), generation)
        yield from _reconstruct_case(case, sampler, case_ids)


def _reconstruct_case(case, sampler, sample_ids):
    """Replay selected rows of each topology block without reordering its boundaries."""
    from tables import Group

    for block in case._f_iter_nodes():
        if not isinstance(block, Group):
            continue
        first = int(block._v_attrs.first_sample_id)
        selected = _ids_in_range(sample_ids, first, block._v_attrs.stop_sample_id)
        if not selected:
            continue
        boundaries = block.boundaries_ev.read()
        amplitude = getattr(block, "amplitude_multipliers", None)
        for sample_id in selected:
            row = sample_id - first
            if block.sample_id[row] != sample_id:
                raise ValueError(f"Stored sample ID does not match requested ID {sample_id}.")
            spatial, amplitudes = read_multipliers(block, row, amplitude)
            yield sample_id, sampler.reconstruct_sample(
                boundaries=boundaries,
                spatial_multipliers=spatial,
                amplitude_multipliers=amplitudes,
                mode=str(case._v_attrs.evaluation_mode),
            )


def _dataset_path(material: str) -> Path:
    """Resolve a published material, or an explicitly selected development fixture."""
    fixture = os.environ.get("TARA_SAMPLES_TEST_MATERIALS")
    if fixture is None:
        materials = ROOT / "materials"
    else:
        # Set only by the verified development runner; never silently fall back.
        materials = Path(fixture)
        if not materials.is_absolute() or materials.resolve() != materials:
            raise ValueError("Invalid development fixture directory.")
    catalogue = json.loads((materials / "manifest.json").read_text(encoding="utf-8"))
    if Path(material).name != material or not any(
        entry["material_id"] == material for entry in catalogue["materials"]
    ):
        raise ValueError(f"Unknown material: {material!r}.")
    return materials / f"{material}.h5"


def _dataset_metadata(data, material, temperature, backend):
    """Check the schema, material, temperature and backend metadata."""
    attrs = data.root._v_attrs
    if attrs.schema_version != 6:
        raise ValueError(f"Unsupported HDF5 schema version: {attrs.schema_version}.")
    metadata = json.loads(attrs.metadata_json)
    if metadata["material"] != material:
        raise ValueError("The dataset material differs from the catalogue.")
    _validate_temperature(metadata, temperature)
    parameters_path = f"/reconstruction/{backend}/parameters_json"
    if parameters_path not in data:
        raise ValueError(f"The dataset has no {backend.upper()} reconstruction parameters.")
    return metadata, str(attrs.dataset_id)
