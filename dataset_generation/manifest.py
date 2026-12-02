"""Build a lightweight catalog of individual compact material datasets."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import math
import re

import numpy as np

import tables

from .reconstruction import read_parameters, ENGINE_FOR_SUFFIX
from . import SCHEMA_VERSION


def _dataset_summary(path: Path, material: str) -> dict:
    """Inspect schema-6 identity, reference and compact block layouts.

    Parameters
    ----------
    path : pathlib.Path
        Published or staged compact material file.
    material : str
        Expected material identifier, without the .h5 extension.

    Returns
    -------
    dict
        Selector-facing fields. This is a lightweight structural check,
        not a replay of every sample or full checksum scan.
    """
    with tables.open_file(path, mode="r") as info:
        attrs = info.root._v_attrs
        if attrs.schema_version != SCHEMA_VERSION or not attrs.dataset_id:
            raise ValueError(f"Expected HDF5 schema version {SCHEMA_VERSION}.")
        meta = json.loads(attrs.metadata_json)
        if meta["material"] != material:
            raise ValueError("Stored material does not match the filename.")
        reference = info.root.reference
        if (reference._v_attrs.sample_id != 0 or len(reference.energy_ev.shape) != 1
                or reference.energy_ev.shape[0] < 2
                or reference.energy_ev.shape != reference.density_per_ev.shape
                or reference.energy_ev.dtype != np.float64 or reference.density_per_ev.dtype != np.float64
                or not isinstance(reference._v_attrs.original_starts_at_zero, (bool, np.bool_))):
            raise ValueError("Invalid reference spectrum layout.")
        energy, density = reference.energy_ev[:], reference.density_per_ev[:]
        if (energy[0] != 0 or not np.isfinite(energy).all() or not np.isfinite(density).all()
                or np.any(np.diff(energy) <= 0) or np.any(density < 0)
                or not np.any(density > 0)):
            raise ValueError("Invalid reference spectrum values.")
        expected_id = expected_case = 1
        for row in info.root.case_index:
            count = int(row["n_samples"])
            if (int(row["case_id"]) != expected_case or count <= 0
                    or int(row["first_sample_id"]) != expected_id
                    or int(row["stop_sample_id"]) != expected_id + count):
                raise ValueError("Invalid case index or sample ID range.")
            name = f"case_{expected_case:06d}"
            group = info.get_node("/samples", name)
            config = json.loads(group.config_json[:].tobytes().decode("utf-8"))
            generation = json.loads(group.generation_json[:].tobytes().decode("utf-8"))
            if (config["n_samples"] != count or generation["n_samples"] != count
                    or group._v_attrs.evaluation_mode != "stochastic"
                    or config["variable_coupling"] not in ("independent", "coupled")
                    or config["correlation_strategy"] not in ("independent", "random_group")):
                raise ValueError(f"Invalid case configuration in {name}.")
            coupled = config["variable_coupling"] == "coupled"
            current_id = expected_id
            for number, block in enumerate(sorted(group._v_groups.values(), key=lambda node: node._v_name)):
                if block._v_name != f"block_{number:06d}":
                    raise ValueError(f"Invalid topology block order in {name}.")
                block_count = block.sample_id.shape[0]
                domains = block.boundaries_ev[:]
                n_domains = len(domains)
                if (block.sample_id.shape != (block_count,) or block.sample_id.dtype != np.int64
                        or block_count <= 0 or block._v_attrs.first_sample_id != current_id
                        or block._v_attrs.stop_sample_id != current_id + block_count
                        or int(block.sample_id[0]) != current_id
                        or int(block.sample_id[-1]) != current_id + block_count - 1
                        or block._v_attrs.n_domains != n_domains or n_domains < 1
                        or domains.shape != (n_domains, 2) or domains.dtype != np.float64
                        or not np.isfinite(domains).all() or np.any(domains[:, 0] >= domains[:, 1])):
                    raise ValueError(f"Invalid topology or sample IDs in {block._v_pathname}.")
                has_amplitude = "amplitude_multipliers" in block._v_children
                if has_amplitude == coupled:
                    raise ValueError(f"Invalid coupled multiplier representation in {block._v_pathname}.")
                columns = (1, n_domains) if config["correlation_strategy"] == "random_group" else (n_domains,)
                arrays = [block.spatial_multipliers]
                if has_amplitude:
                    arrays.append(block.amplitude_multipliers)
                for array in arrays:
                    if (len(array.shape) != 2 or array.shape[0] != block_count
                            or array.shape[1] not in columns or array.dtype != np.float64):
                        raise ValueError(f"Invalid multiplier dimensions in {array._v_pathname}.")
                current_id += block_count
            if current_id != expected_id + count:
                raise ValueError(f"Topology blocks do not cover {name}.")
            expected_id += count
            expected_case += 1
        n_samples = expected_id - 1
        if (n_samples <= 0 or meta["n_samples"] != n_samples
                or len(info.root.samples._v_groups) != expected_case - 1):
            raise ValueError("Stored sample or case counts do not match.")

        parameters = read_parameters(info)
        reference_format = meta["reference_format"]
        sources = meta["sources"]
        if (reference_format not in ("leapr", "ncmat")
                or "." + reference_format not in sources
                or not set(sources).issubset(ENGINE_FOR_SUFFIX)
                or not {ENGINE_FOR_SUFFIX[key] for key in sources}.issubset(parameters)):
            raise ValueError("Inconsistent reference and reconstruction formats.")
        library = meta["nuclear_data_library"]
        if (not isinstance(library, str) or not library.strip()
                or sources["." + reference_format]["nuclear_data_library"] != library
                or not math.isfinite(meta["temperature_k"]) or meta["temperature_k"] <= 0
                or meta["state"] not in ("solid", "liquid")
                or not isinstance(meta["atom_label"], str) or not meta["atom_label"].strip()):
            raise ValueError("Invalid material provenance.")
        for source in sources.values():
            if (not isinstance(source["nuclear_data_library"], str)
                    or not source["nuclear_data_library"].strip()):
                raise ValueError("Missing source library provenance.")
        summary = {
            "n_samples": n_samples,
            "has_reference": True,
            "reference_format": reference_format,
            "available_engines": sorted(parameters),
            "material_state": meta["state"],
            "atom_label": meta["atom_label"],
            "sampling_temperature_k": meta["temperature_k"],
            "nuclear_data_library": library,
        }
        # Reject malformed non-finite metadata before publishing JSON.
        json.dumps(summary, allow_nan=False)
        return summary


def _material_entry(path: Path) -> dict | None:
    """Return a catalog entry for a usable compact file, otherwise log and skip."""
    try:
        return {"material_id": path.stem, **_dataset_summary(path, path.stem)}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError,
            tables.HDF5ExtError, tables.NoSuchNodeError) as error:
        print(f"Manifest: {path.name} unavailable: {error}", flush=True)
        return None


def write_manifest(root: Path) -> Path:
    """Atomically refresh the catalog from direct schema-6 .h5 files only.

    Parameters
    ----------
    root : pathlib.Path
        Published materials directory. Old material subdirectories are ignored.

    Returns
    -------
    pathlib.Path
        Path to the published manifest.json.
    """
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a materials directory: {root}")
    paths = sorted(path for path in root.glob("*.h5")
                   if not path.is_symlink() and path.is_file()
                   and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", path.stem))
    entries = [_material_entry(path) for path in paths]
    catalog = {"materials": [entry for entry in entries if entry is not None]}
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
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
