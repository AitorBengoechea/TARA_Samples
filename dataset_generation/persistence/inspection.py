"""Inspect schema-6 structure without invoking the scientific replay engine."""
from __future__ import annotations

import json
from dataset_generation.persistence.json_arrays import decode_json_array
import math
from pathlib import Path
import numpy as np
import tables
from dataset_generation import SCHEMA_VERSION
from dataset_generation.persistence.reconstruction import read_parameters, ENGINE_FOR_SUFFIX


def inspect_dataset(path: Path, material: str, *, for_publication: bool = False) -> dict:
    """Inspect schema-6 identity, reference and compact block layouts.

    Parameters
    ----------
    path : pathlib.Path
        Published or staged compact material file.
    material : str
        Expected material identifier, without the .h5 extension.
    for_publication : bool, optional
        Require the complete current solid-production storage contract.
        The default keeps historical schema-6 catalogue compatibility.

    Returns
    -------
    dict
        Selector-facing fields. By default this is a lightweight structural
        check. Strict publication also checks all IDs, multipliers, stored
        characterization and provenance, without scientific replay.
    """
    if for_publication:
        from dataset_generation.common.identifiers import MATERIAL_COMPONENT
        if (path.is_symlink() or not path.is_file() or path.name != f"{material}.h5"
                or not MATERIAL_COMPONENT.fullmatch(material)):
            raise ValueError(f"Expected a regular material .h5 file: {path}.")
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
            config = decode_json_array(group.config_json[:])
            generation = decode_json_array(group.generation_json[:])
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

        from tara_samples._shared.ensemble_vdos import read_optional_ensemble_vdos
        read_optional_ensemble_vdos(info, meta, accepted_samples=n_samples)
        if not for_publication:
            from tara_samples._shared.ensemble_cross_sections import read_optional_ensemble_xs
            read_optional_ensemble_xs(info, meta, accepted_samples=n_samples)
        parameters = read_parameters(info)
        reference_format = meta["reference_format"]
        sources = meta["sources"]
        if (reference_format not in ("leapr", "ncmat")
                or "." + reference_format not in sources
                or not set(sources).issubset(ENGINE_FOR_SUFFIX)
                or not {ENGINE_FOR_SUFFIX[key] for key in sources}.issubset(parameters)):
            raise ValueError("Inconsistent reference and reconstruction formats.")
        library = meta["nuclear_data_library"]
        state = meta["state"]
        model = meta.get("temperature_model")
        sampling_temperature = meta.get("temperature_k")
        # Old schema-6 files retain their original temperature-bound semantics.
        fixed = model == "fixed_vdos"
        if fixed:
            if state != "solid" or "temperature_k" in meta or meta.get("selected_leapr_temperature_k") is not None:
                raise ValueError("Invalid fixed-VDOS temperature provenance.")
        elif (model not in (None, "temperature_dependent")
                or (model == "temperature_dependent" and state != "liquid")
                or isinstance(sampling_temperature, bool)
                or not isinstance(sampling_temperature, (float, int))
                or not math.isfinite(sampling_temperature) or sampling_temperature <= 0):
            raise ValueError("Invalid sampling temperature provenance.")
        if (not isinstance(library, str) or not library.strip()
                or sources["." + reference_format]["nuclear_data_library"] != library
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
            **({} if fixed else {"sampling_temperature_k": sampling_temperature}),
            **({"temperature_model": model} if model is not None else {}),
            "nuclear_data_library": library,
        }
        # The catalog is reconstructed from immutable dataset provenance, not
        # from current user settings. Older datasets have unknown provenance.
        if "sampling_configuration" in meta:
            configuration = meta["sampling_configuration"]
            if not isinstance(configuration, dict):
                raise ValueError("Invalid sampling configuration provenance.")
            summary["sampling_configuration"] = configuration
        if "thermodynamic_validation" in meta:
            validation = meta["thermodynamic_validation"]
            candidates = validation["candidate_samples"]
            accepted = validation["accepted_samples"]
            rejected = validation["rejected_duplicates"]
            if (any(type(value) is not int for value in (candidates, accepted, rejected))
                    or accepted != n_samples or rejected < 0 or candidates != accepted + rejected):
                raise ValueError("Inconsistent thermodynamic validation counts.")
            planned = decode_json_array(info.root.candidate_cases_json[:])
            counts = [case["accepted_samples"] for case in planned]
            budgets = [case["configuration"]["n_samples"] for case in planned]
            stored = [case["stored_case_id"] for case in planned]
            if (any(type(n) is not int or type(k) is not int or not 0 <= n <= k or k < 1
                    for n, k in zip(counts, budgets))
                    or sum(counts) != accepted or sum(budgets) != candidates
                    or [n for n in counts if n] != [int(row["n_samples"]) for row in info.root.case_index]
                    or any((n == 0) != (case_id is None) for n, case_id in zip(counts, stored))
                    or [i for i in stored if i is not None] != list(range(1, expected_case))):
                raise ValueError("Inconsistent thermodynamic validation case counts.")
            for case in planned:
                case_id = case["stored_case_id"]
                if case_id is not None:
                    group = info.get_node("/samples", f"case_{case_id:06d}")
                    actual = decode_json_array(group.config_json[:])
                    if actual != dict(case["configuration"], n_samples=case["accepted_samples"]):
                        raise ValueError("Stored configuration differs from thermodynamic candidate configuration.")
            selected = meta["acceptance_sample_ids"]
            if set(selected) != set(parameters) or any(type(i) is not int or not 1 <= i <= accepted
                                                       for i in selected.values()):
                raise ValueError("Invalid retained ENDF acceptance sample IDs.")
            summary["thermodynamic_validation"] = validation
        # Reject malformed non-finite metadata before publishing JSON.
        json.dumps(summary, allow_nan=False)
        if for_publication:
            from dataset_generation.persistence.publication_validation import validate_current_storage
            validate_current_storage(info, meta, summary, energy, density)
        return summary


# Legacy internal name retained for existing callers.
_dataset_summary = inspect_dataset
