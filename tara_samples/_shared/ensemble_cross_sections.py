"""Read and validate compact, optional schema-6 XS coverage summaries."""
from __future__ import annotations

import json
import re

import numpy as np
import tables

TEMPERATURES_K = (293.6, 600.0, 900.0, 1200.0)
ENERGY_POINTS = 1000
CHANNELS = ("total", "inelastic")
STATISTICS = ("reference", "mean", "std", "min", "max")
ARRAYS = ("temperatures_k", "energy_ev", "selected_sample_ids")
GROUP = "/ensemble/cross_sections"
FLAG = "has_ensemble_cross_sections"
CONVENTIONS = {
    "population": "kennard_stone_selected_stochastic_samples",
    "sample_weighting": "equal",
    "reference_included": False,
    "reference_sample_id": 0,
    "selection_method": "kennard_stone_approximate_pair_maximin",
    "selection_initialization": "farthest_from_centroid_then_farthest_from_first",
    "selection_metric": "squared_euclidean",
    "selection_features": "six_independent_and_six_temperature_dependent",
    "selection_standardization": "full_accepted_population_ddof_0",
    "selection_tie_break": "lowest_original_sample_id",
    "variance_convention": "population_ddof_0",
    "coverage_not_probability_distribution": True,
    "absorption_included": False,
}


def _count(value, name):
    """Require an exact positive integer population or selection count."""
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not 1 <= value <= np.iinfo(np.int64).max):
        raise ValueError(f"Invalid cross-section {name}.")
    return int(value)


def _digest(value, length=64):
    """Recognize a full lowercase hexadecimal input or runtime digest."""
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def _float_array(value, shape, name):
    """Validate finite float64 arrays with their exact required dimensions."""
    if (not isinstance(value, np.ndarray) or value.dtype != np.float64
            or value.shape != shape or not np.isfinite(value).all()):
        raise ValueError(f"Invalid ensemble XS {name} array.")


def _moments(channel, count):
    """Check nonnegative empirical moment and extrema relationships."""
    if set(channel) != set(STATISTICS):
        raise ValueError("Incomplete ensemble XS channel statistics.")
    for name, values in channel.items():
        _float_array(values, (len(TEMPERATURES_K), ENERGY_POINTS), name)
        if np.any(values < 0):
            raise ValueError("Negative ensemble XS values.")
    lo, hi, mean, std = (channel[name] for name in ("min", "max", "mean", "std"))
    tolerance = 64 * np.finfo(np.float64).eps * hi
    if (np.any(lo > hi) or np.any(lo - mean > tolerance)
            or np.any(mean - hi > tolerance) or np.any(std - (hi - lo) / 2 > tolerance)):
        raise ValueError("Inconsistent ensemble XS empirical moments.")
    constant = lo == hi
    if (np.any(std[constant] != 0) or np.any(mean[constant] != lo[constant])
            or (count == 1 and not np.all(constant))):
        raise ValueError("Inconsistent constant ensemble XS statistics.")


def _coordinates(summary, accepted, selected):
    """Check temperature, report-energy and original stochastic-ID coordinates."""
    temperatures, grid, ids = (summary[name] for name in ARRAYS)
    _float_array(temperatures, (len(TEMPERATURES_K),), "temperature")
    _float_array(grid, (ENERGY_POINTS,), "energy")
    if not np.array_equal(temperatures, TEMPERATURES_K):
        raise ValueError("Unexpected ensemble XS characterization temperatures.")
    # Stored coordinates are returned unchanged. Allow only float64-level
    # geomspace implementation roundoff between compatible readers.
    if (grid[0] != 1e-5 or grid[-1] != 1.0 or np.any(np.diff(grid) <= 0)
            or not np.allclose(grid, np.geomspace(1e-5, 1.0, ENERGY_POINTS),
                               rtol=16 * np.finfo(np.float64).eps, atol=0)):
        raise ValueError("Invalid ensemble XS incident-energy grid.")
    if (not isinstance(ids, np.ndarray) or ids.dtype != np.int64
            or ids.shape != (len(TEMPERATURES_K), selected) or np.any(ids <= 0)
            or np.any(ids > accepted) or np.any(np.diff(ids, axis=1) <= 0)):
        raise ValueError("Invalid ensemble XS selected original sample IDs.")


def _provenance(summary, metadata):
    """Bind every temperature's engine, inputs and scientific runtime."""
    provenance = summary["provenance"]
    if not isinstance(provenance, list) or len(provenance) != len(TEMPERATURES_K):
        raise ValueError("Incomplete ensemble XS engine provenance.")
    engines, identities = set(), []
    for t, p in zip(TEMPERATURES_K, provenance, strict=True):
        if not isinstance(p, dict) or p.get("temperature_k") != t:
            raise ValueError("Invalid ensemble XS temperature provenance.")
        engine = p.get("engine")
        runtime = p.get("runtime")
        natom = _count(p.get("principal_atom_count"), "principal atom count")
        if (engine not in ("ncrystal", "njoy") or not isinstance(runtime, dict)
                or runtime.get("engine") != engine
                or not isinstance(runtime.get("tara_version"), str) or not runtime["tara_version"]
                or not _digest(runtime.get("tara_commit"), 40)
                or not _digest(p.get("input_set_sha256"))):
            raise ValueError("Invalid ensemble XS engine or input provenance.")
        engines.add(engine)
        mixed_keys = {"mf7_generation_engine", "mf7_generation_runtime", "selected_component", "xs_basis"}
        mixed = mixed_keys & set(p)
        if mixed:
            generation = p.get("mf7_generation_runtime")
            component = p.get("selected_component")
            if (mixed != mixed_keys or engine != "njoy" or natom != 1
                    or p.get("mf7_generation_engine") != "ncrystal"
                    or p.get("xs_basis") != "selected_principal_atom"
                    or component not in ("H", "C")
                    or not isinstance(generation, dict)
                    or set(generation) != {"ncrystal_version"}
                    or not isinstance(generation["ncrystal_version"], str)
                    or not generation["ncrystal_version"]
                    or (metadata is not None and component != metadata.get("atom_label"))):
                raise ValueError("Invalid selected-component MF7/THERMR provenance.")
        identities.append((runtime, natom, {key: p[key] for key in mixed}))
        # Dataset identity is checked at read/acceptance. Leave independent
        # writer test fixtures free to construct the metadata before writing.
        if metadata is not None and any(runtime.get(k) != metadata.get(k)
                                        for k in ("tara_version", "tara_commit")):
            raise ValueError("Ensemble XS TARA runtime differs from dataset provenance.")
        if engine == "ncrystal":
            if (natom != 1 or p.get("input_kind") != "reconstructed_ncmat"
                    or not isinstance(runtime.get("ncrystal_version"), str)
                    or not runtime["ncrystal_version"]
                    or any(k in p for k in ("base_endf_sha256", "processing_emax_ev", "nbin", "tolerance"))):
                raise ValueError("Invalid direct NCrystal ensemble XS provenance.")
        else:
            if (p.get("input_kind") != "generated_mf7_endf"
                    or not _digest(p.get("base_endf_sha256"))
                    or not _digest(runtime.get("njoy_sha256"))
                    or not isinstance(runtime.get("endf_parserpy_version"), str) or not runtime["endf_parserpy_version"]
                    or p.get("processing_emax_ev") != 5.0
                    or p.get("nbin") != 16 or p.get("tolerance") != .001):
                raise ValueError("Invalid NJOY ensemble XS provenance.")
            if metadata is not None:
                source = metadata.get("external_sources", {}).get("sources", {}).get("neutron_endf", {})
                if source.get("sha256") != p["base_endf_sha256"]:
                    raise ValueError("Ensemble XS base neutron source differs from dataset provenance.")
    if len(engines) != 1 or any(identity != identities[0] for identity in identities):
        raise ValueError("Ensemble XS must use a single engine, runtime and scatterer convention across temperatures.")


def validate_summary(summary, *, accepted_samples, metadata=None):
    """Validate numeric summaries without reconstructing or importing TARA.

    Parameters
    ----------
    summary : dict
        Per-temperature XS summary with eV, K, barn and original ID arrays.
    accepted_samples : int
        Complete accepted stochastic population, excluding reference.
    metadata : dict or None
        When supplied, bind actual XS runtime/source to dataset provenance.

    Raises
    ------
    ValueError
        If coordinates, moments, population or engine provenance are invalid.
    """
    expected = set(ARRAYS) | set(CHANNELS) | {"requested_samples", "provenance"}
    if not isinstance(summary, dict) or set(summary) != expected:
        raise ValueError("Incomplete ensemble XS summary.")
    accepted = _count(accepted_samples, "accepted population")
    requested = _count(summary["requested_samples"], "requested samples")
    if requested > 1000:
        raise ValueError("XS selection supports at most 1000 stochastic samples per temperature.")
    _coordinates(summary, accepted, min(accepted, requested))
    for name in CHANNELS:
        _moments(summary[name], min(accepted, requested))
    for name in ("reference", "mean", "min", "max"):
        total, inelastic = summary["total"][name], summary["inelastic"][name]
        if np.any(inelastic - total > 64 * np.finfo(np.float64).eps * total):
            raise ValueError("Total thermal scattering is smaller than inelastic scattering.")
    _provenance(summary, metadata)


def _array(group, name, dtype, unit):
    """Read one typed array without changing stored coordinates."""
    node = group._f_get_child(name)
    if not isinstance(node, tables.Array) or node.dtype != dtype or node._v_attrs.unit != unit:
        raise ValueError(f"Invalid ensemble XS storage array: {name}.")
    return node.read()


def read_ensemble_xs(dataset, *, accepted_samples, metadata=None):
    """Return a validated stored ensemble XS summary from a present group."""
    try:
        root = dataset.get_node(GROUP)
        if not isinstance(root, tables.Group) or set(root._v_children) != set(ARRAYS + CHANNELS):
            raise ValueError("Invalid ensemble XS group layout.")
        if (_count(root._v_attrs.accepted_samples, "accepted population") != accepted_samples
                or not dataset.root._v_attrs.dataset_id
                or root._v_attrs.source_dataset_id != dataset.root._v_attrs.dataset_id
                or dataset.root.reference._v_attrs.sample_id != 0):
            raise ValueError("Invalid ensemble XS dataset or population identity.")
        for name, value in CONVENTIONS.items():
            if root._v_attrs[name] != value:
                raise ValueError(f"Invalid ensemble XS convention: {name}.")
        summary = {
            "temperatures_k": _array(root, "temperatures_k", np.float64, "K"),
            "energy_ev": _array(root, "energy_ev", np.float64, "eV"),
            "selected_sample_ids": _array(root, "selected_sample_ids", np.int64, "1"),
            "requested_samples": _count(root._v_attrs.requested_samples, "requested samples"),
            "provenance": json.loads(root._v_attrs.provenance_json),
        }
        for channel in CHANNELS:
            group = root._f_get_child(channel)
            if not isinstance(group, tables.Group) or set(group._v_children) != set(STATISTICS):
                raise ValueError("Invalid ensemble XS channel layout.")
            summary[channel] = {name: _array(group, name, np.float64, "barn")
                                for name in STATISTICS}
        validate_summary(summary, accepted_samples=accepted_samples, metadata=metadata)
        record = summary["provenance"][0]
        engine = record.get("mf7_generation_engine", record["engine"])
        if f"/reconstruction/{engine}/parameters_json" not in dataset:
            raise ValueError("Stored ensemble XS engine lacks reconstruction parameters.")
    except (tables.NoSuchNodeError, AttributeError, KeyError, TypeError) as error:
        raise ValueError("Missing or invalid ensemble XS storage or metadata.") from error
    return summary


def read_optional_ensemble_xs(dataset, metadata, *, accepted_samples, required=False):
    """Accept historical omission, but reject inconsistent or missing required data."""
    present = GROUP in dataset
    flag = metadata.get(FLAG, False)
    if type(flag) is not bool or present != flag:
        raise ValueError("Inconsistent ensemble XS metadata flag or group.")
    if not present:
        if required:
            raise ValueError("Missing required ensemble XS group.")
        return None
    if metadata.get("state") != "solid" or metadata.get("temperature_model") != "fixed_vdos":
        raise ValueError("Ensemble XS characterization requires a fixed-VDOS solid.")
    return read_ensemble_xs(dataset, accepted_samples=accepted_samples, metadata=metadata)
