"""Build and validate seeded and statistical plans for ENDF entry points."""

import hashlib
import json
import random

from ..execution import performance


MAX_SELECTED_SAMPLES = 1000


def validate_request_count(count):
    """Bound utilization requests, not the original candidate population."""
    if type(count) is not int or not 1 <= count <= MAX_SELECTED_SAMPLES:
        raise ValueError(f"Stochastic sample count must be an integer from 1 to {MAX_SELECTED_SAMPLES}.")


def select_seeded_ids(count: int, available: int, seed: int) -> list[int]:
    """Select distinct positive sample IDs in reproducible sorted order."""
    validate_request_count(count)
    if count > available:
        raise ValueError(f"Sample count must be between 1 and {available}.")
    return sorted(random.Random(seed).sample(range(1, available + 1), count))


def build_seeded_plan(material, temperature, count, seed, *, backend):
    """Bind the seeded draw to the published dataset and check its unchanged bytes.

    Keep the hosted plan shape and checksum timing independent of statistical
    selection. The direct exporter performs its own checks within its existing
    file lifetime and uses the same ID selection function.
    """
    validate_request_count(count)
    import tables

    from .. import dataset as published

    dataset = published._dataset_path(material)
    dataset_sha256 = published._sha256(dataset)
    with tables.open_file(dataset, mode="r") as data:
        metadata, dataset_id = published._dataset_metadata(data, material, temperature, backend)
        sample_ids = select_seeded_ids(count, metadata["n_samples"], seed)
    if published._sha256(dataset) != dataset_sha256:
        raise ValueError("The dataset changed during selection.")
    return {"material": material, "temperature_k": temperature, "selection_seed": seed,
            "sample_ids": sample_ids, "dataset_id": dataset_id,
            "dataset_sha256": dataset_sha256}


def validate_seeded_plan(plan, dataset_id, available):
    """Verify a hosted seeded draw against its recorded dataset and seed."""
    ids = plan["sample_ids"]
    if dataset_id != plan["dataset_id"] or ids != select_seeded_ids(
            len(ids), available, plan["selection_seed"]):
        raise ValueError("The selected sample IDs or dataset identity changed.")


def _digest(plan):
    """Hash the scientific plan; independently bind optional report data."""
    payload = {key: value for key, value in plan.items()
               if key not in ("selection_plan_sha256", "report_characterization")}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _report_digest(plan_digest, characterization):
    payload = {"selection_plan_sha256": plan_digest, "data": characterization}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def report_data(plan):
    """Read an independently bound report payload, never alter scientific provenance."""
    if plan is None or "report_characterization" not in plan:
        return None
    envelope = plan["report_characterization"]
    if (not isinstance(envelope, dict) or set(envelope) != {"data", "sha256"}
            or not isinstance(envelope["data"], dict)
            or "selection_plan_sha256" not in plan
            or envelope["sha256"] != _report_digest(plan["selection_plan_sha256"], envelope["data"])):
        raise ValueError("Report characterization checksum mismatch.")
    return envelope["data"]


def manifest_entry(plan):
    """Return the optional manifest metadata for a statistical plan."""
    if plan is not None and "selection_policy" in plan:
        return {"policy": plan["selection_policy"], "plan_sha256": plan["selection_plan_sha256"]}
    return None


def build_statistical_plan(material, temperature, count, seed, *, backend, n_jobs):
    """Evaluate the published candidate population and bind the selected IDs.

    Parameters
    ----------
    material : str
        Published material identifier.
    temperature : float
        Requested calculation temperature in kelvin.
    count, seed : int
        Number of selected stochastic samples and reproducibility seed.
    backend : str
        Export backend whose required reconstruction metadata is validated.
    n_jobs : int
        TARA worker request for thermodynamic scanning.

    Returns
    -------
    dict
        JSON-compatible selection plan with the dataset checksum and policy.
    """
    validate_request_count(count)
    import tables

    from .. import dataset as published
    from . import statistical_selection, thermodynamic_scan

    dataset = published._dataset_path(material)
    with tables.open_file(dataset, mode="r") as data:
        metadata, dataset_id = published._dataset_metadata(data, material, temperature, backend)
    available = metadata["n_samples"]
    dataset_hash = published._sha256(dataset)
    scan = thermodynamic_scan.ThermodynamicScan(
        dataset, temperature, thermodynamic_scan.QUALIFICATION_PROPERTIES, available, n_jobs=n_jobs,
    )
    result = statistical_selection.select_from_scan(scan, count, seed=seed, characterize=True)
    if published._sha256(dataset) != dataset_hash:
        raise ValueError("The dataset changed during statistical selection.")
    # Keep the in-process plan identical to its serialized representation.
    policy = {**result.policy, "properties": list(result.policy["properties"])}
    plan = {
        "material": material, "temperature_k": temperature, "count": count,
        "selection_seed": seed, "sample_ids": list(result.selected_ids),
        "dataset_id": dataset_id, "dataset_sha256": dataset_hash, "selection_policy": policy,
    }
    plan["selection_plan_sha256"] = _digest(plan)
    if result.characterization is not None:
        plan["report_characterization"] = {
            "data": result.characterization,
            "sha256": _report_digest(plan["selection_plan_sha256"], result.characterization),
        }
    validate_statistical_plan(plan, dataset_id, available)
    report = performance.current()
    if report is not None:
        report.request["selection_workers"] = scan.workers
        for stage, seconds in result.timings.items():
            report.add(f"selection_{stage}", seconds)
    return plan


def validate_statistical_plan(plan, dataset_id, available):
    """Validate statistical IDs and provenance without rerunning the selector.

    Parameters
    ----------
    plan : dict
        JSON-compatible selection plan from the shared selector.
    dataset_id : str
        Dataset identity read by the export stage.
    available : int
        Number of stochastic samples in that dataset.
    """
    ids = plan["sample_ids"]
    count = plan.get("count")
    validate_request_count(count)
    if (not isinstance(ids, list)
            or len(ids) != count or any(type(sample) is not int or not 1 <= sample <= available for sample in ids)
            or ids != sorted(set(ids))):
        raise ValueError("Invalid statistical selection plan sample IDs or count.")
    policy = plan.get("selection_policy")
    if not isinstance(policy, dict) or policy.get("method") != "ensemble_statistical":
        raise ValueError("Invalid statistical selection policy.")
    eligible = policy.get("inlier_count")
    if (dataset_id != plan["dataset_id"] or dataset_id != policy.get("dataset_id")
            or policy.get("requested_count") != count or policy.get("candidate_count") != available
            or policy.get("first_sample_id") != 1 or type(eligible) is not int or not count <= eligible <= available
            or policy.get("temperature_k") != plan["temperature_k"]
            or policy.get("seed") != plan["selection_seed"]):
        raise ValueError("Statistical selection provenance does not match the request or dataset.")
    if plan.get("selection_plan_sha256") != _digest(plan):
        raise ValueError("Statistical selection plan checksum mismatch.")
    report_data(plan)
