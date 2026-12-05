"""Build and validate the selection plan shared by local ENDF entry points."""

import hashlib
import json

if __package__:
    from . import performance
else:
    import performance


def _digest(plan):
    """Hash the JSON form of the request, provenance, and selected IDs."""
    payload = {key: value for key, value in plan.items() if key != "selection_plan_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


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
    import tables

    if __package__:
        from . import generate_sample_endf as export
        from . import statistical_selection, thermodynamic_scan
    else:
        import generate_sample_endf as export
        import statistical_selection
        import thermodynamic_scan

    dataset = export._dataset_path(material)
    with tables.open_file(dataset, mode="r") as data:
        metadata, dataset_id = export._dataset_metadata(data, material, temperature, backend)
    available = metadata["n_samples"]
    dataset_hash = export._sha256(dataset)
    scan = thermodynamic_scan.ThermodynamicScan(
        dataset, temperature, thermodynamic_scan.QUALIFICATION_PROPERTIES, available, n_jobs=n_jobs,
    )
    result = statistical_selection.select_from_scan(scan, count, seed=seed)
    if export._sha256(dataset) != dataset_hash:
        raise ValueError("The dataset changed during statistical selection.")
    # Keep the in-process plan identical to its serialized representation.
    policy = {**result.policy, "properties": list(result.policy["properties"])}
    plan = {
        "material": material, "temperature_k": temperature, "count": count,
        "selection_seed": seed, "sample_ids": list(result.selected_ids),
        "dataset_id": dataset_id, "dataset_sha256": dataset_hash, "selection_policy": policy,
    }
    plan["selection_plan_sha256"] = _digest(plan)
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
    if (type(count) is not int or count < 1 or not isinstance(ids, list)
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
