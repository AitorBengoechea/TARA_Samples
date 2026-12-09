"""Select representative inliers from on-demand TARA thermodynamic features."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass
from importlib.metadata import version
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import ndarray

from . import thermodynamic_scan
from ..execution import performance
from .. import dataset as published


DEFAULT_CALIBRATION_SIZE = 20_000
_SCORE_BATCH_SIZE = 8192
_MAX_SCORING_WORKERS = 4
_CENTROID_BATCH_SIZE = 32
_NEIGHBOR_QUERY_ROWS = 128
_INITIAL_NEIGHBORS = 5
_SVM_NU = 0.05
_KMEANS_BATCH_SIZE = 1024


@dataclass(frozen=True)
class StatisticalSelection:
    """Hold the selected IDs, classification diagnostics and reproducibility data.

    Attributes
    ----------
    selected_ids : tuple of int
        Original stochastic IDs in ascending order.
    inlier_mask : numpy.ndarray
        Boolean inlier decisions in input order.
    policy : dict
        Selection method, inputs to the fitted algorithm and population counts.
    timings : dict
        Elapsed wall time in seconds for each computed stage.
    characterization : dict or None
        Optional compact report summary, separate from the selection policy.
    """

    selected_ids: tuple[int, ...]
    inlier_mask: "ndarray"
    policy: dict
    timings: dict
    characterization: dict | None = None


def _validate_request(count, available, seed, calibration_size):
    """Validate selection size and reproducibility settings.

    Parameters
    ----------
    count, available : int
        Requested output size and available candidate count.
    seed : int
        Nonnegative random seed for calibration and clustering.
    calibration_size : int
        Maximum number of candidates used to fit the statistical model.
    """
    if type(count) is not int or not 1 <= count <= available:
        raise ValueError(f"Selected sample count must be between 1 and {available}.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Selection seed must be a nonnegative integer.")
    if type(calibration_size) is not int or not 2 <= calibration_size <= DEFAULT_CALIBRATION_SIZE:
        raise ValueError(f"Calibration size must be between 2 and {DEFAULT_CALIBRATION_SIZE}.")


def _core_size(standardized):
    """Estimate the calibration core size from the k-distance elbow.

    Parameters
    ----------
    standardized : numpy.ndarray
        Calibration rows standardized by feature.

    Returns
    -------
    int
        Estimated number of calibration rows in the dense core.
    """
    import numpy as np
    n = len(standardized)
    curve = np.sort(_kth_distances(standardized, min(_INITIAL_NEIGHBORS, n)))
    spread = curve[-1] - curve[0]
    if np.isclose(spread, 0.0):
        return n
    # In normalized coordinates the endpoint chord is y = x.
    deviation = np.abs((curve - curve[0]) / spread - np.linspace(0, 1, n))
    return int(np.argmax(deviation)) + 1


def _kth_distances(points, neighbors):
    """Return kth-neighbor distances without retaining an all-row neighbor table.

    Parameters
    ----------
    points : numpy.ndarray
        Calibration coordinates used for both fitting and querying.
    neighbors : int
        Rank of the requested neighbor, including the query point itself.

    Returns
    -------
    numpy.ndarray
        One distance per calibration row in input order.
    """
    from sklearn.neighbors import NearestNeighbors

    model = NearestNeighbors(n_neighbors=neighbors, n_jobs=1).fit(points)
    return _query_kth_distances(model, points)


def _query_kth_distances(model, points):
    """Query a fitted neighbor model in bounded row batches.

    Parameters
    ----------
    model : sklearn.neighbors.NearestNeighbors
        Model fitted on the complete calibration population at the desired rank.
    points : numpy.ndarray
        Query coordinates in input order.

    Returns
    -------
    numpy.ndarray
        One kth-neighbor distance per query row.
    """
    import numpy as np

    kth = np.empty(len(points), dtype=np.float64)
    for first in range(0, len(points), _NEIGHBOR_QUERY_ROWS):
        rows = slice(first, first + _NEIGHBOR_QUERY_ROWS)
        distances, _ = model.kneighbors(points[rows])
        kth[rows] = distances[:, -1]
    return kth


def _density_center(points, neighbors):
    """Find the first minimum kth-neighbor distance using exact queries.

    Parameters
    ----------
    points : numpy.ndarray
        Whitened float64 calibration coordinates in sample order.
    neighbors : int
        Rank defining local density, including the query point itself.

    Returns
    -------
    int
        Position of the density center. Ties favor the earliest row.
    """
    import numpy as np
    from sklearn.neighbors import KDTree, NearestNeighbors

    if len(points) <= _NEIGHBOR_QUERY_ROWS:
        return int(np.argmin(_kth_distances(points, neighbors)))

    model = NearestNeighbors(n_neighbors=neighbors, n_jobs=1).fit(points)
    probes = np.linspace(0, len(points) - 1, num=_NEIGHBOR_QUERY_ROWS, dtype=np.intp)
    probe_distances = _query_kth_distances(model, points[probes])
    best_probe = int(np.argmin(probe_distances))
    upper = float(probe_distances[best_probe])
    # Expand the exact probe bound outward to include ties and accommodate
    # floating-point differences between distance and radius comparisons.
    scale = max(upper, float(np.max(np.abs(points))))
    margin = 64 * np.finfo(np.float64).eps * points.shape[1] * scale
    radius = np.nextafter(upper + margin, np.inf)
    if not np.isfinite(radius) or radius <= 0.0:
        return int(np.argmin(_query_kth_distances(model, points)))

    # A row with fewer than k neighbors within this radius cannot improve
    # on the probe. Resolve the actual rank using the original fitted model.
    counts = KDTree(points, metric="euclidean").query_radius(points, r=radius, count_only=True)
    if counts[probes[best_probe]] < neighbors:
        return int(np.argmin(_query_kth_distances(model, points)))
    candidates = np.flatnonzero(counts >= neighbors)
    distances = _query_kth_distances(model, points[candidates])
    return int(candidates[np.argmin(distances)])


def _fit_core(standardized, core_size, timings):
    """Fit the legacy-style SVM to the density peak's nearest calibration rows.

    Parameters
    ----------
    standardized : numpy.ndarray
        Calibration rows standardized by feature.
    core_size : int
        Number of rows to use for SVM training.
    timings : dict
        Calibration wall times in seconds, updated in place.

    Returns
    -------
    sklearn.svm.OneClassSVM
        Fitted RBF classifier in standardized property coordinates.
    """
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.svm import OneClassSVM

    start = perf_counter()
    pca = PCA(whiten=True)
    projected = pca.fit_transform(standardized)
    singular = pca.singular_values_
    # Discard numerically singular axes before whitening correlated features.
    cutoff = singular[0] * max(standardized.shape) * np.finfo(np.float64).eps
    keep = singular > cutoff
    if not np.any(keep):
        raise ValueError("Calibration has no resolvable feature variation.")
    whitened = projected[:, keep]
    timings["calibration_pca"] = perf_counter() - start
    start = perf_counter()
    k = min(len(whitened), max(5, core_size // 4))
    center = whitened[_density_center(whitened, k)]
    timings["calibration_density_neighbors"] = perf_counter() - start
    start = perf_counter()
    distances_to_center = np.sum((whitened - center) ** 2, axis=1)
    rows = np.argsort(distances_to_center, kind="stable")[:core_size]
    timings["calibration_core_ranking"] = perf_counter() - start
    start = perf_counter()
    model = OneClassSVM(kernel="rbf", nu=_SVM_NU, gamma="scale").fit(standardized[rows])
    timings["calibration_svm_fit"] = perf_counter() - start
    return model


def _score_candidates(features, scaler, model, scoring_workers):
    """Classify ordered feature rows in bounded batches using a fitted model.

    Parameters
    ----------
    features : numpy.ndarray
        Float64 feature matrix in original sample order.
    scaler, model : StandardScaler, OneClassSVM
        Fitted standardization and classification models.
    scoring_workers : int
        Number of CPUs available to scoring after the scan.

    Returns
    -------
    numpy.ndarray
        Boolean inlier mask in the original sample order.
    """
    import numpy as np

    workers = min(scoring_workers, _MAX_SCORING_WORKERS)
    pool = (ThreadPoolExecutor(max_workers=workers)
            if workers > 1 and len(features) > _SCORE_BATCH_SIZE else nullcontext())
    eligible = np.empty(len(features), dtype=bool)
    with pool as executor:
        for begin in range(0, len(features), _SCORE_BATCH_SIZE):
            rows = slice(begin, begin + _SCORE_BATCH_SIZE)
            standardized = scaler.transform(features[rows])
            if executor is None or len(standardized) < workers:
                labels = model.predict(standardized)
            else:
                # Keep the slice order when predictions complete at different times.
                parts = np.array_split(standardized, workers)
                labels = np.concatenate(tuple(executor.map(model.predict, parts)))
            eligible[rows] = labels == 1
    return eligible


def _classify(features, calibration_rows, scoring_workers):
    """Fit on the calibration subset and classify all candidates in batches.

    Parameters
    ----------
    features : numpy.ndarray
        Finite float64 property values, with one row per candidate.
    calibration_rows : numpy.ndarray
        Increasing row positions in the calibration subset.
    scoring_workers : int
        Number of CPUs available for prediction.

    Returns
    -------
    tuple
        Boolean inlier mask, fitted core size and stage timings.
    """
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    start = perf_counter()
    calibration = features[calibration_rows]
    if np.all(calibration == calibration[0]):
        if not np.all(features == calibration[0]):
            raise ValueError("Calibration has no feature variation. Increase the calibration size.")
        return np.ones(len(features), dtype=bool), len(calibration), {
            "calibration": perf_counter() - start, "scoring": 0.0,
        }

    stage_start = perf_counter()
    scaler = StandardScaler()
    standardized = scaler.fit_transform(calibration)
    timings = {"calibration_standardization": perf_counter() - stage_start}
    stage_start = perf_counter()
    estimated = _core_size(standardized)
    timings["calibration_elbow_neighbors"] = perf_counter() - stage_start
    core_size = min(len(calibration), max(10, estimated))
    model = _fit_core(standardized, core_size, timings)
    fitted = perf_counter()
    eligible = _score_candidates(features, scaler, model, scoring_workers)
    return eligible, core_size, {"calibration": fitted - start, **timings, "scoring": perf_counter() - fitted}


def _nearest_positions(centers, points, used):
    """Find nearest available candidates in bounded distance tiles.

    Parameters
    ----------
    centers, points : numpy.ndarray
        Centroids and candidates in the same standardized feature space.
        Candidate rows are sorted by original sample ID.
    used : numpy.ndarray
        Boolean exclusion mask for already assigned candidates.

    Returns
    -------
    numpy.ndarray
        Nearest candidate position for each centroid. Distance ties favor
        the smaller original sample ID.
    """
    import numpy as np
    from scipy.spatial.distance import cdist

    positions = np.full(len(centers), -1, dtype=np.intp)
    for first in range(0, len(centers), _CENTROID_BATCH_SIZE):
        group = centers[first:first + _CENTROID_BATCH_SIZE]
        group_positions = positions[first:first + len(group)]
        best = np.full(len(group), np.inf)
        for begin in range(0, len(points), _SCORE_BATCH_SIZE):
            end = min(begin + _SCORE_BATCH_SIZE, len(points))
            distances = cdist(group, points[begin:end], metric="sqeuclidean")
            distances[:, used[begin:end]] = np.inf
            local = distances.argmin(axis=1)
            distance = distances[np.arange(len(group)), local]
            closer = distance < best
            group_positions[closer] = begin + local[closer]
            best[closer] = distance[closer]
    if np.any(positions < 0):
        raise ValueError("Could not match an available candidate to a centroid.")
    return positions


def _representatives(ids, points, count, cluster_seed):
    """Select distinct inliers nearest to seeded MiniBatch K-Means centers.

    Parameters
    ----------
    ids : numpy.ndarray
        Inlier sample IDs in ascending order.
    points : numpy.ndarray
        Corresponding feature rows. The caller owns this array.
    count : int
        Number of distinct inliers to select.
    cluster_seed : int
        NumPy-derived 32-bit random seed for scikit-learn clustering.

    Returns
    -------
    tuple of int
        Chosen sample IDs in ascending order.
    """
    import numpy as np
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.preprocessing import StandardScaler

    if count == len(ids) or np.all(points == points[0]):
        return tuple(map(int, ids[:count]))

    standardized = StandardScaler(copy=False).fit_transform(points)
    model = MiniBatchKMeans(
        n_clusters=count, random_state=cluster_seed, batch_size=_KMEANS_BATCH_SIZE,
        n_init="auto", compute_labels=False,
    )
    centers = model.fit(standardized).cluster_centers_
    used = np.zeros(len(ids), dtype=bool)
    nearest = _nearest_positions(centers, standardized, used)
    for index, position in enumerate(nearest):
        if used[position]:
            position = _nearest_positions(centers[index:index + 1], standardized, used)[0]
        used[position] = True
    return tuple(map(int, ids[used]))


def select_ensemble(sample_ids, features, count, *, seed=42, calibration_size=DEFAULT_CALIBRATION_SIZE):
    """Select representative statistical inliers from candidate features.

    Parameters
    ----------
    sample_ids : array_like
        Strictly increasing, unique positive original sample IDs.
    features : array_like
        Finite numeric feature matrix in sample ID order.
    count : int
        Required number of selected samples.
    seed : int, optional
        Selection seed for calibration membership and cluster fitting.
    calibration_size : int, optional
        Maximum size of the seeded calibration subset.

    Returns
    -------
    StatisticalSelection
        Inlier decisions, selected IDs, policy provenance and stage timings.
    """
    return _select_ensemble(sample_ids, features, count, seed, calibration_size, scoring_workers=1)


def _select_ensemble(sample_ids, features, count, seed, calibration_size, scoring_workers):
    """Select representatives with the CPU budget of the calling workflow.

    Parameters
    ----------
    sample_ids, features : array_like
        Ordered original sample IDs and corresponding finite feature rows.
    count, seed, calibration_size : int
        Selection size, reproducibility seed and maximum calibration size.
    scoring_workers : int
        Number of CPUs available for prediction.

    Returns
    -------
    StatisticalSelection
        Inlier decisions, selected IDs, policy provenance and stage timings.
    """
    import numpy as np
    from threadpoolctl import threadpool_limits

    ids, values = np.asarray(sample_ids), np.asarray(features)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 1) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("Candidate IDs must be strictly increasing positive integers.")
    _validate_request(count, len(ids), seed, calibration_size)
    if values.ndim != 2 or values.shape[0] != len(ids) or not values.shape[1] or values.dtype.kind not in "fiu":
        raise ValueError("Provide a numeric feature matrix with one nonempty row per candidate.")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Candidate features must be finite.")

    calibration_count = min(len(ids), calibration_size)
    seed_sequence = np.random.SeedSequence(seed)
    calibration_seed, clustering_seed = seed_sequence.spawn(2)
    if calibration_count == len(ids):
        calibration_rows = np.arange(len(ids))
    else:
        rng = np.random.default_rng(calibration_seed)
        calibration_rows = np.sort(rng.choice(len(ids), size=calibration_count, replace=False))
    # Native scikit-learn seeds also reproduce the legacy clustering stream.
    cluster_seed = seed if seed < 2**32 else int(clustering_seed.generate_state(1)[0])
    with threadpool_limits(limits=1):
        inliers, core_size, timings = _classify(values, calibration_rows, scoring_workers)
        inlier_count = int(np.count_nonzero(inliers))
        if inlier_count < count:
            raise ValueError(f"Only {inlier_count} statistical inliers qualify; requested {count}.")
        start = perf_counter()
        selected = _representatives(ids[inliers], values[inliers], count, cluster_seed)
        timings["selection"] = perf_counter() - start

    policy = {
        "method": "ensemble_statistical", "policy_version": 2,
        "seed": seed, "cluster_seed": cluster_seed, "calibration_size": calibration_size,
        "calibration_count": calibration_count, "core_training_count": core_size,
        "candidate_count": len(ids), "inlier_count": inlier_count, "requested_count": count,
        "initial_neighbors": _INITIAL_NEIGHBORS, "svm_nu": _SVM_NU, "svm_gamma": "scale",
        "kmeans_batch_size": _KMEANS_BATCH_SIZE, "numpy_version": version("numpy"),
        "scipy_version": version("scipy"), "scikit_learn_version": version("scikit-learn"),
    }
    return StatisticalSelection(selected, inliers, policy, timings)


def select_from_scan(scan, count, *, seed=42, calibration_size=DEFAULT_CALIBRATION_SIZE,
                     characterize=False):
    """Evaluate the scan and select from its complete candidate population.

    Parameters
    ----------
    scan : ThermodynamicScan
        Prepared native TARA scan of the requested candidate population.
    count : int
        Number of representative inliers to select.
    seed : int, optional
        Selection seed.
    calibration_size : int, optional
        Maximum size of the statistical calibration subset.
    characterize : bool, optional
        Retain only compact report summaries; do not repeat the scan.

    Returns
    -------
    StatisticalSelection
        Selection and diagnostics augmented with scan provenance.
    """
    import numpy as np

    _validate_request(count, scan.count, seed, calibration_size)
    started = perf_counter()
    ids = np.empty(scan.count, dtype=np.int64)
    columns = len(scan.calculation.properties)
    features = np.empty((scan.count, columns), dtype=np.float64)
    start = 0
    with closing(scan.batches()) as batches:
        for batch_ids, batch_features in batches:
            batch_ids = np.asarray(batch_ids)
            stop = start + batch_ids.size
            if batch_ids.ndim != 1 or not start < stop <= scan.count:
                raise ValueError("Invalid thermodynamic sample ID batch size or dimensions.")
            batch_ids, batch_features = thermodynamic_scan._validate_batch(
                batch_ids, batch_features, scan.first_id + start, scan.first_id + stop, columns,
            )
            ids[start:stop] = batch_ids
            features[start:stop] = batch_features
            start = stop
    if start != scan.count:
        raise ValueError(f"The thermodynamic scan returned {start} of {scan.count} candidates.")
    elapsed = perf_counter() - started
    result = _select_ensemble(ids, features, count, seed, calibration_size, scoring_workers=scan.workers)
    policy = {
        **result.policy, "dataset_id": scan.calculation.dataset_id,
        "first_sample_id": scan.first_id, "temperature_k": scan.calculation.temperature_k,
        "properties": scan.calculation.properties,
        "tara_version": version("tara"),
    }
    if "msd" in scan.calculation.properties:
        policy["mass_amu"] = scan.calculation.mass_amu
    characterization = None
    timings = {"scan": elapsed, **result.timings}
    if characterize:
        from .characterization import characterize_selection

        started = perf_counter()
        characterization = characterize_selection(scan, ids, features, result, policy)
        timings["report_characterization"] = perf_counter() - started
    return StatisticalSelection(
        result.selected_ids, result.inlier_mask, policy, timings, characterization,
    )


def main():
    """Benchmark statistical selection through the existing headless scan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", help="Material ID in materials/manifest.json")
    parser.add_argument("temperature", type=float, help="Calculation temperature in kelvin")
    parser.add_argument("candidates", type=int, help="Number of stored candidates in the diagnostic scan")
    parser.add_argument("count", type=int, help="Number of representative inliers to select")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-size", type=int, default=DEFAULT_CALIBRATION_SIZE)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--profile", type=Path, help="Write diagnostics to a new JSON file")
    args = parser.parse_args()
    try:
        scan = thermodynamic_scan.ThermodynamicScan(
            published._dataset_path(args.material), args.temperature,
            thermodynamic_scan.QUALIFICATION_PROPERTIES, args.candidates,
            batch_size=args.batch_size, n_jobs=args.n_jobs,
        )
        options = {"seed": args.seed, "calibration_size": args.calibration_size}
        if args.profile is None:
            result = select_from_scan(scan, args.count, **options)
        else:
            if args.profile.exists() or not args.profile.parent.is_dir():
                raise ValueError("Choose a new profile file in an existing directory.")
            report = performance.Report(workers=scan.workers, request={
                "material": args.material, "temperature_k": args.temperature,
                "candidates": scan.count, "count": args.count, "batch_size": scan.batch_size,
                "requested_workers": args.n_jobs, **options,
            })
            with report.capture():
                result = select_from_scan(scan, args.count, **options)
                for stage, seconds in result.timings.items():
                    report.add(f"selection_{stage}", seconds)
            with args.profile.open("x", encoding="utf-8") as stream:
                report.write(stream)
        print(json.dumps({"selected_ids": result.selected_ids, "policy": result.policy,
                          "inlier_mask_sha256": sha256(result.inlier_mask.tobytes()).hexdigest(),
                          "stage_seconds": result.timings, "scan_workers": scan.workers,
                          "scan_batch_size": scan.batch_size}, allow_nan=False))
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
