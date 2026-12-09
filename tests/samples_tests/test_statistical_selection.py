"""Regression coverage for reproducible statistical sample selection."""

from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from importlib.util import find_spec
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tara_samples.export import generate_sample_endf as export
from tara_samples.selection import statistical_selection as selection
from tara_samples.selection import thermodynamic_scan


@unittest.skipUnless(find_spec("sklearn"), "Statistical selection requires the scientific runtime")
class StatisticalSelectionTests(unittest.TestCase):
    """Check calibration, deterministic assignment and invalid input handling."""

    def test_scan_rejects_malformed_results_before_selection(self):
        """Reject broadcastable features and IDs outside the exact requested span."""
        import numpy as np

        ids = np.array([4, 5, 6])
        values = np.ones((3, 2))
        cases = (
            (ids, values[:1]), (ids, values[:, :1]), (ids, [[1], [1, 2], [1]]),
            (ids, values.astype(complex)), (ids, np.full((3, 2), np.nan)),
            (ids.astype(float), values), (ids[:, None], values),
            ([4, 4, 6], values), ([4, 6, 5], values),
            (ids[:2], values[:2]), ([4, 5, 6, 7], np.ones((4, 2))),
        )
        for batch_ids, batch_values in cases:
            with self.subTest(ids=batch_ids, features=batch_values):
                scan = SimpleNamespace(
                    count=3, first_id=4, calculation=SimpleNamespace(properties=("cv", "teff")),
                    batches=lambda: (result for result in [(batch_ids, batch_values)]),
                )
                with patch.object(selection, "_select_ensemble") as select:
                    with self.assertRaises(ValueError):
                        selection.select_from_scan(scan, 2)
                    select.assert_not_called()

    def test_scoring_threads_preserve_selection_across_batch_boundaries(self):
        """Keep the exact mask, IDs and policy for uneven prediction batches."""
        import numpy as np

        features = np.random.default_rng(16).normal(size=(521, 4))
        ids = np.arange(1, len(features) + 1)
        scan = SimpleNamespace(
            count=len(ids), first_id=1, workers=1,
            calculation=SimpleNamespace(dataset_id="test", temperature_k=293.6, properties=(
                "cv", "teff", "entropy", "zero_point_energy",
            )),
            batches=lambda: (batch for batch in ((ids, features),)),
        )
        with (
            patch.object(selection, "_SCORE_BATCH_SIZE", 65),
            patch.object(selection, "ThreadPoolExecutor", wraps=ThreadPoolExecutor) as executor,
            patch.object(
                selection, "version",
                side_effect=lambda name: "test-tara" if name == "tara" else version(name),
            ),
        ):
            serial = selection.select_from_scan(scan, 10, calibration_size=200)
            executor.assert_not_called()
            scan.workers = 8
            concurrent = selection.select_from_scan(scan, 10, calibration_size=200)
            executor.assert_called_once_with(max_workers=4)
        np.testing.assert_array_equal(concurrent.inlier_mask, serial.inlier_mask)
        self.assertEqual(concurrent.selected_ids, serial.selected_ids)
        self.assertEqual(concurrent.policy, serial.policy)

    def test_seeded_calibration_reproduces_selection_with_correlated_features(self):
        """Keep selected outcomes stable and exclude a distant synthetic cluster."""
        import numpy as np

        rng = np.random.default_rng(16)
        points = np.vstack((rng.normal(size=(500, 3)), rng.normal(12, 1, (30, 3))))
        features = np.column_stack((points, 2 * points[:, 0]))
        ids = np.arange(10, len(features) + 10)
        first = selection.select_ensemble(ids, features, 10, seed=2**63 + 13, calibration_size=200)
        second = selection.select_ensemble(ids, features, 10, seed=2**63 + 13, calibration_size=200)
        self.assertEqual(first.selected_ids, second.selected_ids)
        np.testing.assert_array_equal(first.inlier_mask, second.inlier_mask)
        self.assertFalse(first.inlier_mask[-30:].any())
        self.assertEqual(tuple(sorted(set(first.selected_ids))), first.selected_ids)
        self.assertEqual(len(first.selected_ids), 10)
        self.assertEqual(first.policy["calibration_count"], 200)
        self.assertTrue(np.all(np.isin(first.selected_ids, ids[first.inlier_mask])))
        parts = {name: seconds for name, seconds in first.timings.items() if name.startswith("calibration_")}
        self.assertEqual(set(parts), {"calibration_standardization", "calibration_elbow_neighbors",
                                     "calibration_pca", "calibration_density_neighbors",
                                     "calibration_core_ranking", "calibration_svm_fit"})
        self.assertTrue(all(seconds >= 0 for seconds in parts.values()))
        self.assertLessEqual(sum(parts.values()), first.timings["calibration"])

    def test_reports_insufficient_inliers_and_rejects_nonfinite_values(self):
        """Report a shortage and fail before fitting nonfinite features."""
        import numpy as np

        ids = np.arange(1, 5)
        values = np.arange(8, dtype=float).reshape(4, 2)
        with patch.object(selection, "_classify", return_value=(np.array([True, False, False, False]), 4, {})):
            with self.assertRaisesRegex(ValueError, "Only 1 statistical inliers qualify; requested 2"):
                selection.select_ensemble(ids, values, 2)
        values[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            selection.select_ensemble(ids, values, 2)
        with self.assertRaisesRegex(ValueError, "strictly increasing positive"):
            selection.select_ensemble([0, 1, 2, 3], values, 2)
        with self.assertRaisesRegex(ValueError, "strictly increasing positive"):
            selection.select_ensemble([1, 1, 2, 3], values, 2)

    def test_calibration_budget_is_enforced(self):
        """Cap the data given to the legacy-style dynamic neighbor search."""
        import numpy as np

        size = selection.DEFAULT_CALIBRATION_SIZE
        ids = np.arange(1, size + 22)
        with patch.object(selection, "_classify", wraps=selection._classify) as classify:
            result = selection.select_ensemble(ids, np.ones((len(ids), 2)), 3)
        self.assertEqual(len(classify.call_args.args[1]), size)
        self.assertEqual(result.selected_ids, (1, 2, 3))
        self.assertEqual(result.policy["cluster_seed"], 42)
        with self.assertRaisesRegex(ValueError, "Calibration size"):
            selection.select_ensemble(ids, np.ones((len(ids), 2)), 3, calibration_size=size + 1)

    def test_batched_neighbors_match_full_query(self):
        """Keep the legacy kth-neighbor distances when splitting query rows."""
        import numpy as np
        from sklearn.neighbors import NearestNeighbors

        points = np.random.default_rng(42).normal(size=(64, 4))
        model = NearestNeighbors(n_neighbors=17, n_jobs=1).fit(points)
        expected = model.kneighbors(points)[0][:, -1]
        with patch.object(selection, "_NEIGHBOR_QUERY_ROWS", 11):
            np.testing.assert_array_equal(selection._kth_distances(points, 17), expected)

    def test_density_center_matches_exhaustive_search(self):
        """Preserve the exact center on random data, ties and near ties."""
        import numpy as np

        rng = np.random.default_rng(42)
        grid = np.linspace(-1.0, 1.0, 256)[:, None]
        near_tie = grid.copy()
        near_tie[127] = np.nextafter(near_tie[127], np.inf)
        cases = ((rng.normal(size=(257, 4)), 64), (grid, 64), (near_tie, 64),
                 (np.repeat(grid[:128], 2, axis=0), 2), (np.zeros((256, 1)), 64))
        for points, k in cases:
            with self.subTest(k=k, first=points[0].tolist()):
                reference = np.argmin(selection._kth_distances(points, k))
                self.assertEqual(selection._density_center(points, k), reference)

    def test_unverified_density_screen_falls_back_to_full_search(self):
        """Use exhaustive ranks if the radius query excludes the best probe."""
        import numpy as np

        points = np.random.default_rng(42).normal(size=(256, 4))
        reference = np.argmin(selection._kth_distances(points, 64))
        with patch("sklearn.neighbors.KDTree") as tree:
            tree.return_value.query_radius.return_value = np.zeros(len(points), dtype=int)
            self.assertEqual(selection._density_center(points, 64), reference)

    def test_centroid_collisions_choose_distinct_ids_with_stable_ties(self):
        """Resolve equal distances across tiles and assign each ID at most once."""
        import numpy as np

        ids = np.array([3, 5, 9, 20])
        values = np.array([[-3.0], [-1.0], [1.0], [3.0]])
        with (
            patch("sklearn.cluster.MiniBatchKMeans") as kmeans,
            patch.object(selection, "_SCORE_BATCH_SIZE", 2),
        ):
            kmeans.return_value.fit.return_value.cluster_centers_ = np.zeros((2, 1))
            self.assertEqual(selection._representatives(ids, values, 2, 42), (5, 9))


@unittest.skipUnless(os.environ.get("TARA_SAMPLES_NATIVE_THERMO") == "1", "Native statistical selection is opt-in")
class NativeStatisticalSelectionTests(unittest.TestCase):
    """Qualify the selector on matching stored candidates from two scan schedules."""

    def test_same_sample_ids_across_worker_counts_and_batch_sizes(self):
        """Require identical eligibility and selection across a graphite case boundary."""
        import numpy as np
        import tables

        dataset = export._dataset_path("graphite")
        with tables.open_file(dataset, "r") as data:
            first = int(data.root.case_index[0]["stop_sample_id"]) - 100
        results = []
        for workers, size in ((1, 32), (2, 64)):
            scan = thermodynamic_scan.ThermodynamicScan(
                dataset, 293.6, thermodynamic_scan.QUALIFICATION_PROPERTIES, 200,
                first_id=first, n_jobs=workers, batch_size=size,
            )
            results.append(selection.select_from_scan(scan, 10, seed=42, calibration_size=128))
        np.testing.assert_array_equal(results[0].inlier_mask, results[1].inlier_mask)
        self.assertEqual(results[0].selected_ids, results[1].selected_ids)
        self.assertEqual(results[0].policy, results[1].policy)
        self.assertNotIn("mass_amu", results[0].policy)
