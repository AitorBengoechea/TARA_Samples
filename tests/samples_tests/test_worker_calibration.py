"""Exercise opt-in calibration policy and local receipt safeguards."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tara_samples.execution import worker_calibration as cache
from tara_samples.selection import optimize_workers as optimize
from tara_samples.selection import thermodynamic_scan as scan


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "cache"
        self.context = {"host": "test", "budget": 12, "numba_ceiling": 8, "source_sha256": "v1"}
        self.receipt = {"runtime": self.context, "batch_size": 512, "batch_count": 40,
                        "small": False, "layout": (5, 2), "all_outputs_match": True}

    def test_missing_receipt_has_no_runtime_probe_or_writes(self):
        with patch.object(cache, "cache_root", return_value=self.root), \
                patch.object(cache, "runtime_context") as runtime:
            self.assertIsNone(cache.load_layout(40, 512, False))
            runtime.assert_not_called()
            self.assertFalse(self.root.exists())

    def test_receipt_requires_same_runtime_batch_size_and_workload_class(self):
        with patch.object(cache, "cache_root", return_value=self.root), \
                patch.object(cache, "runtime_context", return_value=self.context) as runtime:
            path = cache.save_receipt(self.receipt)
            before = path.read_bytes()
            self.assertEqual(cache.load_layout(40, 512, False), (5, 2))
            self.assertEqual(cache.load_layout(400, 512, False), (5, 2))
            self.assertIsNone(cache.load_layout(40, 128, False))
            self.assertIsNone(cache.load_layout(10, 512, True))
            self.assertIsNone(cache.load_layout(4, 512, False))
            for changed in ({"host": "other"}, {"budget": 8}, {"numba_ceiling": 1},
                            {"source_sha256": "v2"}):
                runtime.return_value = {**self.context, **changed}
                self.assertIsNone(cache.load_layout(40, 512, False))
            self.assertEqual(path.read_bytes(), before)

    def test_invalid_profiles_fall_back_without_replacement(self):
        with patch.object(cache, "cache_root", return_value=self.root), \
                patch.object(cache, "runtime_context", return_value=self.context):
            path = cache.save_receipt(self.receipt)
            original = json.loads(path.read_text())
            for change in ({"schema": 0}, {"runtime": {}}, {"all_outputs_match": False},
                           {"layout": [7, 2]}, {"layout": [9, 1]}, {"layout": [1, 8]},
                           {"layout": [True, 1]}, {"layout": [1, 1.0]}, {"layout": None}):
                with self.subTest(change=change):
                    path.write_text(json.dumps({**original, **change}))
                    before = path.read_bytes()
                    self.assertIsNone(cache.load_layout(40, 512, False))
                    self.assertEqual(path.read_bytes(), before)
            path.write_text("not JSON")
            self.assertIsNone(cache.load_layout(40, 512, False))

    def test_failed_or_unqualified_save_preserves_previous_receipt(self):
        with patch.object(cache, "cache_root", return_value=self.root):
            path = cache.save_receipt(self.receipt)
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                cache.save_receipt({**self.receipt, "all_outputs_match": False})
            with patch.object(cache.os, "replace", side_effect=OSError("failed write")):
                with self.assertRaises(OSError):
                    cache.save_receipt({**self.receipt, "layout": (4, 2)})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(path.parent.iterdir()), [path])


class RuntimeIdentityTests(unittest.TestCase):
    def test_editable_tara_source_changes_invalidate_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs = {}
            for name in ("core", "analyzer", "common", "input_output", "parallel_execution"):
                if name == "parallel_execution":
                    source = root / "parallel_execution.py"
                    source.write_text("version = 1\n")
                    specs[name] = SimpleNamespace(origin=str(source), submodule_search_locations=None)
                else:
                    package = root / name
                    package.mkdir()
                    source = package / "__init__.py"
                    source.write_text("version = 1\n")
                    specs[name] = SimpleNamespace(origin=str(source), submodule_search_locations=[str(package)])
            with patch.object(cache.util, "find_spec", side_effect=specs.__getitem__):
                initial = cache._source_digest()
                self.assertEqual(cache._source_digest(), initial)
                (root / "core" / "kernel.py").write_text("version = 2\n")
                changed = cache._source_digest()
                self.assertNotEqual(changed, initial)
                (root / "core" / "kernel.py").write_text("version = 3\n")
                self.assertNotEqual(cache._source_digest(), changed)

    def test_runtime_context_is_json_stable_and_allocation_specific(self):
        numba = SimpleNamespace(config=SimpleNamespace(NUMBA_NUM_THREADS=8,
                                                        THREADING_LAYER_PRIORITY=("tbb", "omp", "workqueue")))
        parallel = SimpleNamespace(resolve_n_jobs=lambda n: 10,
                                   get_mp_context=lambda: SimpleNamespace(get_start_method=lambda: "forkserver"))
        with patch.dict(sys.modules, {"numba": numba, "parallel_execution": parallel}), \
                patch.object(cache, "_source_digest", return_value="source"), \
                patch.object(cache, "_cpu_model", return_value=["CPU"]):
            context = cache.runtime_context()
            self.assertEqual(json.loads(cache._json_bytes(context)), context)
            self.assertEqual(context["budget"], 10)
            self.assertEqual(context["numba_ceiling"], 8)
            self.assertEqual(context["source_sha256"], "source")
            numba.config.NUMBA_NUM_THREADS = 2
            self.assertNotEqual(cache.runtime_context(), context)


class ScreeningTests(unittest.TestCase):
    def test_shortlists_respect_cpu_budget_and_numba_ceiling(self):
        for budget in (1, 2, 3, 4, 6, 8, 10, 12, 62):
            for ceiling in (1, 2, 5, 8):
                for batch_count in (10, 40):
                    with self.subTest(budget=budget, ceiling=ceiling, batches=batch_count):
                        context = {"budget": budget, "numba_ceiling": ceiling}
                        small = batch_count <= 20
                        with patch.dict(sys.modules, {"parallel_execution": SimpleNamespace(
                                resolve_n_jobs=lambda n: budget)}):
                            portable = scan._scan_layout(-1, batch_count)
                        default, layouts = optimize._shortlist(batch_count, small, context, portable)
                        self.assertIn(default, layouts)
                        self.assertIn((1, 1), layouts)
                        self.assertEqual(len(layouts), len(set(layouts)))
                        self.assertTrue(all(cache.eligible(pair, batch_count, small, context) for pair in layouts))

    def test_screen_repeats_finalists_and_prefers_near_best_resources(self):
        layouts = ((1, 1), (4, 2), (5, 2), (6, 1))
        speeds = {(1, 1): 20., (4, 2): 10.4, (5, 2): 10., (6, 1): 12.}
        trial = Mock(side_effect=lambda pair: {"science": {"exact": True},
                                               "seconds": speeds[pair], "scan_seconds": 1.})
        winner, reference, records, finalists = optimize._screen(layouts, (4, 2), trial, Mock())
        self.assertEqual(winner, (4, 2))
        self.assertEqual(reference, {"exact": True})
        self.assertEqual(len(records), 8)  # four screens, two finalists repeated twice
        self.assertEqual(trial.call_count, 9)  # plus warmup
        self.assertEqual({tuple(record["layout"]) for record in finalists}, {(4, 2), (5, 2)})

    def test_screen_always_repeats_portable_comparator_and_rejects_mismatch(self):
        layouts = ((1, 1), (4, 2), (5, 2), (6, 1))
        speeds = {(1, 1): 20., (4, 2): 15., (5, 2): 10., (6, 1): 11.}
        trial = Mock(side_effect=lambda pair: {"science": {"exact": True},
                                               "seconds": speeds[pair], "scan_seconds": 1.})
        _, _, records, finalists = optimize._screen(layouts, (4, 2), trial, Mock())
        self.assertEqual(len(records), 10)
        self.assertIn((4, 2), [record["layout"] for record in finalists])
        trial.side_effect = lambda pair: {"science": {"exact": pair == (1, 1)},
                                          "seconds": 1., "scan_seconds": 1.}
        with self.assertRaisesRegex(ValueError, "Scientific outputs differ"):
            optimize._screen(layouts, (4, 2), trial, Mock())

    def test_failed_science_or_changed_runtime_never_publishes(self):
        context = {"budget": 10, "numba_ceiling": 8}
        plan = SimpleNamespace(batch_count=10, calculation=SimpleNamespace(dataset_id="test"))
        with patch.object(scan, "ThermodynamicScan", return_value=plan), \
                patch.object(scan, "_scan_layout", return_value=(1, 5)), \
                patch.object(cache, "runtime_context", return_value=context) as runtime, \
                patch.object(cache, "save_receipt") as save, \
                patch.object(optimize, "_screen", side_effect=ValueError("science mismatch")) as screen:
            with self.assertRaisesRegex(ValueError, "science mismatch"):
                optimize.optimize("test.h5", 293.6, 100, 512, progress=Mock())
            save.assert_not_called()
            screen.side_effect = None
            screen.return_value = ((1, 3), {"exact": True}, [], [])
            runtime.side_effect = [context, {**context, "budget": 8}]
            with self.assertRaisesRegex(ValueError, "allocation changed"):
                optimize.optimize("test.h5", 293.6, 100, 512, progress=Mock())
            save.assert_not_called()
            runtime.side_effect = None
            receipt, path = optimize.optimize("test.h5", 293.6, 100, 512, save=False, progress=Mock())
            self.assertEqual(receipt["layout"], (1, 3))
            self.assertIsNone(path)
            save.assert_not_called()
            receipt, path = optimize.optimize("test.h5", 293.6, 100, 512, progress=Mock())
            save.assert_called_once_with(receipt)
            self.assertIs(path, save.return_value)

    def test_calibration_hashes_ordered_production_batches(self):
        import hashlib
        import numpy as np

        batches = [(np.array([1, 2], dtype=np.int64), np.ones((2, 4))),
                   (np.array([3], dtype=np.int64), np.full((1, 4), 2.))]
        # Bypass only HDF5 planning; the wrapper must consume the production iterator.
        with patch.object(scan.ThermodynamicScan, "__init__", return_value=None), \
                patch.object(scan.ThermodynamicScan, "batches", side_effect=lambda: (batch for batch in batches)):
            plan = optimize._CalibrationScan("test.h5", 293.6, 3, 2, (4, 2))
            self.assertEqual(list(plan.batches()), batches)
            self.assertEqual(plan.ids_digest.hexdigest(), hashlib.sha256(
                np.concatenate([ids for ids, _ in batches]).tobytes()).hexdigest())
            self.assertEqual(plan.features_digest.hexdigest(), hashlib.sha256(
                np.concatenate([values for _, values in batches]).tobytes()).hexdigest())
            self.assertEqual((plan.workers, plan.numba_threads), (4, 2))


class ScanIntegrationTests(unittest.TestCase):
    def test_automatic_standard_properties_use_receipt_but_explicit_requests_do_not(self):
        attrs = SimpleNamespace(schema_version=6, metadata_json='{"n_samples": 21}', dataset_id="test")
        data = SimpleNamespace(root=SimpleNamespace(_v_attrs=attrs))
        blocks = [scan._BlockRange(f"/b{i}", i, i, i + 1) for i in range(1, 22)]
        with patch.dict(sys.modules, {
                "tables": SimpleNamespace(open_file=lambda *a, **k: nullcontext(data)),
                "parallel_execution": SimpleNamespace(resolve_n_jobs=lambda n: min(n, 10) if n > 0 else 10)}), \
                patch.object(scan.published, "_validate_temperature"), \
                patch.object(scan, "_scan_ranges", return_value=blocks), \
                patch.object(cache, "load_layout", return_value=(5, 2)) as load:
            automatic = scan.ThermodynamicScan("test.h5", 293.6, scan.QUALIFICATION_PROPERTIES, 21)
            self.assertEqual((automatic.workers, automatic.numba_threads, automatic.layout_source),
                             (5, 2, "calibrated"))
            load.assert_called_once_with(21, 512, False)
            explicit = scan.ThermodynamicScan("test.h5", 293.6, scan.QUALIFICATION_PROPERTIES, 21, n_jobs=3)
            custom = scan.ThermodynamicScan("test.h5", 293.6, ("cv",), 21)
            self.assertEqual((explicit.workers, explicit.numba_threads, explicit.layout_source), (3, 1, "explicit"))
            self.assertEqual((custom.workers, custom.numba_threads, custom.layout_source), (4, 2, "portable"))
            load.assert_called_once()
            load.return_value = None
            default = scan.ThermodynamicScan("test.h5", 293.6, scan.QUALIFICATION_PROPERTIES, 21)
            self.assertEqual((default.workers, default.numba_threads, default.layout_source), (4, 2, "portable"))


if __name__ == "__main__":
    unittest.main()
