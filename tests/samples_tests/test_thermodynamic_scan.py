"""Regression checks for ordered thermodynamic scanning and worker cleanup."""

from contextlib import closing, nullcontext
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from tara_samples.export import generate_sample_endf as export
from tara_samples.selection import thermodynamic_scan as scan


class ScanResourceTests(unittest.TestCase):
    """Check scan-specific allocation and thread scope without native TARA."""

    def test_automatic_layout_boundary_and_cpu_budget(self):
        for budget in (1, 2, 3, 4, 5, 6, 7, 8, 10, 62):
            resolve = Mock(return_value=budget)
            with self.subTest(budget=budget), patch.dict(sys.modules, {
                    "parallel_execution": SimpleNamespace(resolve_n_jobs=resolve)}):
                self.assertEqual(scan._scan_layout(-1, 20), (1, min(5, budget)))
                workers = min(4, budget)
                self.assertEqual(scan._scan_layout(-1, 21),
                                 (workers, min(2, budget // workers)))
                for batches in (1, 19, 20, 21, 196, 1957):
                    workers, threads = scan._scan_layout(-1, batches)
                    self.assertLessEqual(workers, batches)
                    self.assertLessEqual(workers * threads, budget)
                resolve.assert_called_with(-1)

    def test_explicit_worker_requests_keep_old_policy(self):
        resolve = Mock(side_effect=lambda n: min(n, 6))
        with patch.dict(sys.modules, {
                "parallel_execution": SimpleNamespace(resolve_n_jobs=resolve)}):
            self.assertEqual(scan._scan_layout(1, 100), (1, 1))
            resolve.assert_not_called()
            self.assertEqual(scan._scan_layout(20, 3), (3, 1))
            self.assertEqual(scan._scan_layout(20, 100), (6, 1))
            self.assertEqual(scan._scan_layout(2, 1), (1, 1))
            for invalid in (0, -2, True, -1.0, None):
                with self.assertRaises(ValueError):
                    scan._scan_layout(invalid, 10)
            for request in (-1, 1, 2):
                with self.assertRaises(ValueError):
                    scan._scan_layout(request, 0)

    def test_topology_boundaries_determine_layout_and_batch_arguments(self):
        import numpy as np
        attrs = SimpleNamespace(schema_version=6, metadata_json='{"n_samples": 21}', dataset_id="test")
        data = SimpleNamespace(root=SimpleNamespace(_v_attrs=attrs))
        blocks = [scan._BlockRange(f"/b{i}", i, i, i + 1) for i in range(1, 22)]
        with patch.dict(sys.modules, {
                "tables": SimpleNamespace(open_file=lambda *a, **k: nullcontext(data)),
                "parallel_execution": SimpleNamespace(resolve_n_jobs=lambda n: 10)}), \
                patch.object(scan.published, "_validate_temperature"), \
                patch.object(scan, "_scan_ranges", return_value=blocks):
            plan = scan.ThermodynamicScan("test.h5", 293.6, ("cv",), 21, batch_size=512)
        self.assertEqual((plan.batch_count, plan.workers, plan.numba_threads), (21, 4, 2))
        seen = []

        def ordered(calls, workers):
            self.assertEqual(workers, 4)
            for calculation, block, start, stop, parallel, threads, profile in calls:
                self.assertTrue(parallel)
                self.assertEqual(threads, 2)
                seen.append(start)
                yield ((np.arange(start, stop), np.ones((stop - start, 1)), ()), None)

        with patch.object(scan, "_ordered_calls", side_effect=ordered):
            self.assertEqual(sum(len(ids) for ids, _ in plan.batches()), 21)
        self.assertEqual(seen, list(range(1, 22)))

    def test_fresh_worker_limits_and_existing_numba_ceiling(self):
        tasks = scan.parallel_tasks
        with patch.dict(os.environ, {"NUMBA_NUM_THREADS": "9", "OPENBLAS_NUM_THREADS": "9"}), \
                patch.dict(sys.modules):
            sys.modules.pop("numba", None)
            tasks.configure_sample_worker_threads(2)
            self.assertEqual(os.environ["NUMBA_NUM_THREADS"], "2")
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "1")
            self.assertEqual(os.environ["NUMEXPR_NUM_THREADS"], "1")
            numba = SimpleNamespace(config=SimpleNamespace(NUMBA_NUM_THREADS=1), set_num_threads=Mock())
            numexpr = SimpleNamespace(set_num_threads=Mock())
            sys.modules.update(numba=numba, numexpr=numexpr)
            tasks.configure_sample_worker_threads(5)
            self.assertEqual(os.environ["NUMBA_NUM_THREADS"], "2")
            tasks.limit_loaded_python_pools(5)
            numba.set_num_threads.assert_called_once_with(1)
            numexpr.set_num_threads.assert_called_once_with(1)
            numba.config.NUMBA_NUM_THREADS = 8
            tasks.limit_loaded_python_pools(2)
            numba.set_num_threads.assert_called_with(2)
            tasks.limit_loaded_python_pools()
            numba.set_num_threads.assert_called_with(1)

    def test_evaluator_sets_thread_limit_and_restores_parent_on_success_or_failure(self):
        calculation = SimpleNamespace(temperature_k=293.6, properties=("cv",), mass_amu=1.)
        batch = SimpleNamespace(energy_grid=SimpleNamespace(tobytes=lambda: b"grid"),
                                density=None, sample_lengths=None)
        sampler = SimpleNamespace(reconstruct_batch=Mock(return_value=batch))
        calculator = SimpleNamespace(evaluate=Mock(return_value=[[1.]]))
        limits = Mock(return_value=nullcontext())
        for parallel in (False, True):
            for maximum, fail in ((8, False), (2, False), (8, True), (2, True)):
                with self.subTest(parallel=parallel, maximum=maximum, fail=fail):
                    previous = maximum
                    numba = SimpleNamespace(config=SimpleNamespace(NUMBA_NUM_THREADS=maximum),
                                            get_num_threads=lambda: previous, set_num_threads=Mock())
                    numexpr = SimpleNamespace(set_num_threads=Mock())
                    modules = {"numba": numba, "numexpr": numexpr,
                               "core.config": SimpleNamespace(TaraConfig=object),
                               "core.sampler.concrete_samplers": SimpleNamespace(TaraSampler=object),
                               "threadpoolctl": SimpleNamespace(threadpool_limits=limits)}
                    error = RuntimeError("replay failed") if fail else None
                    with patch.dict(sys.modules, modules), \
                            patch.object(scan.parallel_tasks, "configure_sample_worker_threads") as configure, \
                            patch.object(scan, "_read_replay", return_value=([1], None, None, None, {}),
                                         side_effect=error), \
                            patch.object(scan, "restore_sampler", return_value=sampler), \
                            patch.object(scan, "_calculator", return_value=calculator):
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, "replay failed"):
                                scan._evaluate(calculation, None, 1, 2, parallel, 5, False)
                        else:
                            self.assertEqual(scan._evaluate(calculation, None, 1, 2, parallel, 5, False),
                                             ([1], [[1.]], ()))
                        if parallel:
                            configure.assert_called_once_with(5)
                            numexpr.set_num_threads.assert_called_once_with(1)
                        else:
                            configure.assert_not_called()
                            numexpr.set_num_threads.assert_not_called()
                    expected = [(min(5, maximum),)]
                    if not parallel:
                        expected.append((previous,))
                    self.assertEqual([c.args for c in numba.set_num_threads.call_args_list], expected)
                    limits.assert_called_with(limits=1)


class OrderedBatchTests(unittest.TestCase):
    """Exercise scheduling without requiring scientific packages or child processes."""

    def test_completed_later_batches_do_not_admit_new_work(self):
        """Keep later results in their slots until the first batch is emitted."""
        futures = [Mock() for _ in range(4)]
        executor = Mock()
        executor.submit.side_effect = futures
        executor_factory = Mock(return_value=nullcontext(executor))
        completed = [1]

        def deliver_first():
            """Simulate batch one completing ahead of batch zero."""
            self.assertEqual(completed, [1])
            self.assertEqual(executor.submit.call_count, 2)
            completed.append(0)
            return 0

        futures[0].result.side_effect = deliver_first
        for index, future in enumerate(futures[1:], 1):
            future.result.return_value = index

        with patch.dict(sys.modules, {"parallel_execution": SimpleNamespace(create_executor=executor_factory)}):
            with closing(scan._ordered_calls(((i,) for i in range(4)), 2)) as batches:
                self.assertEqual(next(batches), 0)
                self.assertEqual(executor.submit.call_count, 2)
                self.assertEqual(next(batches), 1)
                self.assertEqual(executor.submit.call_count, 3)
                self.assertEqual(list(batches), [2, 3])
        executor_factory.assert_called_once_with(max_workers=2)

    def test_closing_early_cancels_pending_batches_and_closes_executor(self):
        """Release the worker pool when a consumer stops after the first result."""
        emitted, pending = Mock(), Mock()
        executor = Mock()
        executor.submit.side_effect = [emitted, pending]
        scoped_executor = MagicMock()
        scoped_executor.__enter__.return_value = executor
        factory = Mock(return_value=scoped_executor)

        with patch.dict(sys.modules, {"parallel_execution": SimpleNamespace(create_executor=factory)}):
            with closing(scan._ordered_calls(((0,), (1,), (2,)), 2)) as batches:
                self.assertIs(next(batches), emitted.result.return_value)

        self.assertEqual(executor.submit.call_count, 2)
        emitted.cancel.assert_not_called()
        pending.cancel.assert_called_once()
        scoped_executor.__exit__.assert_called_once()

    def test_propagates_worker_error_and_cancels_remaining_work(self):
        """Expose the failed batch without dropping or silently substituting it."""
        failed, pending = Mock(), Mock()
        failed.result.side_effect = RuntimeError("batch failed")
        executor = Mock()
        executor.submit.side_effect = [failed, pending]
        factory = Mock(return_value=nullcontext(executor))

        with patch.dict(sys.modules, {"parallel_execution": SimpleNamespace(create_executor=factory)}):
            with self.assertRaisesRegex(RuntimeError, "batch failed"):
                list(scan._ordered_calls(((0,), (1,), (2,)), 2))

        self.assertEqual(executor.submit.call_count, 2)
        pending.cancel.assert_called_once()


@unittest.skipUnless(os.environ.get("TARA_SAMPLES_NATIVE_THERMO") == "1", "Native thermodynamic scan is opt-in")
class NativeThermodynamicScanTests(unittest.TestCase):
    """Compare native process and serial scans against scalar graphite replay."""

    def test_scans_match_scalar_replay_at_two_temperatures(self):
        """Use real stored IDs across a topology boundary and vary scheduling."""
        import json

        import numpy as np
        import tables
        from analyzer.physics import thermodynamics as thermo

        dataset = export._dataset_path("graphite")
        with tables.open_file(dataset, "r") as data:
            first = int(data.root.case_index[0]["stop_sample_id"]) - 4
            ids = list(range(first, first + 9))
            metadata = json.loads(data.root._v_attrs.metadata_json)
            reference = list(export._reconstruct(data, metadata, ids))

        for temperature in (293.6, 600.0):
            expected = []
            for _, spectrum in reference:
                density, energy = thermo._with_debye_tail(spectrum.density_values, spectrum.energy_grid)
                expected.append([
                    thermo.calc_cv_numba(density, energy, temperature),
                    thermo.calc_teff_numba(density, energy, temperature),
                    thermo.calc_entropy_numba(density, energy, temperature),
                    thermo.calc_zero_point_energy_numba(density, energy),
                ])
            for jobs, batch_size in ((1, 2), (2, 3)):
                with self.subTest(temperature=temperature, jobs=jobs, batch_size=batch_size):
                    plan = scan.ThermodynamicScan(
                        dataset, temperature, scan.QUALIFICATION_PROPERTIES, len(ids),
                        first_id=first, batch_size=batch_size, n_jobs=jobs,
                    )
                    batches = list(plan.batches())
                    np.testing.assert_array_equal(np.concatenate([batch[0] for batch in batches]), ids)
                    self.assertTrue(all(len(batch[0]) <= batch_size for batch in batches))
                    np.testing.assert_allclose(
                        np.concatenate([batch[1] for batch in batches]), expected,
                        rtol=1e-12, atol=1e-20, equal_nan=False,
                    )

    def test_automatic_layout_preserves_exact_features_and_selection(self):
        """Exercise both automatic branches with identical native batch shapes."""
        import numpy as np
        from tara_samples.selection import statistical_selection as selection

        dataset = export._dataset_path("graphite")
        for batch_size in (512, 32):
            with self.subTest(batch_size=batch_size):
                results = []
                for jobs in (1, -1):
                    plan = scan.ThermodynamicScan(dataset, 293.6, scan.QUALIFICATION_PROPERTIES,
                                                  1024, batch_size=batch_size, n_jobs=jobs)
                    self.assertEqual(plan.batch_count <= scan._SMALL_SCAN_BATCHES, batch_size == 512)
                    captured = []
                    original_batches = plan.batches

                    def batches():
                        with closing(original_batches()) as stream:
                            for ids, values in stream:
                                captured.append((ids.copy(), values.copy()))
                                yield ids, values

                    with patch.object(plan, "batches", side_effect=batches):
                        result = selection.select_from_scan(plan, 11, seed=42, calibration_size=128)
                    results.append((np.concatenate([ids for ids, _ in captured]),
                                    np.concatenate([values for _, values in captured]), result))
                reference, automatic = results
                np.testing.assert_array_equal(reference[0], automatic[0])
                self.assertEqual(reference[1].tobytes(), automatic[1].tobytes())
                np.testing.assert_array_equal(reference[2].inlier_mask, automatic[2].inlier_mask)
                self.assertEqual(reference[2].selected_ids, automatic[2].selected_ids)
                self.assertEqual(reference[2].policy, automatic[2].policy)
