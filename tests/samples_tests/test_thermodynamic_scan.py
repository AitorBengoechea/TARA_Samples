"""Regression checks for ordered thermodynamic scanning and worker cleanup."""

from contextlib import closing, nullcontext
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from tara_samples.export import generate_sample_endf as export
from tara_samples.selection import thermodynamic_scan as scan


class ScanWorkerAllocationTests(unittest.TestCase):
    """Exercise the local automatic scan cap independently of the test host."""

    def test_local_automatic_allocation_uses_actual_batch_count(self):
        """Cap small jobs by batches and large jobs by the local worker limit."""
        cases = ((1, 1, 1), (9, 9, 1), (20, 20, 4), (30, 30, 6),
                 (1957, 62, 8), (1957, 3, 3))
        with patch.dict(os.environ, {}, clear=True):
            for batches, available, expected in cases:
                with self.subTest(batches=batches, available=available):
                    with patch.object(scan.parallel_tasks, "worker_count", return_value=available) as resolve:
                        self.assertEqual(scan._scan_worker_count(-1, batches), expected)
                    resolve.assert_called_once_with(-1, batches)

    def test_explicit_and_managed_allocations_follow_tara(self):
        """Retain explicit counts and the scheduler or hosted worker policy."""
        cases = (({}, 16), ({"SLURM_JOB_ID": "7"}, -1), ({"SLURM_CPUS_PER_TASK": "16"}, -1),
                 ({"GITHUB_ACTIONS": "true"}, -1), ({"TARA_SAMPLES_RUNTIME_IMAGE": "image"}, -1))
        for environment, request in cases:
            with self.subTest(environment=environment, request=request), patch.dict(os.environ, environment, clear=True):
                with patch.object(scan.parallel_tasks, "worker_count", return_value=16) as resolve:
                    self.assertEqual(scan._scan_worker_count(request, 20), 16)
                resolve.assert_called_once_with(request, 20)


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
