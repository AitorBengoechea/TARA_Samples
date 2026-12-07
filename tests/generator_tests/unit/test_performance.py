"""Deterministic tests for timing accounting and run isolation."""

import csv
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dataset_generation.reporting.performance import (collect_performance, material_scope, measure, record_batch,
                                            record_dataset)
from dataset_generation.reporting.performance_report import write_material_reports


class PerformanceTests(unittest.TestCase):
    def test_inclusive_timings_and_batch_counts(self):
        # Enter/exit run, stream, callback and inner stages at known times.
        with patch("dataset_generation.reporting.performance.perf_counter", side_effect=[0, 1, 2, 3, 5, 6, 8, 10]):
            with collect_performance() as run, material_scope("graphite") as metrics:
                with measure("stream"):
                    with measure("callback"):
                        with measure("thermodynamics_with_preparation"):
                            record_batch(512, 510)
        self.assertEqual(run.seconds, {"run_total": 10.})
        self.assertEqual(metrics.seconds, {"stream": 7., "callback": 4., "thermodynamics_with_preparation": 2.})
        self.assertEqual(metrics.sampling_seconds, 3.)
        self.assertEqual(metrics.rejected_duplicates, 2)
        self.assertEqual(metrics.evaluated_candidates, 512)

    def test_failed_calls_and_material_isolation(self):
        with collect_performance() as run:
            with material_scope("graphite") as a:
                with self.assertRaisesRegex(ValueError, "fixture"), measure("stage"):
                    raise ValueError("fixture")
                with measure("stage"):
                    record_batch(3, 2)
            with material_scope("beryllium") as b, measure("stage"):
                record_batch(4, 4)
            with material_scope("graphite") as again:
                self.assertIs(again, a)
        self.assertEqual(a.calls, {"stage": 2})
        self.assertEqual(a.failed_calls, {"stage": 1})
        self.assertEqual(b.calls, {"stage": 1})
        self.assertEqual(b.failed_calls, {})
        self.assertEqual(a.rejected_duplicates, 1)
        self.assertEqual(b.rejected_duplicates, 0)
        self.assertEqual(set(run.materials), {"graphite", "beryllium"})

    def test_context_restored_after_exception(self):
        with collect_performance() as outer:
            with material_scope("graphite") as material:
                with self.assertRaises(RuntimeError):
                    with collect_performance() as inner, material_scope("other"):
                        raise RuntimeError("fixture")
                record_batch(1, 1)
        self.assertEqual(inner.failed_calls, {"run_total": 1})
        self.assertEqual(material.accepted_candidates, 1)
        self.assertEqual(set(outer.materials), {"graphite"})
        with material_scope("outside") as outside, measure("disabled"):
            self.assertIsNone(outside)
            record_batch(100, 100)
        self.assertEqual(material.evaluated_candidates, 1)


    def test_report_contains_measured_values_and_current_dataset_identity(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp) / "performance_report"
            with collect_performance() as run, material_scope("graphite") as metrics:
                run.production = True
                run.software = {"generator_version": "fixture", "tara_version": "1.2.3"}
                metrics.requested_candidates = 10
                metrics.sampling_method = "latin_hypercube"
                metrics.batch_size = 512
                with measure("generation_total"):
                    record_dataset(dataset_id="new-id", candidate_cases=2)
                    record_batch(10, 8)
                    record_dataset(stored_cases=1)
                    metrics.staged_hdf5_bytes = 1024
                with measure("acceptance"):
                    metrics.acceptance_checks_attempted = metrics.acceptance_checks_passed = 2
                    metrics.acceptance_failures = 0
                with measure("endf_generation_njoy"):
                    pass
                stages = ("ensemble_thermodynamics", "ensemble_property_store", "ensemble_statistics",
                          "ensemble_histograms", "ensemble_characterization_write")
                for stage in stages:
                    metrics.add(stage, .125, False)
                run.published = True
            write_material_reports(directory, run)
            path = directory / "graphite.txt"
            report = path.read_text()
            for text in ("Dataset ID (current staging attempt): new-id", "Run status: PUBLISHED",
                         "TARA version: 1.2.3", "Candidate cases: 2", "Stored cases: 1",
                         "Accepted by duplicate index: 8", "Rejected duplicates: 2",
                         "Duplicate rejection (%): 20.000000", "ENDF checks passed: 2",
                         "endf_generation_njoy | ", "run_total | ",
                         "HDF5 bytes per accepted stochastic sample (includes fixed metadata): 128.000000"):
                self.assertIn(text, report)
            with (directory / "summary.csv").open(newline="") as handle:
                row = next(csv.DictReader(handle))
            for stage in stages:
                self.assertIn(f"{stage} | 0.125000 | 1 | 0", report)
                self.assertEqual(float(row[stage + "_seconds"]), .125)
            self.assertEqual({p.name for p in directory.iterdir()}, {"graphite.txt", "summary.csv"})

    def test_report_overwrite_does_not_inherit_previous_dataset_identity(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "graphite.txt"
            path.write_text("old-id")
            other = directory / "beryllium.txt"
            other.write_text("untouched")
            with collect_performance() as run:
                run.production = True
                run.error = "fixture run error"
                with self.assertRaises(RuntimeError), material_scope("graphite"), measure("generation_total"):
                    raise RuntimeError("fixture generation error")
            write_material_reports(directory, run)
            report = path.read_text()
            self.assertNotIn("old-id", report)
            self.assertIn("Dataset ID (current staging attempt): not available", report)
            self.assertIn("Material status: FAILED", report)
            self.assertIn("fixture generation error", report)
            self.assertIn("fixture run error", report)
            self.assertIn("PUBLICATION NOT CONFIRMED", report)
            self.assertEqual(other.read_text(), "untouched")

    def test_report_path_failures_are_nonfatal_and_do_not_follow_symlinks(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "performance_report"
            directory.mkdir()
            target = root / "target.txt"
            target.write_text("untouched")
            (directory / "graphite.txt").symlink_to(target)
            with collect_performance() as run:
                run.production = True
                with material_scope("graphite"):
                    pass
                with material_scope("beryllium"):
                    pass
            with redirect_stderr(StringIO()) as errors:
                write_material_reports(directory, run)
            self.assertIn("Cannot write performance report for graphite", errors.getvalue())
            self.assertEqual(target.read_text(), "untouched")
            self.assertTrue((directory / "beryllium.txt").is_file())
            link = root / "report_link"
            link.symlink_to(directory, target_is_directory=True)
            with redirect_stderr(StringIO()) as errors:
                write_material_reports(link, run)
            self.assertIn("Cannot prepare performance reports", errors.getvalue())

    def test_summary_current_run_metrics_and_failed_material(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            with collect_performance() as run:
                run.production = True
                run.error = "failure, with comma\nand newline"
                with material_scope("graphite") as metrics:
                    metrics.requested_candidates = 10
                    metrics.dataset_id = "test-id"
                    metrics.staged_hdf5_bytes = 1024
                    metrics.add("generation_total", 2., False)
                    metrics.add("stream", 1.5, False)
                    metrics.add("callback", 1., False)
                    metrics.add("duplicate_index", .25, False)
                    record_batch(10, 8)
                with self.assertRaises(RuntimeError), material_scope("water"), measure("configuration"):
                    raise RuntimeError("fixture failure")
                with material_scope("unstarted"):
                    pass
            write_material_reports(directory, run)
            with (directory / "summary.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["material"] for r in rows], ["graphite", "water", "unstarted"])
            graphite, water, unstarted = rows
            self.assertEqual(graphite["dataset_id"], "test-id")
            self.assertEqual(graphite["accepted_candidates"], "8")
            self.assertEqual(float(graphite["rejection_pct"]), 20.)
            self.assertEqual(float(graphite["sampling_seconds"]), .5)
            self.assertEqual(float(graphite["evaluated_per_generation_second"]), 5.)
            self.assertEqual(float(graphite["hdf5_bytes_per_accepted_sample"]), 128.)
            self.assertEqual(float(graphite["duplicate_index_seconds"]), .25)
            self.assertEqual(graphite["endf_generation_njoy_seconds"], "")
            self.assertEqual(water["material_status"], "FAILED")
            self.assertEqual(water["generation_total_seconds"], "")
            self.assertEqual(water["rejection_pct"], "")
            self.assertEqual(unstarted["material_status"], "GENERATION NOT STARTED")
            for row in rows:
                self.assertEqual(row["run_error"], run.error)
                self.assertEqual(row["run_status"], "PUBLICATION NOT CONFIRMED")
                self.assertEqual(row["shared_run_total_seconds"], graphite["shared_run_total_seconds"])

    def test_summary_replaces_previous_run_and_ignores_nonproduction(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            for name in ("graphite", "beryllium"):
                with collect_performance() as run, material_scope(name):
                    run.production = True
                write_material_reports(directory, run)
            path = directory / "summary.csv"
            previous = path.read_bytes()
            with path.open(newline="") as handle:
                self.assertEqual([r["material"] for r in csv.DictReader(handle)], ["beryllium"])
            self.assertTrue((directory / "graphite.txt").is_file())
            with collect_performance() as run, material_scope("other"):
                pass
            write_material_reports(directory, run)
            self.assertEqual(path.read_bytes(), previous)

    def test_summary_write_failure_is_nonfatal(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            target = directory / "target.txt"
            target.write_text("unchanged")
            (directory / "summary.csv").symlink_to(target)
            with collect_performance() as run, material_scope("graphite"):
                run.production = True
            with redirect_stderr(StringIO()) as errors:
                write_material_reports(directory, run)
            self.assertIn("Cannot write performance summary", errors.getvalue())
            self.assertEqual(target.read_text(), "unchanged")
            self.assertTrue((directory / "graphite.txt").is_file())


if __name__ == "__main__":
    unittest.main()
