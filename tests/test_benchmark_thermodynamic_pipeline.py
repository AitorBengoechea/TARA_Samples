"""Verify benchmark scheduling and scientific comparison without native engines."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import benchmark_thermodynamic_pipeline as benchmark


class BenchmarkTests(unittest.TestCase):
    def test_schedule_excludes_fresh_cache_and_profiles_from_medians(self):
        configurations = [(1, 256), (-1, 512)]
        trials = list(benchmark._trials(configurations, 2))
        self.assertEqual(trials, [
            ((1, 256), "fresh_cache", 1),
            ((1, 256), "reused_cache", 1), ((1, 256), "reused_cache", 2),
            ((1, 256), "profiled", 1),
            ((-1, 512), "reused_cache", 1), ((-1, 512), "reused_cache", 2),
            ((-1, 512), "profiled", 1),
        ])
        seconds = [100, 2, 4, 90, 8, 10, 90]
        runs = [
            {"workload": "selection", "requested_workers": config[0], "batch_size": config[1],
             "kind": kind, "command_seconds": time}
            for (config, kind, _), time in zip(trials, seconds)
        ]
        self.assertEqual([x["median_command_seconds"] for x in benchmark._warm_medians(runs)], [3, 9])

    def test_scan_detects_changed_inlier_mask_with_identical_selected_ids(self):
        commands = []

        def run(command, log, environment):
            """Supply one result per trial and change eligibility in the last run."""
            commands.append(command)
            if "--profile" in command:
                Path(command[-1]).write_text(json.dumps({"allocated_workers": 1}), encoding="utf-8")
            output = {"selected_ids": [2], "inlier_mask_sha256": "different" if len(commands) == 3 else "first",
                      "policy": {"seed": 42}, "scan_workers": 1}
            log.write_text(json.dumps(output) + "\n", encoding="utf-8")
            self.assertEqual(Path(environment["NUMBA_CACHE_DIR"]).parent, log.parent)
            return 0.1

        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output=Path(directory), repeats=1, material="graphite",
                                   temperature=293.6, candidates=100, count=1, seed=42)
            with patch.object(benchmark, "_run", side_effect=run):
                records = benchmark._benchmark(args, "selection", [(1, 256)])
        self.assertEqual([run["matches_reference"] for run in records], [True, True, False])
        self.assertNotIn("--profile", commands[0])
        self.assertNotIn("--profile", commands[1])
        self.assertIn("--profile", commands[2])
        self.assertEqual(records[2]["profile"]["allocated_workers"], 1)

    def test_archive_comparison_uses_existing_checksum_and_manifest_checks(self):
        first, second = Path("reference.zip"), Path("test.zip")
        with patch.object(benchmark, "compare", return_value={"exact_match": False}) as compare:
            self.assertFalse(benchmark._scientific_match("endf", second, first))
        compare.assert_called_once_with(first, second)
