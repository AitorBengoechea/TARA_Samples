"""The selected output bound must be checked before native processing."""

import unittest
from pathlib import Path
from unittest.mock import patch

from tara_samples.export import generate_sample_endf as cli, hosted_endf, pipeline
from tara_samples.local import launch
from tara_samples.selection import selection_plan as plans


class RequestLimitTests(unittest.TestCase):
    def test_population_bound_does_not_limit_candidates(self):
        for count in (1, 1000):
            plans.validate_request_count(count)
            ids = plans.select_seeded_ids(count, 1_000_000, 42)
            self.assertEqual(len(ids), count)
            self.assertEqual(ids, sorted(set(ids)))
            self.assertTrue(all(1 <= i <= 1_000_000 for i in ids))
            self.assertEqual(launch.validate_request({"material": "graphite",
                "temperature_k": 293.6, "count": count})["count"], count)
        for count in (0, -1, 1001, True, 1.5, None):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "1 to 1000"):
                plans.validate_request_count(count)
        with self.assertRaises(ValueError):
            plans.select_seeded_ids(1000, 999, 42)

    def test_oversized_requests_fail_before_worker_or_dataset_access(self):
        for backend in ("njoy", "ncrystal"):
            with (self.subTest(backend=backend),
                  patch.object(pipeline, "_dataset_path") as access,
                  patch.object(pipeline.parallel_tasks, "worker_count") as workers,
                  patch.object(pipeline.ncrystal_mf7, "resolve_workers") as ncrystal_workers):
                with self.assertRaisesRegex(ValueError, "1 to 1000"):
                    pipeline.generate_bundle("graphite", 293.6, 1001, Path("unused.zip"),
                        seed=42, njoy_exec="unused", backend=backend)
                access.assert_not_called()
                workers.assert_not_called()
                ncrystal_workers.assert_not_called()
        for build, kwargs in ((plans.build_seeded_plan, {}),
                              (plans.build_statistical_plan, {"n_jobs": 1})):
            with self.assertRaisesRegex(ValueError, "1 to 1000"):
                build("graphite", 293.6, 1001, 42, backend="njoy", **kwargs)
        with self.assertRaisesRegex(ValueError, "1 to 1000"):
            hosted_endf.generate({"sample_ids": list(range(1, 1002))}, Path("unused"))

    def test_cli_rejects_oversized_request_before_generation(self):
        with (patch("sys.argv", ["generate_sample_endf", "graphite", "293.6", "1001", "unused.zip"]),
              patch.object(cli, "generate_bundle") as generate,
              self.assertRaises(SystemExit) as error):
            cli.main()
        self.assertEqual(error.exception.code, 1)
        generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
