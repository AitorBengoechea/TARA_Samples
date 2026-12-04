"""Exercise bounded scheduling and the NJOY stage contract without native TARA."""

import io
import multiprocessing
import os
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import generate_sample_endf as export, hosted_endf, parallel_tasks


def _pid_and_value(value):
    return os.getpid(), value


def _fail(value):
    if value == 1:
        raise ValueError("worker failed")
    return value


def _spawn_executor(max_workers):
    # Exercise genuine child processes. TARA's pinned executor uses a safe
    # forkserver/spawn context; native TARA is not required for these fixtures.
    return ProcessPoolExecutor(max_workers=max_workers,
                               mp_context=multiprocessing.get_context("spawn"))


class ParallelTaskTests(unittest.TestCase):
    def test_worker_count_respects_tara_and_task_count(self):
        fake = SimpleNamespace(resolve_n_jobs=lambda n: 6 if n == -1 else min(n, 8))
        with patch.dict(sys.modules, {"parallel_execution": fake}):
            self.assertEqual(parallel_tasks.worker_count(-1, 100), 6)
            self.assertEqual(parallel_tasks.worker_count(-1, 2), 2)
            self.assertEqual(parallel_tasks.worker_count(100, 100), 8)
            self.assertEqual(parallel_tasks.worker_count(1, 100), 1)
            for invalid in (0, -2, True, 2.5):
                with self.assertRaises(ValueError):
                    parallel_tasks.worker_count(invalid, 10)
        with self.assertRaises(ValueError):
            parallel_tasks.worker_count(1, 0)

    def test_bounded_lazy_submission(self):
        produced = []

        def calls():
            for i in range(20):
                produced.append(i)
                yield (i,)

        fake = SimpleNamespace(create_executor=ThreadPoolExecutor)
        with patch.dict(sys.modules, {"parallel_execution": fake}):
            stream = parallel_tasks.completed_calls(_pid_and_value, calls(), 2)
            first = next(stream)
            self.assertLessEqual(len(produced), 3)
            results = [first, *stream]
        self.assertEqual(sorted(value for _, value in results), list(range(20)))

    def test_real_child_processes(self):
        fake = SimpleNamespace(create_executor=_spawn_executor)
        with patch.dict(sys.modules, {"parallel_execution": fake}):
            results = list(parallel_tasks.completed_calls(
                _pid_and_value, ((i,) for i in range(8)), 2))
        self.assertEqual(sorted(value for _, value in results), list(range(8)))
        self.assertTrue(all(pid != os.getpid() for pid, _ in results))

    def test_worker_failure_propagates(self):
        fake = SimpleNamespace(create_executor=_spawn_executor)
        with patch.dict(sys.modules, {"parallel_execution": fake}):
            with self.assertRaisesRegex(ValueError, "worker failed"):
                list(parallel_tasks.completed_calls(_fail, ((i,) for i in range(4)), 2))


class ParallelExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # Importable fake scientific APIs in both parent and fresh child
        # processes. The fixture writes the deck text, not scientific ENDF.
        for package in ("processing", "processing/backends", "processing/validators"):
            path = self.root / package
            path.mkdir(parents=True, exist_ok=True)
            (path / "__init__.py").touch()
        (self.root / "processing/backends/njoy_processor.py").write_text(
            "from pathlib import Path\n"
            "class NjoyProcessor:\n"
            "    def __init__(self, njoy_exec): pass\n"
            "    def execute_leapr(self, deck, path):\n"
            "        if deck == 'fail': raise RuntimeError('NJOY failed')\n"
            "        Path(path).write_text(deck, encoding='utf-8')\n", encoding="utf-8")
        (self.root / "processing/validators/endf_validator.py").write_text(
            "from pathlib import Path\n"
            "class EndfValidator:\n"
            "    def validate_sab_tape(self, path):\n"
            "        return Path(path).read_text(encoding='utf-8') != 'invalid'\n"
            "    def validate_tsl_temperature(self, path, temperature, sample_id): pass\n",
            encoding="utf-8")
        (self.root / "processing/validators/tsl_temperature.py").write_text(
            "def read_tsl_temperatures(path): return (293.6,)\n", encoding="utf-8")
        fake = SimpleNamespace(resolve_n_jobs=lambda n: 2, create_executor=_spawn_executor)
        # Preserve any installed TARA modules and ensure the fixture takes precedence.
        modules = patch.dict(sys.modules, {"parallel_execution": fake})
        modules.start()
        self.addCleanup(modules.stop)
        for name in list(sys.modules):
            if name == "processing" or name.startswith("processing."):
                del sys.modules[name]
        paths = patch.object(sys, "path", [str(self.root), *sys.path])
        paths.start()
        self.addCleanup(paths.stop)

    def _raw(self, ids, work, n_jobs, *, bad=None):
        work.mkdir()
        with patch.object(export, "_leapr_calls", return_value=(
                (i, bad if i == ids[-1] and bad is not None else f"deck-{i}",
                 work / f"sample_{i:06d}.endf") for i in ids)):
            return dict(export._generate_raw_endf(None, {}, ids, 293.6, "fake", work, n_jobs=n_jobs))

    def test_serial_and_parallel_files_and_validation_match(self):
        ids = [2, 9, 17, 100]
        serial = self._raw(ids, self.root / "serial", 1)
        parallel = self._raw(ids, self.root / "parallel", 2)
        self.assertEqual(set(serial), set(parallel))
        for i in ids:
            self.assertEqual(serial[i].read_bytes(), parallel[i].read_bytes())
        expected = dict(export._validated_files(serial, 293.6, n_jobs=1))
        actual = dict(export._validated_files(parallel, 293.6, n_jobs=2))
        self.assertEqual({i: item[1] for i, item in actual.items()},
                         {i: item[1] for i, item in expected.items()})

    def test_generation_failure_propagates_from_child(self):
        with self.assertRaisesRegex(RuntimeError, "NJOY failed"):
            self._raw([2, 9], self.root / "failed", 2, bad="fail")

    def test_validation_failure_blocks_ace(self):
        ids = [2, 9]
        work = self.root / "invalid"
        raw = self._raw(ids, work, 2, bad="invalid")
        base = self.root / "base.endf"
        base.touch()
        plan = {"sample_ids": ids, "temperature_k": 293.6}
        record = {"runtime": {}}
        with (patch.object(hosted_endf, "_read_generation", return_value=(record, raw)),
              patch.object(export, "_runtime_provenance", return_value={}),
              patch.object(export, "_validate_ace") as ace,
              redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(ValueError, "failed MF 7"):
                hosted_endf.validate(plan, work, base, n_jobs=2)
        ace.assert_not_called()

    def test_parallel_validation_progress_and_ace_use_selected_order(self):
        ids = [2, 9, 17, 100]
        work = self.root / "valid"
        raw = self._raw(ids, work, 2)
        base = self.root / "base.endf"
        base.touch()
        plan = {"sample_ids": ids, "temperature_k": 293.6, "material": "graphite",
                "dataset_id": "fixture", "dataset_sha256": "digest", "selection_seed": 42}
        record = {"runtime": {}, "metadata": {"nuclear_data_library": "JEFF-4.0"}}
        (work / "generation.json").write_text("{}", encoding="utf-8")
        updates = []
        with (patch.object(hosted_endf, "_read_generation", return_value=(record, raw)),
              patch.object(export, "_runtime_provenance", return_value={}),
              patch.object(export, "_validate_ace", return_value="ace") as ace,
              redirect_stdout(io.StringIO())):
            receipt = hosted_endf.validate(plan, work, base, n_jobs=2,
                                           progress=lambda *args: updates.append(args))
        self.assertEqual(updates, [(p, None) for p in (0, 25, 50, 75, 100)] + [(100, "ace")])
        self.assertEqual([x["sample_id"] for x in receipt["manifest"]["samples"]], ids)
        ace.assert_called_once()
        self.assertEqual(ace.call_args.args[0], raw[ids[0]])
