"""Exercise bounded scheduling and the NJOY stage contract without native TARA."""

import hashlib
import io
import json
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

from tests.samples_tests import compare_endf_bundles
from tara_samples.execution import parallel_tasks, performance
from tara_samples.export import pipeline as export, hosted_endf
from .test_portable_ensemble import write_ensemble_fixture
from .test_report_xs import fixture_report_xs

# Load C-extension dependencies before any sys.modules fixture snapshots;
# re-importing PyTables after a mock restores sys.modules can break Col identity.
try:
    import numpy as np
    import tables
except ImportError:
    tables = None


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
            "import os, time\n"
            "class NjoyProcessor:\n"
            "    def __init__(self, njoy_exec): pass\n"
            "    def execute_leapr(self, deck, path):\n"
            "        if deck == 'fail': raise RuntimeError('NJOY failed')\n"
            "        parent = Path(path).parent\n"
            "        if (parent / '.overlap-required').exists():\n"
            "            from threadpoolctl import threadpool_info\n"
            "            assert os.environ['OPENBLAS_NUM_THREADS'] == '1'\n"
            "            assert all(p['num_threads'] == 1 for p in threadpool_info())\n"
            "            if deck == 'deck-6':\n"
            "                deadline = time.monotonic() + 10\n"
            "                while not (parent / '.ace-start').exists():\n"
            "                    if time.monotonic() > deadline: raise RuntimeError('ACE did not overlap')\n"
            "                    time.sleep(.01)\n"
            "        Path(path).write_text(deck, encoding='utf-8')\n", encoding="utf-8")
        (self.root / "processing/validators/endf_validator.py").write_text(
            "from pathlib import Path\n"
            "class EndfValidator:\n"
            "    def validate_sab_tape(self, path):\n"
            "        return Path(path).read_text(encoding='utf-8') != 'invalid'\n"
            "    def validate_tsl_temperature(self, path, temperature, sample_id): return (293.6,)\n",
            encoding="utf-8")
        (self.root / "processing/validators/tsl_temperature.py").write_text(
            "def read_tsl_temperatures(path): return (293.6,)\n", encoding="utf-8")
        ace_package = self.root / "processing/pipelines"
        ace_package.mkdir()
        (ace_package / "__init__.py").touch()
        (ace_package / "ace_pipeline.py").write_text(
            "from pathlib import Path\n"
            "import time\n"
            "class UniversalAcePipeline:\n"
            "    def __init__(self, njoy_exec, n_jobs): assert n_jobs == 1\n"
            "    def run_from_directory(self, base_endf_path, temperature, tsl_directory, output_dir):\n"
            "        source = Path(tsl_directory)\n"
            "        parent = source.parent\n"
            "        if Path(base_endf_path).read_bytes() == b'fail': raise RuntimeError('ACE failed')\n"
            "        if (parent / '.overlap-required').exists():\n"
            "            with (parent / '.ace-start').open('x') as marker: marker.write(source.name)\n"
            "            deadline = time.monotonic() + 10\n"
            "            while not (parent / 'sample_000006.endf').exists():\n"
            "                if time.monotonic() > deadline: raise RuntimeError('ACE did not overlap')\n"
            "                time.sleep(.01)\n"
            "        out = Path(output_dir) / (source.stem + '.ace')\n"
            "        out.parent.mkdir(parents=True, exist_ok=True)\n"
            "        out.write_bytes(source.read_bytes() + Path(base_endf_path).read_bytes())\n"
            "        return {source.stem: str(out)}\n", encoding="utf-8")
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

    def test_profile_counts_generation_and_validation_tasks(self):
        ids = [2, 9, 17, 100]
        for workers in (1, 2):
            report = performance.Report(workers=workers, request={})
            with report.capture():
                raw = self._raw(ids, self.root / f"profile-{workers}", workers)
                checked = dict(export._validated_files(raw, 293.6, n_jobs=workers))
            self.assertEqual(set(checked), set(ids))
            for stage in ("njoy_generation", "endf_validation"):
                self.assertEqual(sum(v["tasks"] for v in report.tasks[stage].values()), len(ids))
            self.assertIn("reconstruction_and_deck_preparation", report.stages)

    def _dataset_fixture(self):
        """Use actual HDF5 reads and importable synthetic TARA scientific APIs."""
        if tables is None:
            self.skipTest("PyTables and NumPy required for HDF5 multiprocessing fixture")
        try:
            import threadpoolctl
        except ImportError:
            self.skipTest("threadpoolctl required for the unified worker fixture")
        packages = ("core", "core/data", "core/sampler", "input_output", "input_output/leapr",
                    "processing/deck_builders")
        for name in packages:
            path = self.root / name
            path.mkdir(parents=True, exist_ok=True)
            (path / "__init__.py").touch()
        modules = {
            "core/config.py": "class TaraConfig:\n    def __init__(self, **kw): pass\n",
            "core/data/input_pdos.py": "class PhononSpectra:\n    @staticmethod\n    def from_standardized(*a, **kw): return 0\n",
            "core/sampler/concrete_samplers.py": "class TaraSampler:\n    def __init__(self, **kw): pass\n    def reconstruct_sample(self, **kw): return int(kw['spatial_multipliers'][0])\n",
            "input_output/leapr/core.py": "class LeaprFile:\n    def __init__(self, *a): pass\n",
            "input_output/leapr/workflows.py": "def serialize_leapr_spectrum(template, spectrum, **kw): return 'invalid' if spectrum == 99 else f'deck-{spectrum}'\n",
            "processing/deck_builders/leapr_builder.py": "def build_leapr_deck_from_module(module): return module\n",
        }
        for name, source in modules.items():
            (self.root / name).write_text(source, encoding="utf-8")
        for name in list(sys.modules):
            if name.split('.')[0] in ('core', 'input_output'):
                del sys.modules[name]
        dataset = self.root / "fixture.h5"
        metadata = {"auto_normalize_reference": True}
        with tables.open_file(dataset, 'w') as data:
            def json_node(group, name, value):
                data.create_array(group, name, np.frombuffer(json.dumps(value).encode(), dtype=np.uint8))
            ref = data.create_group('/', 'reference')
            ref._v_attrs.sample_id = 0
            ref._v_attrs.original_starts_at_zero = True
            data.create_array(ref, 'energy_ev', [0., 1.])
            data.create_array(ref, 'density_per_ev', [0., 1.])
            recon = data.create_group('/', 'reconstruction')
            njoy = data.create_group(recon, 'njoy')
            params = {key: None for key in ('module_call_line', 'file_units_line', 'title', 'run_control_params',
                'material_info', 'principal_scatterer', 'secondary_scatterer', 'grid_params', 'alpha_grid',
                'beta_grid', 'stop_card_found')}
            params['temperature_block'] = {'nd': 0, 'ni': 2, 'delta': 1.}
            json_node(njoy, 'parameters_json', params)
            data.create_table('/', 'case_index', obj=np.array([(1, 1, 6), (2, 6, 11)], dtype=[
                ('case_id', 'i4'), ('first_sample_id', 'i4'), ('stop_sample_id', 'i4')]))
            samples = data.create_group('/', 'samples')
            for case_id, first in ((1, 1), (2, 6)):
                case = data.create_group(samples, f'case_{case_id:06d}')
                case._v_attrs.evaluation_mode = 'fixture'
                json_node(case, 'config_json', {})
                json_node(case, 'generation_json', {'amplitude_method': 'fixture', 'spatial_method': 'fixture'})
                block = data.create_group(case, 'block_000001')
                block._v_attrs.first_sample_id = first
                block._v_attrs.stop_sample_id = first + 5
                data.create_array(block, 'boundaries_ev', [0., 1.])
                data.create_array(block, 'sample_id', list(range(first, first + 5)))
                data.create_array(block, 'spatial_multipliers', [[i] for i in range(first, first + 5)])
        return dataset, metadata

    def test_unified_pool_reconstructs_and_validates_actual_hdf5_rows(self):
        dataset, metadata = self._dataset_fixture()
        import tables
        ids = [1, 2, 3, 4, 5, 6, 7, 9, 10, 0]
        serial, parallel = self.root / 'serial', self.root / 'parallel'
        serial.mkdir(); parallel.mkdir()
        updates = []
        report = performance.Report(workers=2, request={})
        with tables.open_file(dataset, 'r') as data:
            expected = export._generate_endf(data, metadata, ids, 293.6, 'fake', serial, n_jobs=1)
            with report.capture():
                actual = export._generate_endf(data, metadata, ids, 293.6, 'fake', parallel,
                    n_jobs=-1, progress=lambda done, total: updates.append((done, total)))
        self.assertEqual(set(actual), set(ids))
        self.assertEqual(actual[0][0].read_bytes(), b'deck-0')
        for i in ids:
            self.assertEqual(expected[i][0].read_bytes(), actual[i][0].read_bytes())
            self.assertEqual(expected[i][1], actual[i][1])
        self.assertEqual(updates, [(i, len(ids)) for i in range(1, len(ids) + 1)])
        self.assertIn('parallel_sample_pipeline', report.stages)
        for stage in ('reconstruction_and_deck_preparation', 'njoy_generation', 'endf_validation'):
            self.assertEqual(sum(v['tasks'] for v in report.tasks[stage].values()), len(ids))
            self.assertNotIn(str(os.getpid()), report.tasks[stage])
        self.assertEqual(set(report.tasks['njoy_generation']), set(report.tasks['endf_validation']))

    def test_small_batches_prioritize_the_first_selected_ace_sample(self):
        ids = list(range(1, 101))
        base = Path("base.endf")
        for workers in (6, 10):
            batches = list(export._sample_batches(ids, workers, base))
            self.assertEqual(batches[0], ([1], base))
            self.assertEqual([i for batch, _ in batches for i in batch], ids)
            self.assertTrue(all(b is None for _, b in batches[1:]))
            self.assertLessEqual(max(map(lambda item: len(item[0]), batches)), 2)

    def test_ace_overlaps_with_other_samples_in_spawned_workers(self):
        dataset, metadata = self._dataset_fixture()
        work = self.root / 'overlap'
        work.mkdir()
        (work / '.overlap-required').touch()
        base = self.root / 'base.endf'
        base.write_bytes(b'base')
        receipts = []
        report = performance.Report(workers=2, request={})
        with patch.dict(os.environ, {'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4'}):
            with tables.open_file(dataset, 'r') as data, report.capture():
                checked = export._generate_endf(data, metadata, [1, 6, 7, 9], 293.6, 'fake', work,
                                                n_jobs=2, ace_base=base, ace_results=receipts)
            self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'], '4')
        self.assertEqual(set(checked), {1, 6, 7, 9})
        self.assertEqual(len(receipts), 1)
        self.assertEqual((work / '.ace-start').read_text(), 'sample_000001.endf')
        digest = export._accept_ace_receipt(receipts[0], 1, checked[1][0], base)
        self.assertEqual(digest, hashlib.sha256(b'deck-1base').hexdigest())
        self.assertEqual(sum(v['tasks'] for v in report.tasks['ace_conversion_and_hash'].values()), 1)
        self.assertNotIn(str(os.getpid()), report.tasks['ace_conversion_and_hash'])
        self.assertLessEqual(len(report.tasks['sample_pipeline_batch']), 2)
        checked[1][0].write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'receipt does not match'):
            export._accept_ace_receipt(receipts[0], 1, checked[1][0], base)

    def test_overlapping_ace_failure_blocks_bundle_publication(self):
        dataset, metadata = self._dataset_fixture()
        metadata.update(material='graphite', state='solid', temperature_model='fixed_vdos',
                        n_samples=10, nuclear_data_library='JEFF-4.0')
        with tables.open_file(dataset, 'a') as data:
            data.root._v_attrs.schema_version = 6
            data.root._v_attrs.metadata_json = json.dumps(metadata)
            data.root._v_attrs.dataset_id = 'fixture'
        base = self.root / 'base.endf'
        base.write_bytes(b'fail')
        output = self.root / 'result.zip'
        with (patch.object(export, '_dataset_path', return_value=dataset),
              patch.object(export.portable_ensemble, 'write_ensemble', side_effect=write_ensemble_fixture),
              patch.object(export, '_runtime_provenance', return_value={}),
              patch.object(export.report_xs, 'calculate', side_effect=fixture_report_xs) as xs,
              redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(RuntimeError, 'ACE failed'):
                export.generate_bundle('graphite', 293.6, 4, output, seed=42,
                                       base_endf=base, njoy_exec='fake', n_jobs=2)
            self.assertFalse(output.exists())
            xs.assert_not_called()
            base.write_bytes(b'base')
            serial = self.root / 'serial.zip'
            for jobs, target in ((1, serial), (2, output)):
                export.generate_bundle('graphite', 293.6, 4, target, seed=42,
                                       base_endf=base, njoy_exec='fake', n_jobs=jobs)
            self.assertEqual([call.kwargs['n_jobs'] for call in xs.call_args_list], [1, 2])
            self.assertTrue(compare_endf_bundles.compare(serial, output)['exact_match'])
            output.unlink()
            # Successful early ACE must not allow publication if another tape fails.
            bad_id = export._select_ids(4, 10, 42)[-1]
            with tables.open_file(dataset, 'a') as data:
                case_id = 1 if bad_id <= 5 else 2
                block = data.get_node(f'/samples/case_{case_id:06d}/block_000001')
                block.spatial_multipliers[bad_id - block._v_attrs.first_sample_id] = [99]
            with self.assertRaisesRegex(ValueError, 'failed MF 7'):
                export.generate_bundle('graphite', 293.6, 4, output, seed=42,
                                       base_endf=base, njoy_exec='fake', n_jobs=2)
            self.assertFalse(output.exists())
            self.assertEqual(xs.call_count, 2)

    def test_unified_pool_propagates_failed_validation(self):
        dataset, metadata = self._dataset_fixture()
        import tables
        with tables.open_file(dataset, 'a') as data:
            data.root.samples.case_000001.block_000001.spatial_multipliers[1] = [99]
        work = self.root / 'invalid-unified'
        work.mkdir()
        with tables.open_file(dataset, 'r') as data:
            with self.assertRaisesRegex(ValueError, 'failed MF 7'):
                export._generate_endf(data, metadata, [1, 2, 6], 293.6, 'fake', work, n_jobs=2)

    def test_generation_failure_propagates_from_child(self):
        with self.assertRaisesRegex(RuntimeError, "NJOY failed"):
            self._raw([2, 9], self.root / "failed", 2, bad="fail")

    def test_validation_failure_blocks_ace(self):
        ids = [2, 9]
        work = self.root / "invalid"
        raw = self._raw([0, *ids], work, 2, bad="invalid")
        base = self.root / "base.endf"
        base.touch()
        plan = {"sample_ids": ids, "temperature_k": 293.6, "material": "graphite",
                "dataset_id": "fixture", "dataset_sha256": "digest"}
        record = {"runtime": {}, "metadata": {}}
        with (patch.object(hosted_endf.neutron_input, "metadata_for_plan", return_value=record["metadata"]),
              patch.object(hosted_endf, "_read_generation", return_value=(record, raw)),
              patch.object(export, "_runtime_provenance", return_value={}),
              patch.object(export, "_validate_ace") as ace,
              redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(ValueError, "failed MF 7"):
                hosted_endf.validate(plan, work, base, n_jobs=2)
        ace.assert_not_called()

    def test_parallel_validation_progress_and_ace_use_selected_order(self):
        ids = [2, 9, 17, 100]
        work = self.root / "valid"
        raw = self._raw([*ids, 0], work, 2)
        base = self.root / "base.endf"
        base.write_bytes(b"base")
        plan = {"sample_ids": ids, "temperature_k": 293.6, "material": "graphite",
                "dataset_id": "fixture", "dataset_sha256": "digest", "selection_seed": 42}
        record = {"runtime": {}, "metadata": {"nuclear_data_library": "JEFF-4.0", "state": "solid", "n_samples": 100}}
        (work / "generation.json").write_text("{}", encoding="utf-8")
        updates = []
        with (patch.object(hosted_endf.neutron_input, "metadata_for_plan", return_value=record["metadata"]),
              patch.object(hosted_endf, "_read_generation", return_value=(record, raw)),
              patch.object(export, "_runtime_provenance", return_value={}),
              patch.object(export, "_validate_ace", return_value="ace") as ace,
              patch.object(export.report_xs, "calculate", side_effect=fixture_report_xs) as xs,
              redirect_stdout(io.StringIO())):
            receipt = hosted_endf.validate(plan, work, base, n_jobs=2,
                                           progress=lambda *args: updates.append(args))
        self.assertEqual(updates, [(p, None) for p in (0, 20, 40, 60, 80, 100)] + [(100, "ace")])
        self.assertEqual([x["sample_id"] for x in receipt["manifest"]["samples"]], ids)
        ace.assert_called_once()
        self.assertEqual(ace.call_args.args[0], raw[ids[0]])
        xs.assert_called_once()
        self.assertEqual(xs.call_args.kwargs["n_jobs"], 2)
        self.assertEqual(xs.call_args.args[1], {i: (raw[i], 293.6) for i in [0, *ids]})
        payload = (work / "report-xs.json").read_bytes()
        self.assertEqual(receipt["xs_report_sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(json.loads(payload)["source_sample_ids"], [0, *ids])
