import io
import json
import multiprocessing
import os
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

from tests.samples_tests import compare_endf_bundles
from tara_samples.execution import parallel_tasks, performance
from tara_samples.export import generate_sample_endf


def _value(i):
    return i * 2


def _executor(max_workers):
    return ProcessPoolExecutor(max_workers=max_workers, mp_context=multiprocessing.get_context('spawn'))


class PerformanceTests(unittest.TestCase):
    def test_scoped_report_and_spawned_task_counts(self):
        report = performance.Report(workers=2, request={'count': 5})
        with report.capture(), patch.dict('sys.modules', {
                'parallel_execution': SimpleNamespace(create_executor=_executor)}):
            with performance.measure('stage'):
                self.assertEqual(sorted(parallel_tasks.completed_calls(
                    _value, ((i,) for i in range(5)), 2, stage='generation')), [0, 2, 4, 6, 8])
            self.assertEqual(list(performance.timed_iter('producer', iter([1, 2]))), [1, 2])
        self.assertIsNone(performance.current())
        stream = io.StringIO()
        report.write(stream)
        data = json.loads(stream.getvalue())
        self.assertEqual(data['stage_timings']['stage']['calls'], 1)
        tasks = data['worker_tasks_by_pid']['generation']
        self.assertEqual(sum(v['tasks'] for v in tasks.values()), 5)
        self.assertNotIn(str(os.getpid()), tasks)
        self.assertGreater(data['total_wall_seconds'], 0)
        if Path('/proc/self/stat').exists():
            self.assertGreater(data['memory']['peak_rss_bytes'], 0)

    def test_tree_rss_excludes_unrelated_processes(self):
        with tempfile.TemporaryDirectory() as d:
            proc = Path(d)
            for pid, ppid, rss in [(1, 0, 4), (2, 1, 8), (3, 2, 16), (4, 0, 128)]:
                entry = proc / str(pid)
                entry.mkdir()
                fields = ['S', str(ppid)] + ['0'] * 19 + [str(rss)]
                (entry / 'stat').write_text(f'{pid} (name with ) space) ' + ' '.join(fields))
            self.assertEqual(performance._tree_rss(1, proc), (28 * os.sysconf('SC_PAGE_SIZE'), 3))

    def test_cli_profile_is_exclusive_and_removed_on_failed_export(self):
        with tempfile.TemporaryDirectory() as d:
            output, profile = Path(d) / 'out.zip', Path(d) / 'profile.json'
            args = ['generate_sample_endf.py', 'graphite', '293.6', '1', str(output),
                    '--base-endf', 'base.endf', '--seed', '42', '--n-jobs', '1', '--profile', str(profile)]
            with patch.object(sys, 'argv', args), patch.object(generate_sample_endf, 'generate_bundle') as run:
                run.side_effect = ValueError('failed export')
                with self.assertRaises(SystemExit), patch('sys.stderr', new=io.StringIO()):
                    generate_sample_endf.main()
                self.assertFalse(profile.exists())
                run.side_effect = None
                generate_sample_endf.main()
                self.assertEqual(json.loads(profile.read_text())['request']['seed'], 42)
                run.reset_mock()
                with self.assertRaises(SystemExit), patch('sys.stderr', new=io.StringIO()):
                    generate_sample_endf.main()
                run.assert_not_called()
                self.assertTrue(profile.exists())

    def test_ncrystal_cli_profile_captures_existing_report(self):
        """Enable profiling through the normal serial NCrystal CLI."""
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "out.zip"
            profile = Path(folder) / "profile.json"
            args = ["generate_sample_endf.py", "graphite", "293.6", "1", str(output),
                    "--backend", "ncrystal", "--sample-writer", "one_pass",
                    "--seed", "42", "--profile", str(profile)]

            def run(*args, **kwargs):
                # Preserve the omitted request for independent automatic XS allocation.
                self.assertIsNone(kwargs["n_jobs"])
                self.assertIsNotNone(performance.current())
                with performance.measure("ncrystal_stochastic_conversion"):
                    pass

            with patch.object(sys, "argv", args), patch.object(generate_sample_endf, "generate_bundle", side_effect=run):
                generate_sample_endf.main()
            data = json.loads(profile.read_text())
            self.assertEqual(data["allocated_workers"], 1)
            self.assertEqual(data["request"]["n_jobs"], 1)
            self.assertEqual(data["request"]["backend"], "ncrystal")
            self.assertEqual(data["request"]["sample_writer"], "one_pass")
            self.assertEqual(data["stage_timings"]["ncrystal_stochastic_conversion"]["calls"], 1)

    def test_cli_preserves_implicit_and_explicit_worker_requests(self):
        args = ['generate_sample_endf.py', 'graphite', '293.6', '1', 'out.zip', '--base-endf', 'base.endf']
        with patch.object(generate_sample_endf, 'generate_bundle') as run:
            # None lets the pipeline distinguish an omitted worker request from
            # an explicit writer count; the pipeline owns generation defaults.
            cases = (([], None), (['--backend', 'ncrystal'], None),
                     (['--n-jobs', '-1'], -1), (['--n-jobs', '6'], 6),
                     (['--backend', 'ncrystal', '--n-jobs', '1'], 1),
                     (['--backend', 'ncrystal', '--sample-writer', 'one_pass', '--n-jobs', '4'], 4))
            for extra, expected in cases:
                with self.subTest(extra=extra), patch.object(sys, 'argv', args + extra):
                    generate_sample_endf.main()
                    self.assertEqual(run.call_args.kwargs['n_jobs'], expected)

    def test_failed_scope_clears_active_report(self):
        report = performance.Report(workers=1, request={})
        with self.assertRaises(RuntimeError), report.capture():
            raise RuntimeError('failed')
        self.assertIsNone(performance.current())


class BundleComparisonTests(unittest.TestCase):
    def _bundle(self, path, *, contents=b'tape', seed=42, compression=ZIP_STORED, extra=False):
        record = {'sample_id': 2, 'file': 'sample_000002.endf', 'backend': 'njoy',
                  'writer': 'native', 'role': 'stochastic', 'encoded_temperature_k': 293.6}
        manifest = {'engine': 'njoy', 'selection_seed': seed, 'samples': [record],
                    'ace_validation': {'sample_id': 2, 'ace_sha256': 'fixture'}}
        with ZipFile(path, 'w', compression=compression) as z:
            z.writestr(record['file'], contents)
            z.writestr('manifest.json', json.dumps(manifest))
            if extra:
                z.writestr('unexpected.endf', 'extra')

    def test_compression_irrelevant_and_differences_detected(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / 'a.zip', Path(d) / 'b.zip'
            self._bundle(a)
            self._bundle(b, compression=ZIP_DEFLATED)
            self.assertTrue(compare_endf_bundles.compare(a, b)['exact_match'])
            self._bundle(b, contents=b'changed', seed=43)
            report = compare_endf_bundles.compare(a, b)
            self.assertFalse(report['exact_match'])
            self.assertEqual(report['different_endf_ids'], [2])
            self.assertEqual(report['different_provenance_fields'], ['selection_seed'])

    def test_sequential_archives_include_reference_in_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            from tara_samples.export import pipeline

            root = Path(d)
            a, b = root / 'a.zip', root / 'b.zip'
            files = {i: (root / f'internal-{i}.endf', 293.6) for i in (0, 2, 18)}
            for i, (path, _) in files.items():
                path.write_bytes(str(i).encode())
            manifest = pipeline._bundle_manifest('graphite', 'fixture', 'digest',
                {'nuclear_data_library': 'fixture', 'state': 'solid', 'n_samples': 100}, 293.6, 'njoy', 'native', {}, 42,
                [2, 18], files, 'ace', 'base')
            pipeline._publish_zip(a, root / 'stage-a.zip', files, manifest)
            pipeline._publish_zip(b, root / 'stage-b.zip', files, manifest)
            report = compare_endf_bundles.compare(a, b)
            self.assertTrue(report['exact_match'])
            self.assertEqual(report['sample_count_first'], 2)
            self.assertEqual(report['identical_endf_count'], 3)
            b.unlink()
            files[0][0].write_bytes(b'changed reference')
            pipeline._publish_zip(b, root / 'stage-c.zip', files, manifest)
            report = compare_endf_bundles.compare(a, b)
            self.assertFalse(report['exact_match'])
            self.assertEqual(report['different_endf_ids'], [0])

    def test_unexpected_member_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / 'a.zip', Path(d) / 'b.zip'
            self._bundle(a)
            self._bundle(b, extra=True)
            with self.assertRaisesRegex(ValueError, 'Unexpected or missing'):
                compare_endf_bundles.compare(a, b)
