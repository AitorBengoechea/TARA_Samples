"""Fast checks of native test partitioning and fixture CLI routing."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tests import native_fixture_suite as native
from tools import generate_test_fixture as fixture


IDS = (
    'tests.generator_tests.native.example.NativeTests.test_first',
    'tests.samples_tests.test_ncrystal_mf7.NativeNCrystalWriterTests.test_first',
    'tests.samples_tests.test_ncrystal_mf7.NativeNCrystalWriterTests.test_second',
    'tests.samples_tests.test_cross_sections.NativeCrossSectionTests.test_native_njoy_and_parallel_parity',
    'tests.samples_tests.test_cross_sections.NativeCrossSectionTests.test_native_ncrystal_and_parallel_parity',
    'tests.samples_tests.test_cross_sections.NativeCrossSectionTests.test_future',
)


def _case(test_id, executed=None, *, skip=False):
    """Create an independent stand-in for a named real native test."""
    def run():
        if skip:
            raise unittest.SkipTest('injected skip')
        if executed is not None:
            executed.append(test_id)

    case = unittest.FunctionTestCase(run)
    case.id = lambda: test_id
    return case


def _suite(executed=None, *, skip=False):
    """Return a nested suite with the same routing names as production."""
    return unittest.TestSuite([
        unittest.TestSuite([_case(i, executed) for i in IDS[:2]]),
        unittest.TestSuite([_case(i, executed, skip=skip and i == IDS[3]) for i in IDS[2:]]),
    ])


class NativeFixtureSuiteTests(unittest.TestCase):
    def test_partition_is_complete_disjoint_and_ordered(self):
        shards = native.partition(_suite())
        actual = {name: tuple(case.id() for case in group) for name, group in shards.items()}
        self.assertEqual(actual, {
            'core': (IDS[0], IDS[5]), 'writer': IDS[1:3],
            'xs-njoy': (IDS[3],), 'xs-ncrystal': (IDS[4],),
        })
        self.assertEqual(sum(group.countTestCases() for group in shards.values()), len(IDS))

    def test_duplicate_and_empty_shards_are_rejected(self):
        duplicate = _suite()
        duplicate.addTest(_case(IDS[0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate native test'):
            native.partition(duplicate)
        with self.assertRaisesRegex(ValueError, 'shard is empty'):
            native.partition(unittest.TestSuite([_case(i) for i in IDS if i != IDS[4]]))

    def _run(self, args, *, skip=False, discovery_error=False):
        """Exercise the actual native runner without importing native engines."""
        executed = []
        loader = Mock()
        loader.discover.return_value = _suite(executed, skip=skip)
        loader.loadTestsFromNames.return_value = unittest.TestSuite()
        loader.errors = ['injected discovery error'] if discovery_error else []
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'graphite.h5').touch()
            with (patch.dict(os.environ, {'TARA_SAMPLES_TEST_MATERIALS': directory}),
                  patch.object(native.unittest, 'TestLoader', return_value=loader),
                  contextlib.redirect_stdout(io.StringIO()) as output,
                  contextlib.redirect_stderr(io.StringIO())):
                try:
                    native.main(args)
                except SystemExit as error:
                    return executed, output.getvalue(), error.code
        return executed, output.getvalue(), None

    def test_default_runner_executes_all_tests_in_original_order(self):
        executed, output, error = self._run([])
        self.assertEqual(executed, list(IDS))
        self.assertIsNone(error)
        self.assertIn('NATIVE_FIXTURE_TESTS=6 SKIPPED=0 SHARD=all EXPECTED=6', output)

    def test_each_shard_runs_its_tests_only(self):
        selected = []
        for name in native.SHARD_NAMES:
            with self.subTest(shard=name):
                executed, output, error = self._run(['--shard', name])
                self.assertIsNone(error)
                self.assertIn(f'SHARD={name} EXPECTED={len(executed)}', output)
                selected.extend(executed)
        self.assertCountEqual(selected, IDS)

    def test_skips_and_discovery_errors_fail(self):
        _, output, error = self._run(['--shard', 'xs-njoy'], skip=True)
        self.assertEqual(error, 1)
        self.assertIn('SKIPPED=1', output)
        executed, _, error = self._run(['--shard', 'core'], discovery_error=True)
        self.assertFalse(executed)
        self.assertIn('discovery failed', error)

    def test_fixture_cli_passes_shard_and_reverifies_fixture(self):
        for args, expected in ((['--test'], 'all'), (['--test', 'xs-njoy'], 'xs-njoy')):
            with (self.subTest(args=args),
                  patch.object(fixture, '_njoy_path', return_value=Path('/private/njoy')),
                  patch.object(fixture, 'verify', return_value=Path('/private/materials')) as verify,
                  patch.object(fixture.subprocess, 'run') as run):
                fixture.main(args)
                command = run.call_args.args[0]
                self.assertEqual(command[1:], ['-m', 'tests.native_fixture_suite', '--shard', expected])
                self.assertEqual(run.call_args.kwargs['env'][fixture.FIXTURE_ENV], '/private/materials')
                self.assertEqual(run.call_args.kwargs['env']['NUMBA_NUM_THREADS'], '2')
                self.assertTrue(run.call_args.kwargs['check'])
                self.assertEqual(verify.call_count, 2)
