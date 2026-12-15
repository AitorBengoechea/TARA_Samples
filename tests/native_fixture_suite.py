"""Mandatory real-graphite integration tests; run via generate_test_fixture."""
import argparse
import os
from pathlib import Path
import unittest

# Set opt-ins before importing any native test modules.
NATIVE_FLAGS = ('THERMO', 'MF7', 'ENSEMBLE', 'EXPORT', 'VDOS')
NATIVE_TESTS = (
    'tests.samples_tests.test_thermodynamic_replay.NativeThermodynamicReplayTests',
    'tests.samples_tests.test_thermodynamic_scan.NativeThermodynamicScanTests',
    'tests.samples_tests.test_statistical_selection.NativeStatisticalSelectionTests',
    'tests.samples_tests.test_ncrystal_mf7.NativeNCrystalWriterTests',
    'tests.samples_tests.test_portable_ensemble.NativePortableEnsembleTests',
    'tests.samples_tests.test_ensemble_export.NativeEnsembleExportTests',
    'tests.samples_tests.test_selected_vdos.NativeSelectedVDOSTests',
    'tests.samples_tests.test_generated_graphite_fixture.NativeGeneratedGraphiteTests',
    'tests.samples_tests.test_cross_sections.NativeCrossSectionTests',
)


SHARD_NAMES = ('core', 'writer', 'xs-njoy', 'xs-ncrystal')
_WRITER = 'tests.samples_tests.test_ncrystal_mf7.NativeNCrystalWriterTests.'
_XS = 'tests.samples_tests.test_cross_sections.NativeCrossSectionTests.'


def _test_cases(suite):
    """Yield each individual test in the suite's existing discovery order."""
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _test_cases(item)
        else:
            yield item


def _shard_name(test_id):
    """Assign an individual native test to exactly one shard."""
    if test_id.startswith(_WRITER):
        return 'writer'
    if test_id == _XS + 'test_native_njoy_and_parallel_parity':
        return 'xs-njoy'
    if test_id == _XS + 'test_native_ncrystal_and_parallel_parity':
        return 'xs-ncrystal'
    return 'core'


def partition(suite):
    """Partition the complete suite, rejecting duplicate IDs or empty shards."""
    shards = {name: unittest.TestSuite() for name in SHARD_NAMES}
    seen = set()
    for test in _test_cases(suite):
        test_id = test.id()
        if test_id in seen:
            raise ValueError(f'Duplicate native test: {test_id}')
        seen.add(test_id)
        shards[_shard_name(test_id)].addTest(test)
    if any(group.countTestCases() == 0 for group in shards.values()):
        raise ValueError('A mandatory native shard is empty.')
    return shards


def main(argv=None):
    """Run the complete native suite (default) or a verified nonempty shard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard', choices=('all', *SHARD_NAMES), default='all')
    args = parser.parse_args(argv)

    fixture = os.environ.get('TARA_SAMPLES_TEST_MATERIALS')
    if not fixture or not (Path(fixture) / 'graphite.h5').is_file():
        raise SystemExit('Run this suite via the verified generated fixture runner.')
    for flag in NATIVE_FLAGS:
        os.environ[f'TARA_SAMPLES_NATIVE_{flag}'] = '1'
    loader = unittest.TestLoader()
    suite = loader.discover('tests/generator_tests/native', top_level_dir='.')
    suite.addTests(loader.loadTestsFromNames(NATIVE_TESTS))
    if loader.errors:
        raise SystemExit('Native test discovery failed:\n' + '\n'.join(loader.errors))
    try:
        shards = partition(suite)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    counts = {name: group.countTestCases() for name, group in shards.items()}
    print('NATIVE_FIXTURE_SHARDS=' + ' '.join(f'{name}:{count}' for name, count in counts.items()), flush=True)
    if args.shard != 'all':
        suite = shards[args.shard]
    expected = suite.countTestCases()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f'NATIVE_FIXTURE_TESTS={result.testsRun} SKIPPED={len(result.skipped)} SHARD={args.shard} EXPECTED={expected}', flush=True)
    if result.testsRun != expected or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
