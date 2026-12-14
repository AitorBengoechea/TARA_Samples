"""Mandatory real-graphite integration tests; run via generate_test_fixture."""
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


def main():
    fixture = os.environ.get('TARA_SAMPLES_TEST_MATERIALS')
    if not fixture or not (Path(fixture) / 'graphite.h5').is_file():
        raise SystemExit('Run this suite via the verified generated fixture runner.')
    for flag in NATIVE_FLAGS:
        os.environ[f'TARA_SAMPLES_NATIVE_{flag}'] = '1'
    loader = unittest.TestLoader()
    suite = loader.discover('tests/generator_tests/native', top_level_dir='.')
    suite.addTests(loader.loadTestsFromNames(NATIVE_TESTS))
    if suite.countTestCases() == 0:
        raise SystemExit('No native tests discovered.')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f'NATIVE_FIXTURE_TESTS={result.testsRun} SKIPPED={len(result.skipped)}', flush=True)
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
