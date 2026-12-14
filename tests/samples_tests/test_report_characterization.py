"""Scientific report summaries, provenance and archive regression tests."""

import copy
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile
from io import BytesIO

from tara_samples.export import pipeline, report
from tara_samples.selection import selection_plan, statistical_selection, thermodynamic_scan
from tests.samples_tests import compare_endf_bundles


def _spectrum(x, y):
    return SimpleNamespace(energy_grid=x, density_values=y)


def _compressed(html):
    with BytesIO() as stream:
        with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
            archive.writestr("report.html", html)
            return archive.getinfo("report.html").compress_size


def _manifest(plan, files, version):
    return pipeline._bundle_manifest(
        'graphite', plan['dataset_id'], plan['dataset_sha256'],
        {'nuclear_data_library': 'JEFF-4.0', 'state': 'solid',
         'n_samples': plan['selection_policy']['candidate_count']},
        plan['temperature_k'], 'njoy', 'native', {'tara_version': version},
        plan['selection_seed'], plan['sample_ids'], files, 'fixture-ace', 'fixture-base', plan=plan)


@unittest.skipUnless(find_spec('numpy') and find_spec('scipy'), 'Scientific summary tests require NumPy/SciPy')
class CharacterizationTests(unittest.TestCase):
    def test_population_moments_and_variable_support(self):
        import numpy as np
        from tara_samples.selection import characterization as science

        reference = _spectrum([0., .1, .2], [0., 10., 0.])
        ids = [3, 8, 19]
        spectra = [(3, reference), (8, _spectrum([0., .1, .2, .3], [0., 5., 4., 1.])),
                   (19, _spectrum([0., .1], [0., 20.]))]
        matrix = np.array([[0, 10, 0, 0], [0, 5, 4, 1], [0, 20, 0, 0]], dtype=float)
        expected = [matrix.mean(axis=0), matrix.std(axis=0), matrix.min(axis=0), matrix.max(axis=0)]
        normal = science.summarize_spectra(reference, iter(spectra), ids)
        from tara_samples.selection import spectral_summary
        with patch.object(spectral_summary, '_BATCH_SIZE', 1):
            incremental = science.summarize_spectra(reference, iter(spectra), ids)
        keys = ('mean_per_ev', 'std_per_ev', 'min_per_ev', 'max_per_ev')
        np.testing.assert_allclose([normal[k] for k in keys], expected, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose([incremental[k] for k in keys], expected, rtol=1e-14, atol=1e-14)
        self.assertEqual(normal['source_sample_ids'], ids)
        self.assertEqual(normal['previews'][-1]['density_per_ev'], [0., 20.])
        self.assertEqual(normal['reference_per_ev'], [0., 10., 0.])
        with self.assertRaisesRegex(ValueError, 'share the reference energy grid'):
            science.summarize_spectra(reference, iter([(3, _spectrum([0., .12], [0., 1.]))]), [3])
        with self.assertRaisesRegex(ValueError, 'ID differs'):
            science.summarize_spectra(reference, iter([(4, reference)]), [3])
        with self.assertRaises(ValueError):
            science.summarize_spectra(reference, iter(spectra[:1]), ids)

    def test_preview_budget_preserves_all_selected_moments(self):
        import numpy as np
        from tara_samples.selection import characterization as science

        ids = list(range(1, 1001))
        reference = _spectrum([0., .1, .2], [0., 10., 0.])
        summary = science.summarize_spectra(reference, ((i, _spectrum([0., .1, .2], [0., i, 0.])) for i in ids), ids)
        self.assertEqual(len(summary['previews']), 12)
        self.assertEqual(summary['previews'][0]['sample_id'], 1)
        self.assertEqual(summary['previews'][-1]['sample_id'], 1000)
        np.testing.assert_allclose([summary[k][1] for k in ('mean_per_ev', 'std_per_ev', 'min_per_ev', 'max_per_ev')],
                                   [np.mean(ids), np.std(ids), min(ids), max(ids)], rtol=1e-14)

    def test_thermodynamic_population_statistics_and_units(self):
        import numpy as np
        from tara_samples.selection import characterization as science
        from tara_samples._shared.physical_units import R, EV_TO_J_MOL
        from dataset_generation.analysis import thermodynamic_definitions as producer

        properties = thermodynamic_scan.QUALIFICATION_PROPERTIES
        ids = np.arange(10, 15)
        features = np.array([[.2, 500., 2e-5, .04], [.3, 600., 3e-5, .04], [.4, 700., 4e-5, .04],
                             [.5, 800., 5e-5, .04], [.6, 900., 6e-5, .04]])
        original = features.copy()
        selected = SimpleNamespace(selected_ids=(11, 13), inlier_mask=np.array([False, True, True, True, False]))
        summary = science.summarize_features(ids, features, selected, properties, features[0])
        factors = np.array([3*R, 1., 3*EV_TO_J_MOL, 3000.])
        for i, column in enumerate(summary['properties']):
            chosen = features[[1, 3], i] * factors[i]
            self.assertAlmostEqual(column['reference'], features[0, i]*factors[i])
            self.assertAlmostEqual(column['mean'], chosen.mean())
            self.assertAlmostEqual(column['median'], np.median(chosen))
            self.assertAlmostEqual(column['std'], chosen.std())
            np.testing.assert_allclose([column['p5'], column['p95']], np.percentile(chosen, [5, 95]))
            self.assertEqual([sum(column['counts'][key]) for key in ('candidates', 'inliers', 'selected')], [5, 3, 2])
        skew = SimpleNamespace(selected_ids=(10, 11, 13), inlier_mask=np.ones(5, dtype=bool))
        skewed = science.summarize_features(ids, features, skew, properties, features[0])['properties'][0]
        self.assertAlmostEqual(skewed['median'], features[1, 0] * factors[0])
        self.assertNotAlmostEqual(skewed['median'], skewed['mean'])
        np.testing.assert_array_equal(original, features)
        self.assertIs(producer.INDEPENDENT_PROPERTIES, science.INDEPENDENT_PROPERTIES)
        self.assertIs(producer.DEPENDENT_PROPERTIES, science.DEPENDENT_PROPERTIES)
        with self.assertRaisesRegex(ValueError, 'not distinct statistical inliers'):
            science.summarize_features(ids, features, SimpleNamespace(selected_ids=(10,), inlier_mask=selected.inlier_mask), properties, features[0])

    def test_scan_reuses_feature_matrix_without_reselection(self):
        import numpy as np
        from tara_samples.selection import characterization as science

        ids = np.arange(1, 7)
        features = np.arange(24, dtype=float).reshape(6, 4)
        calls = []

        def batches():
            calls.append(1)
            yield ids[:3], features[:3]
            yield ids[3:], features[3:]

        scan = SimpleNamespace(count=6, first_id=1, workers=4, batches=batches,
                               calculation=SimpleNamespace(properties=thermodynamic_scan.QUALIFICATION_PROPERTIES,
                                                           dataset_id='fixture', temperature_k=293.6))
        original = statistical_selection.StatisticalSelection((2, 5), np.ones(6, dtype=bool), {}, {})
        with (patch.object(statistical_selection, '_select_ensemble', return_value=original) as selector,
              patch.object(statistical_selection, 'version', return_value='1.1.10'),
              patch.object(science, 'characterize_selection', return_value={'fixture': True}) as summarize):
            enriched = statistical_selection.select_from_scan(scan, 2, characterize=True)
            self.assertEqual(calls, [1])
            selector.assert_called_once()
            self.assertEqual(selector.call_args.kwargs['scoring_workers'], 4)
            summarize.assert_called_once()
            np.testing.assert_array_equal(summarize.call_args.args[2], features)
            plain = statistical_selection.select_from_scan(scan, 2)
        self.assertEqual(enriched.selected_ids, plain.selected_ids)
        self.assertEqual(enriched.policy, plain.policy)
        self.assertEqual(enriched.characterization, {'fixture': True})
        self.assertIsNone(plain.characterization)

    def test_enriched_archive_keeps_manifest_and_endf_exact(self):
        import numpy as np
        from tara_samples.selection import characterization as science

        ids = [2, 5]
        policy = {'method': 'ensemble_statistical', 'candidate_count': 6, 'inlier_count': 4,
                  'requested_count': 2, 'properties': list(thermodynamic_scan.QUALIFICATION_PROPERTIES)}
        plan = {'dataset_id': 'fixture', 'dataset_sha256': 'digest', 'temperature_k': 293.6,
                'selection_seed': 42, 'sample_ids': ids, 'selection_policy': policy}
        plan['selection_plan_sha256'] = selection_plan._digest(plan)
        reference = _spectrum([0., .1, .2], [0., 10., 0.])
        features = np.arange(24, dtype=float).reshape(6, 4)
        result = SimpleNamespace(selected_ids=tuple(ids), inlier_mask=np.array([False, True, True, True, True, False]))
        summary = {'dataset_id': 'fixture', 'temperature_k': 293.6, 'tara_version': '1.1.10',
                   'spectra': science.summarize_spectra(reference, iter([(2, reference), (5, reference)]), ids),
                   'thermodynamics': science.summarize_features(np.arange(1, 7), features, result, policy['properties'], features[0])}
        old_digest = plan['selection_plan_sha256']
        plan['report_characterization'] = {'data': summary, 'sha256': selection_plan._report_digest(old_digest, summary)}
        self.assertEqual(selection_plan._digest(plan), old_digest)
        self.assertEqual(selection_plan.report_data(json.loads(json.dumps(plan))), summary)
        changed = copy.deepcopy(plan)
        changed['report_characterization']['data']['spectra']['selected_count'] = 3
        with self.assertRaisesRegex(ValueError, 'characterization checksum'):
            selection_plan.report_data(changed)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {i: (root / f'{i}.endf', 293.6) for i in [0, *ids]}
            for i, (path, _) in files.items():
                path.write_bytes(f'tape {i}'.encode())
            manifest = _manifest(plan, files, '1.1.10')
            pipeline._publish_zip(root/'old.zip', root/'old-stage.zip', files, manifest)
            pipeline._publish_zip(root/'new.zip', root/'new-stage.zip', files, manifest, characterization=summary)
            self.assertTrue(compare_endf_bundles.compare(root/'old.zip', root/'new.zip')['exact_match'])
            with ZipFile(root/'new.zip') as archive:
                self.assertEqual(archive.namelist(), ['report.html', 'manifest.json', *[f'samples/sample_{i}.endf' for i in range(3)]])
                html = archive.read('report.html').decode()
                for heading in ('<h2 id="evaluation">Evaluation</h2>',
                                '<h2 id="selection">Ensemble selection</h2>',
                                '<h2 id="spectra">Vibrational spectra</h2>',
                                '<h2 id="thermo">Thermodynamic properties at 293.6 K</h2>',
                                '<h2 id="validation">Verification</h2>',
                                '<h2 id="provenance">Scientific and software provenance</h2>'):
                    self.assertIn(heading, html)
                self.assertIn('sample_2 (dataset ID 5)', html)
                self.assertIn('mean ± population SD', html)
                self.assertIn('min–max of all 2 selected spectra', html)
                self.assertIn('id="vdos-range-band"', html)
                self.assertNotIn('median and pointwise P5–P95', html)
                self.assertIn('id="report-disclosures"', html)
                self.assertNotIn('data-mode="single"', html)
                self.assertNotIn('sample-picker', html)
                self.assertIn('Original sample IDs', html)
                portable = report.render_report({**manifest, 'ensemble': {'file': 'ensemble.h5'}},
                                                characterization=summary)
                self.assertIn('bash export_ensemble vdos', portable)
                self.assertIn('<code>vdos.csv</code>', portable)
                self.assertNotIn('Original sample IDs', portable)
                self.assertIn('Fraction per bin', html)
                self.assertIn('J/(mol*K)', html)
                self.assertIn('Median [%]', html)
                self.assertIn('Std. dev. [%]', html)
                self.assertIn('P5–P95 [%]', html)
                self.assertNotIn('report_characterization', json.loads(archive.read('manifest.json')))
                self.assertEqual(html, report.render_report(manifest, characterization=summary))
            bad = copy.deepcopy(summary)
            bad['spectra']['previews'][0]['sample_id'] = 3
            with self.assertRaisesRegex(ValueError, 'preview does not match'):
                pipeline._publish_zip(root/'bad.zip', root/'bad-stage.zip', files, manifest, characterization=bad)
            self.assertFalse((root/'bad.zip').exists())


@unittest.skipUnless(os.environ.get('TARA_SAMPLES_NATIVE_REPORT') == '1', 'Native million-candidate report benchmark is opt-in')
class NativeReportTests(unittest.TestCase):
    def test_graphite_1000_selected_report_storage_and_overhead(self):
        """Use actual TARA/graphite selection once; no expensive ENDF generation."""
        from tara_samples.execution import performance
        from tara_samples import dataset
        from importlib.metadata import version

        profile = performance.Report(workers=-1, request={'count': 1000, 'seed': 42})
        start = perf_counter()
        with profile.capture():
            plan = selection_plan.build_statistical_plan('graphite', 293.6, 1000, 42, backend='njoy', n_jobs=-1)
            summary = selection_plan.report_data(plan)
            self.assertIsNotNone(summary)
            self.assertEqual(summary['tara_version'], version('tara'))
            self.assertIsNotNone(summary['thermodynamics'])
            self.assertEqual(summary['spectra']['selected_count'], 1000)
            self.assertEqual(len(summary['spectra']['previews']), 12)
            self.assertEqual(summary['thermodynamics']['candidate_count'], plan['selection_policy']['candidate_count'])
            self.assertEqual(plan['dataset_sha256'], dataset._sha256(dataset._dataset_path('graphite')))
            # In-memory serialization fixture only: never publish an unvalidated report.
            files = {i: (None, 293.6) for i in [0, *plan['sample_ids']]}
            manifest = _manifest(plan, files, summary['tara_version'])
            old = report.render_report(manifest)
            new = report.render_report(manifest, characterization=summary)
            old_bytes, new_bytes = _compressed(old), _compressed(new)
        print(json.dumps({'native_characterization_only': True, 'selected_count': 1000,
                          'candidate_count': plan['selection_policy']['candidate_count'],
                          'baseline_html_bytes': len(old.encode()), 'new_html_bytes': len(new.encode()),
                          'baseline_compressed_bytes': old_bytes, 'new_compressed_bytes': new_bytes,
                          'incremental_compressed_bytes': new_bytes-old_bytes,
                          'wall_seconds': perf_counter()-start, 'memory': profile.memory,
                          'report_characterization': profile.stages.get('selection_report_characterization')}, indent=2))
        self.assertGreater(new_bytes, old_bytes)
        self.assertLess(new_bytes-old_bytes, 500_000)
