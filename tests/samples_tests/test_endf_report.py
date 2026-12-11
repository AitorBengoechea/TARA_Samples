"""Check the user report against accepted provenance without a native runtime."""

import base64
import copy
import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tara_samples.export import pipeline, report
from tests.samples_tests import compare_endf_bundles


class _ReportParser(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.tags = []
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def attributes(self, tag):
        return [attrs for name, attrs in self.tags if name == tag]


class EndfReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.files = {i: (self.root / f'original-{i}.endf', 293.6) for i in (0, 5, 23)}
        for i, (path, _) in self.files.items():
            path.write_bytes(f'tape {i}'.encode())
        self.manifest = pipeline._bundle_manifest(
            'graphite', 'fixture-id', 'digest',
            {'nuclear_data_library': 'JEFF-4.0', 'state': 'solid', 'n_samples': 1000000},
            293.6, 'njoy', 'native', {'tara_version': '1.1.10'}, 42, [5, 23],
            self.files, 'ace-digest', 'base-digest')

    def test_seeded_report_is_deterministic_and_self_contained(self):
        html = report.render_report(self.manifest)
        self.assertEqual(html, report.render_report(self.manifest))
        parsed = _ReportParser(html)
        self.assertEqual(len(parsed.attributes('h1')), 1)
        self.assertEqual(len(parsed.attributes('section')), 4)
        for heading in ('<h2 id="evaluation">Evaluation</h2>',
                        '<h2 id="selection">Ensemble selection</h2>',
                        '<h2 id="validation">Verification</h2>',
                        '<h2 id="provenance">Scientific and software provenance</h2>'):
            self.assertIn(heading, html)
        self.assertEqual(len(parsed.attributes('table')), 1)
        self.assertEqual(parsed.attributes('script'), [{'id': 'report-disclosures'}])
        self.assertFalse(parsed.attributes('link'))
        for attrs, filename in zip(parsed.attributes('img'),
                                   ['logo_mod.png', 'logo_2.jpg', 'aprende_logo.png'], strict=True):
            self.assertTrue(attrs['src'].startswith('data:image/'))
            self.assertEqual(base64.b64decode(attrs['src'].split(',', 1)[1]),
                             (report.ROOT / 'logo' / filename).read_bytes())
        links = {attrs['href'] for attrs in parsed.attributes('a')}
        self.assertTrue({'https://github.com/AitorBengoechea/TARA_Samples',
                         'https://github.com/AitorBengoechea/TARA',
                         'https://github.com/njoy/NJOY2016',
                         'https://github.com/mctools/ncrystal', 'manifest.json'} <= links)
        self.assertIn('Stochastic Thermal Neutron Scattering Law ENDF Evaluation Report', html)
        self.assertIn('2 stochastic evaluations + 1 unperturbed reference', html)
        self.assertIn('1,000,000', html)
        self.assertIn('no thermodynamic inlier filtering was performed', html)
        self.assertNotIn('Inliers retained', html)
        self.assertIn('Alternative ENDF backend; not used', html)
        self.assertIn('samples/sample_1.endf', html)
        self.assertIn('Version 1.1.10', html)
        self.assertNotIn('fixture-id', html)
        self.assertNotIn('Design preview', html)
        self.assertNotIn('Encoded: ', html)
        self.assertIn('not an independent physics qualification', html)

    def test_njoy_release_is_displayed_only_when_established(self):
        self.manifest['runtime']['njoy_sha256'] = 'digest'
        self.assertIn('Release unrecorded; executable SHA-256 in manifest.',
                      report.render_report(self.manifest))
        self.manifest['runtime']['njoy_release'] = '2016.78'
        html = report.render_report(self.manifest)
        self.assertIn('ENDF generation and ACE processing. Version 2016.78.', html)
        self.assertNotIn('Release unrecorded', html)

    def test_statistical_report_uses_actual_policy_and_escapes_values(self):
        self.manifest['selection'] = {'policy': {'method': 'ensemble_statistical',
            'candidate_count': 12345, 'inlier_count': 9876,
            'properties': ['cv', 'teff', 'entropy', 'zero_point_energy', '<script>']},
            'plan_sha256': 'fixture'}
        self.manifest['reference_library'] = '<script>alert(1)</script>'
        self.manifest['reference']['encoded_temperature_k'] = 293.599
        html = report.render_report(self.manifest)
        self.assertIn('12,345', html)
        self.assertIn('9,876', html)
        self.assertIn('Native heat capacity, effective temperature, entropy, zero-point energy', html)
        self.assertIn('Representative inliers selected', html)
        self.assertNotIn('seeded random draw', html)
        self.assertIn('Encoded: 293.599, 293.6 K', html)
        self.assertEqual(_ReportParser(html).attributes('script'), [{'id': 'report-disclosures'}])
        self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;', html)

    def test_ncrystal_roles_and_optional_writer_control(self):
        self.manifest['engine'] = 'ncrystal'
        self.manifest['ncrystal'] = {'ncrystal_version': '4.4.6', 'sample_writer': 'native'}
        html = report.render_report(self.manifest)
        self.assertIn('<dd>ACE processing.</dd>', html)
        self.assertIn('ENDF generation (version 4.4.6); native writer', html)
        self.assertNotIn('Native / one-pass byte comparison', html)
        self.manifest['ncrystal'].update(sample_writer='one_pass',
            same_sample_control={'sample_id': 5, 'byte_identical': True})
        html = report.render_report(self.manifest)
        self.assertIn('one_pass writer', html)
        self.assertIn('Native / one-pass byte comparison</td><td><code>samples/sample_1.endf', html)

    def test_complete_archive_preserves_bytes_and_relative_mapping(self):
        output = self.root / 'out.zip'
        pipeline._publish_zip(output, self.root / 'stage.zip', self.files, self.manifest)
        with ZipFile(output) as archive:
            self.assertEqual(archive.namelist(), ['report.html', 'manifest.json',
                'samples/sample_0.endf', 'samples/sample_1.endf', 'samples/sample_2.endf'])
            self.assertEqual(json.loads(archive.read('manifest.json')), self.manifest)
            self.assertEqual(archive.read('report.html').decode(), report.render_report(self.manifest))
            for record in [self.manifest['reference'], *self.manifest['samples']]:
                self.assertEqual(archive.read(record['file']), self.files[record['sample_id']][0].read_bytes())

    def test_report_failure_does_not_publish_an_incomplete_zip(self):
        output, stage = self.root / 'out.zip', self.root / 'stage.zip'
        with patch.object(report, 'render_report', side_effect=OSError('missing logo')):
            with self.assertRaisesRegex(OSError, 'missing logo'):
                pipeline._publish_zip(output, stage, self.files, self.manifest)
        self.assertFalse(output.exists())
        self.assertFalse(stage.exists())
        self.manifest['ace_validation']['sample_id'] = 23
        with self.assertRaisesRegex(ValueError, 'ACE validation does not match'):
            pipeline._publish_zip(output, stage, self.files, self.manifest)
        self.assertFalse(output.exists())

    def test_older_sequential_layout_remains_readable(self):
        current, previous = self.root / 'current.zip', self.root / 'previous.zip'
        pipeline._publish_zip(current, self.root / 'stage.zip', self.files, self.manifest)
        old = copy.deepcopy(self.manifest)
        with ZipFile(previous, 'w') as archive:
            for record in [old['reference'], *old['samples']]:
                record['file'] = Path(record['file']).name
                archive.write(self.files[record['sample_id']][0], record['file'])
            archive.writestr('manifest.json', json.dumps(old))
        # Archive layout/report are presentation only; scientific metadata is still compared.
        self.assertTrue(compare_endf_bundles.compare(current, previous)['exact_match'])
        self.assertTrue(compare_endf_bundles.compare(previous, previous)['exact_match'])
        old.pop('material_state')
        old.pop('dataset_sample_count')
        with ZipFile(previous, 'w') as archive:
            for record in [old['reference'], *old['samples']]:
                archive.write(self.files[record['sample_id']][0], record['file'])
            archive.writestr('manifest.json', json.dumps(old))
        comparison = compare_endf_bundles.compare(current, previous)
        self.assertEqual(comparison['different_provenance_fields'], ['dataset_sample_count', 'material_state'])
        self.assertEqual(comparison['identical_endf_count'], 3)
