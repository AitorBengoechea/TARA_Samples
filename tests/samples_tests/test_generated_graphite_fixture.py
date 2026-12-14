"""End-to-end integration on a regenerated graphite dataset, not public data."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile


@unittest.skipUnless(os.environ.get('TARA_SAMPLES_TEST_MATERIALS'), 'Generated native fixture required')
class NativeGeneratedGraphiteTests(unittest.TestCase):
    def test_native_export_both_backends(self):
        from tara_samples import dataset
        from tara_samples.export import pipeline
        from tara_samples.ensemble import Ensemble
        import tables

        source = dataset._dataset_path('graphite')
        self.assertEqual(source, Path(os.environ['TARA_SAMPLES_TEST_MATERIALS']) / 'graphite.h5')
        source_hash = dataset._sha256(source)
        with tables.open_file(source, 'r') as data:
            metadata = json.loads(data.root._v_attrs.metadata_json)
            source_id = str(data.root._v_attrs.dataset_id)
        self.assertEqual(metadata['thermodynamic_validation']['candidate_samples'], 5000)
        njoy = os.environ['TARA_NJOY_EXEC']
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for backend in ('njoy', 'ncrystal'):
                with self.subTest(backend=backend):
                    bundle = root / f'{backend}.zip'
                    pipeline.generate_bundle('graphite', 293.6, 2, bundle, seed=42,
                                             njoy_exec=njoy, backend=backend, n_jobs=1,
                                             statistical=True)
                    with ZipFile(bundle) as archive:
                        self.assertIsNone(archive.testzip())
                        manifest = json.loads(archive.read('manifest.json'))
                        self.assertEqual(manifest['dataset_id'], source_id)
                        self.assertEqual(manifest['dataset_sha256'], source_hash)
                        self.assertEqual(manifest['dataset_sample_count'], metadata['n_samples'])
                        self.assertEqual(manifest['engine'], backend)
                        self.assertEqual(len(manifest['samples']), 2)
                        self.assertEqual(manifest['ace_validation']['base_endf_sha256'],
                                         metadata['external_sources']['sources']['neutron_endf']['sha256'])
                        self.assertIn('base_endf_source', manifest['ace_validation'])
                        self.assertEqual(manifest['ace_validation']['export_index'], 1)
                        self.assertEqual([r['export_index'] for r in [manifest['reference'], *manifest['samples']]], [0, 1, 2])
                        for index in range(3):
                            self.assertTrue(archive.read(f'samples/sample_{index}.endf'))
                        self.assertTrue(archive.read('report.html'))
                        target = root / backend
                        target.mkdir()
                        for name in ('ensemble.h5', 'manifest.json'):
                            (target / name).write_bytes(archive.read(name))
                    ensemble = Ensemble(target / 'ensemble.h5')
                    info = ensemble.info()
                    self.assertTrue(info['manifest_verified'])
                    self.assertEqual(info['runtime'], {key: manifest['runtime'][key]
                        for key in ('tara_version', 'tara_commit') if key in manifest['runtime']})
                    self.assertIsNotNone(ensemble.vdos_statistics())
                    self.assertIsNotNone(ensemble.thermodynamics())
        self.assertEqual(dataset._sha256(source), source_hash)
