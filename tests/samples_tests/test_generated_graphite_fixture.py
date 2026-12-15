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

    def test_stored_xs_coverage_native(self):
        """Replay reference and one selected ID at each stored characterization temperature."""
        import numpy as np
        import tables
        from tara_samples import dataset
        from tara_samples._shared.ensemble_cross_sections import read_optional_ensemble_xs
        from tara_samples.export import ncrystal_xs

        source = dataset._dataset_path("graphite")
        before = dataset._sha256(source)
        with tables.open_file(source, "r") as data:
            metadata = json.loads(data.root._v_attrs.metadata_json)
            summary = read_optional_ensemble_xs(data, metadata,
                accepted_samples=metadata["n_samples"], required=True)
            self.assertEqual(summary["requested_samples"], 50)
            self.assertEqual(summary["selected_sample_ids"].shape, (4, 50))
            parameters = ncrystal_xs.parameters_for(data, metadata)
            self.assertIsNotNone(parameters)
            for row, temperature in enumerate(summary["temperatures_k"]):
                ids = [0, int(summary["selected_sample_ids"][row, 0])]
                result = ncrystal_xs.calculate(data, metadata, parameters, ids, ids,
                    float(temperature), summary["energy_ev"], n_jobs=1)
                self.assertEqual(result.source_sample_ids, tuple(ids))
                self.assertEqual(summary["provenance"][row]["engine"], "ncrystal")
                self.assertEqual(summary["provenance"][row]["runtime"], result.runtime)
                for channel, matrix in (("total", result.total_barn), ("inelastic", result.inelastic_barn)):
                    np.testing.assert_array_equal(matrix[0], summary[channel]["reference"][row])
                    self.assertTrue(np.all(matrix[1] >= summary[channel]["min"][row]))
                    self.assertTrue(np.all(matrix[1] <= summary[channel]["max"][row]))
        self.assertEqual(dataset._sha256(source), before)

    def test_native_njoy_coverage_fallback(self):
        """Qualify the new MF7-to-XS fallback on a reference and one actual stored ID."""
        import numpy as np
        import tables
        from dataset_generation.analysis.ensemble_cross_sections import _njoy_xs, _native_provenance
        from dataset_generation.persistence.reconstruction import read_parameters
        from tara_samples import dataset
        from tara_samples._shared.ensemble_cross_sections import read_optional_ensemble_xs
        from tara_samples.export import neutron_input

        source = dataset._dataset_path("graphite")
        before = dataset._sha256(source)
        with tempfile.TemporaryDirectory() as directory, tables.open_file(source, "r") as data:
            metadata = json.loads(data.root._v_attrs.metadata_json)
            summary = read_optional_ensemble_xs(data, metadata, accepted_samples=metadata["n_samples"], required=True)
            ids = [0, int(summary["selected_sample_ids"][1, 0])]
            with neutron_input.resolve(metadata, parent=Path(directory)) as base:
                result = _njoy_xs(data, metadata, read_parameters(data)["njoy"],
                    ids, 600.0, summary["energy_ev"], base.path, Path(directory))
                provenance = _native_provenance(result, ids, "njoy", 600.0, summary["energy_ev"], metadata)
            self.assertEqual(provenance["engine"], "njoy")
            self.assertEqual(provenance["processing_emax_ev"], 5.0)
            self.assertEqual(result.total_barn.shape, (2, 1000))
            self.assertTrue(np.all(result.total_barn >= result.inelastic_barn))
        self.assertEqual(dataset._sha256(source), before)
