"""Selected VDOS moments, portable round-trip and native replay equivalence."""
import copy
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(find_spec('numpy') and find_spec('tables'), 'NumPy/PyTables required')
class SelectedVDOSTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.grid = np.array([0., .1, .2, .3])
        self.reference = SimpleNamespace(energy_grid=self.grid[:3], density_values=np.array([0., 10., 0.]))
        self.ids = [2, 5, 9]
        self.rows = [(2, SimpleNamespace(energy_grid=self.grid[:2], density_values=np.array([0., 20.]))),
                     (5, SimpleNamespace(energy_grid=self.grid, density_values=np.array([0., 4., 5., 2.]))),
                     (9, SimpleNamespace(energy_grid=self.grid[:3], density_values=np.array([0., 8., 4.])))]
        self.matrix = np.array([[0., 20., 0., 0.], [0., 4., 5., 2.], [0., 8., 4., 0.]])

    def summary(self):
        from tara_samples.selection.spectral_summary import summarize_spectra
        return summarize_spectra(self.reference, iter(self.rows), self.ids)

    def test_population_and_input_bytes(self):
        import numpy as np
        from tara_samples.selection import spectral_summary
        from dataset_generation.analysis.ensemble_vdos import EnsembleVDOSAccumulator as Producer
        from tara_samples._shared.vdos_moments import EnsembleVDOSAccumulator

        self.assertIs(Producer, EnsembleVDOSAccumulator)
        before = [(s.energy_grid.tobytes(), s.density_values.tobytes()) for _, s in self.rows]
        for size in (1, 2, 256):
            with patch.object(spectral_summary, '_BATCH_SIZE', size):
                summary = self.summary()
            self.assertEqual(summary['source_sample_ids'], self.ids)
            self.assertEqual(summary['selected_count'], 3)
            np.testing.assert_array_equal(summary['energy_ev'], self.grid)
            for key, expected in zip(('mean_per_ev', 'std_per_ev', 'min_per_ev', 'max_per_ev'),
                                     (self.matrix.mean(0), self.matrix.std(0), self.matrix.min(0), self.matrix.max(0))):
                np.testing.assert_allclose(summary[key], expected, rtol=1e-14, atol=1e-14)
            self.assertNotIn('previews', summary)
        self.assertEqual(before, [(s.energy_grid.tobytes(), s.density_values.tobytes()) for _, s in self.rows])

    def test_recycled_arrays_are_owned_until_reduction(self):
        import numpy as np
        from tara_samples.selection.spectral_summary import summarize_spectra

        work = np.zeros(4)
        def spectra():
            for sample_id, row in zip(self.ids, self.matrix):
                work[:] = row
                yield sample_id, SimpleNamespace(energy_grid=self.grid, density_values=work)
            work[:] = -1
        summary = summarize_spectra(self.reference, spectra(), self.ids)
        np.testing.assert_allclose(summary['mean_per_ev'], self.matrix.mean(0))
        np.testing.assert_array_equal(summary['max_per_ev'], self.matrix.max(0))

    def test_portable_roundtrip_and_identity(self):
        import numpy as np
        import tables
        from tara_samples._shared.ensemble_vdos import FIELDS
        from tara_samples._shared.selected_vdos import read_selected_vdos, write_selected_vdos

        summary = self.summary()
        with tempfile.TemporaryDirectory() as temp, tables.open_file(Path(temp)/'selected.h5', 'w') as f:
            f.root._v_attrs.dataset_id = 'portable-id'
            reference = f.create_group('/', 'reference')
            reference._v_attrs.sample_id = 0
            f.create_array(reference, 'energy_ev', self.reference.energy_grid)
            f.create_array(reference, 'density_per_ev', self.reference.density_values)
            mapping = f.create_group('/', 'sample_mapping')
            f.create_array(mapping, 'source_sample_id', np.array([0, *self.ids], dtype=np.int64))
            kwargs = dict(count=3, source_id='source-id', tara_version='test')
            self.assertIsNone(read_selected_vdos(f, {}, **kwargs))
            bad = copy.deepcopy(summary)
            bad['source_sample_ids'] = [2, 5, 8]
            with self.assertRaisesRegex(ValueError, 'accepted mapping'):
                write_selected_vdos(f, bad, source_ids=[0, *self.ids], source_id='source-id', tara_version='test')
            self.assertNotIn('/vdos_statistics', f)
            write_selected_vdos(f, summary, source_ids=[0, *self.ids], source_id='source-id', tara_version='test')
            result = read_selected_vdos(f, {'has_selected_vdos': True}, **kwargs)
            self.assertEqual(result['selected_count'], 3)
            for key in FIELDS:
                self.assertEqual(result[key].tobytes(), np.asarray(summary[key], dtype=np.float64).tobytes())
            self.assertEqual(f.root.vdos_statistics._v_attrs.population, 'selected_stochastic_samples')
            self.assertNotIn('/ensemble/vdos', f)
            with self.assertRaisesRegex(ValueError, 'flag or group'):
                read_selected_vdos(f, {}, **kwargs)
            for key, value in (('count', 4), ('source_id', 'wrong'), ('tara_version', 'wrong')):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'identity or population'):
                    read_selected_vdos(f, {'has_selected_vdos': True}, **dict(kwargs, **{key: value}))
            f.root.vdos_statistics.std_per_ev._v_attrs.unit = 'meV^-1'
            with self.assertRaisesRegex(ValueError, 'array'):
                read_selected_vdos(f, {'has_selected_vdos': True}, **kwargs)

    def test_report_svg_uses_stored_moments_and_exact_ids(self):
        import re
        import numpy as np
        from xml.etree import ElementTree as ET
        from tara_samples.export.report_science import render_sections

        summary = self.summary()
        manifest = {'dataset_id': 'source', 'temperature_k': 293.6, 'material': 'fixture',
                    'runtime': {'tara_version': 'test'}, 'samples': [
                    {'sample_id': i, 'export_index': j} for j, i in enumerate(self.ids, 1)]}
        char = {'dataset_id': 'source', 'temperature_k': 293.6, 'tara_version': 'test',
                'spectra': summary, 'thermodynamics': None}
        html = render_sections(manifest, char)
        self.assertIn('min–max of all 3 selected spectra', html)
        self.assertNotIn('id="thermo"', html)
        self.assertNotIn('sample_3 (dataset ID 9)', html)
        self.assertNotIn('data-mode=', html)
        svg = ET.fromstring(re.search(r'<svg .*?</svg>', html, re.DOTALL).group())
        ns = {'s': 'http://www.w3.org/2000/svg'}
        def coords(identifier):
            node = svg.find(f'.//*[@id="{identifier}"]', ns)
            return np.array([[float(v) for v in pair.split(',')] for pair in node.attrib['points'].split()])
        # Invert the production SVG's display transform; compare every native point.
        upper = self.matrix.mean(0) + self.matrix.std(0)
        ymax = max(max(self.reference.density_values), max(upper), self.matrix.max()) / 1000 * 1.05
        to_density = lambda p: (356-p[:, 1])/292*ymax*1000
        np.testing.assert_allclose(to_density(coords('vdos-mean')), self.matrix.mean(0), atol=.001)
        np.testing.assert_allclose(to_density(coords('vdos-range-band')[:4]), self.matrix.max(0), atol=.001)
        np.testing.assert_allclose(to_density(coords('vdos-sd-band')[:4]), upper, atol=.001)
        np.testing.assert_allclose(to_density(coords('vdos-sd-band')[4:][::-1]),
                                   np.maximum(0., self.matrix.mean(0)-self.matrix.std(0)), atol=.001)
        bad = copy.deepcopy(char)
        bad['spectra']['source_sample_ids'][-1] = 8
        with self.assertRaisesRegex(ValueError, 'population'):
            render_sections(manifest, bad)


@unittest.skipUnless(os.environ.get('TARA_SAMPLES_NATIVE_VDOS') == '1', 'Native selected VDOS qualification is opt-in')
class NativeSelectedVDOSTests(unittest.TestCase):
    def test_graphite_selected_replay_and_statistics(self):
        import numpy as np
        import tables
        from tara_samples import dataset
        from tara_samples.ensemble import Ensemble
        from tara_samples.export import pipeline, portable_ensemble as portable
        from .test_portable_ensemble import NativePortableEnsembleTests, _manifest

        runtime = NativePortableEnsembleTests()._runtime()
        source = dataset._dataset_path('graphite')
        with tables.open_file(source, 'r') as data:
            metadata = json.loads(data.root._v_attrs.metadata_json)
            ids = pipeline._select_ids(min(32, metadata['n_samples']), metadata['n_samples'], 42)
        manifest = _manifest(source, ids, runtime['tara_version'])
        manifest['runtime'] = runtime
        digest = dataset._sha256(source)
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)/'ensemble.h5'
            output = {}
            descriptor = portable.write_ensemble(source, target, manifest, report_out=output)
            manifest['ensemble'] = descriptor
            target.with_name('manifest.json').write_text(json.dumps(manifest))
            ensemble = Ensemble(target)
            result = ensemble.vdos_statistics()
            grid = result['energy_ev']
            matrix = np.zeros((len(ids), len(grid)), dtype=np.float64)
            with tables.open_file(source, 'r') as data:
                reference = dataset._read_reference(data, metadata)
                x, y = ensemble.vdos(0)
                self.assertEqual(x.tobytes(), reference.energy_grid.tobytes())
                self.assertEqual(y.tobytes(), reference.density_values.tobytes())
                for index, (expected, (sample_id, spectrum)) in enumerate(zip(ids,
                        dataset._reconstruct(data, metadata, ids, reference=reference), strict=True), 1):
                    self.assertEqual(sample_id, expected)
                    x, y = ensemble.vdos(index)
                    self.assertEqual(x.tobytes(), spectrum.energy_grid.tobytes())
                    self.assertEqual(y.tobytes(), spectrum.density_values.tobytes())
                    np.testing.assert_allclose(grid[:len(x)], x, rtol=1e-10, atol=1e-12)
                    matrix[index-1, :len(y)] = y
                old_values = portable._evaluate_selected(data, metadata, [0, *ids], 293.6)
            np.testing.assert_array_equal(ensemble.thermodynamics()['native_values'], old_values)
            for key, expected in zip(('mean_per_ev', 'std_per_ev', 'min_per_ev', 'max_per_ev'),
                                     (matrix.mean(0), matrix.std(0), matrix.min(0), matrix.max(0))):
                np.testing.assert_allclose(result[key], expected, rtol=1e-12, atol=1e-12)
                self.assertEqual(result[key].tobytes(), np.asarray(output['spectra'][key], dtype=np.float64).tobytes())
        self.assertEqual(dataset._sha256(source), digest)
        print('GEN03_SELECTED_NATIVE_BYTE_PARITY=PASS')
