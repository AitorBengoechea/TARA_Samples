"""Check VDOS display geometry against real HDF5 writer/reader values."""
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import tables

from dataset_generation.persistence.ensemble_vdos import write_ensemble_vdos
from tara_samples._shared.ensemble_vdos import read_optional_ensemble_vdos
from tools import ensemble_vdos_documentation as doc


class EnsembleVDOSFigureTests(unittest.TestCase):
    def fixture(self):
        # Short reference and three normalized physical spectra; one extends.
        energy = np.array([0., .01, .02, .03, .04])
        reference = np.array([0., 100., 0.])
        values = np.array([[0., 95., 5., 0., 0.], [0., 90., 10., 0., 0.], [0., 0., 0., 100., 0.]])
        arrays = dict(energy_ev=energy, mean_per_ev=values.mean(axis=0),
                      std_per_ev=values.std(axis=0), min_per_ev=values.min(axis=0),
                      max_per_ev=values.max(axis=0))
        return arrays, energy[:3], reference

    def test_real_storage_to_display_coordinates(self):
        arrays, xr, yr = self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'fixture.h5'
            with tables.open_file(path, 'w') as h:
                h.root._v_attrs.dataset_id = 'fixture-id'
                ref = h.create_group('/', 'reference')
                ref._v_attrs.sample_id = 0
                h.create_array(ref, 'energy_ev', xr)
                h.create_array(ref, 'density_per_ev', yr)
                write_ensemble_vdos(h, arrays, accepted_samples=3)
            before = path.read_bytes()
            with tables.open_file(path, 'r') as h:
                summary = read_optional_ensemble_vdos(h, {'state':'solid', 'has_ensemble_vdos':True},
                                                     accepted_samples=3)
                original = {key: value.tobytes() for key,value in summary.items() if isinstance(value, np.ndarray)}
                svg = doc.figure('Test & <material>', xr, yr, summary, '<!-- generated -->')
                self.assertEqual(svg, doc.figure('Test & <material>', xr, yr, summary, '<!-- generated -->'))
                for key, raw in original.items():
                    self.assertEqual(summary[key].tobytes(), raw)
            self.assertEqual(before, path.read_bytes())
        root = ElementTree.fromstring(svg)
        nodes = {node.attrib['id']: node for node in root.iter() if 'id' in node.attrib}
        self.assertIn('Test &amp; &lt;material&gt;', svg)
        self.assertIn('3 accepted stochastic spectra', svg)
        self.assertIn('Energy [meV]', svg)
        self.assertIn('Phonon spectrum [1/meV]', svg)
        x = arrays['energy_ev'] * 1000
        mean = arrays['mean_per_ev'] / 1000
        sd = arrays['std_per_ev'] / 1000
        lower = np.maximum(0., mean-sd)
        upper = mean+sd
        self.assertTrue(np.any(mean-sd < 0))
        self.assertTrue(np.any(upper > arrays['max_per_ev']/1000))
        xmax = x[-1]*1.05
        ymax = max(arrays['max_per_ev'].max()/1000, upper.max(), yr.max()/1000)*1.05
        def expected(xx, yy):
            return np.column_stack((104+646*xx/xmax, 385-280*yy/ymax))
        def coordinates(key):
            return np.array([[float(v) for v in pair.split(',')] for pair in nodes[key].attrib['points'].split()])
        np.testing.assert_allclose(coordinates('vdos-reference'), expected(xr*1000,yr/1000), atol=.00051,rtol=0)
        np.testing.assert_allclose(coordinates('vdos-mean'), expected(x,mean), atol=.00051,rtol=0)
        np.testing.assert_allclose(coordinates('vdos-sd-band'),
                                  np.vstack((expected(x,lower),expected(x[::-1],upper[::-1]))), atol=.00051,rtol=0)
        np.testing.assert_allclose(coordinates('vdos-range-band'),
                                  np.vstack((expected(x,arrays['min_per_ev']/1000),
                                             expected(x[::-1],arrays['max_per_ev'][::-1]/1000))), atol=.00051,rtol=0)
        self.assertNotEqual(len(coordinates('vdos-reference')), len(coordinates('vdos-mean')))
        self.assertIn('not percentile intervals', doc.description(3))
        self.assertIn('clipped at zero', doc.CAPTION)

    def test_constant_population_has_finite_geometry(self):
        arrays, xr, yr = self.fixture()
        arrays = {key: (xr.copy() if key == 'energy_ev' else np.zeros_like(yr) if key == 'std_per_ev' else yr.copy())
                  for key in arrays}
        summary = dict(arrays, accepted_samples=1)
        svg = doc.figure('Singleton', xr, yr, summary, '<!-- generated -->')
        root = ElementTree.fromstring(svg)
        for node in root.iter():
            if 'points' in node.attrib:
                coords = [float(v) for pair in node.attrib['points'].split() for v in pair.split(',')]
                self.assertTrue(np.isfinite(coords).all())


if __name__ == '__main__':
    unittest.main()
