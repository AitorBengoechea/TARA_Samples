"""Reference-relative statistics: presentation consistency without native engines."""
import unittest

from tara_samples._shared.relative_statistics import format_relative_statistics
from tara_samples.export.report_science import _thermodynamics_section
from tools.fixed_vdos_documentation import relative_statistics


class RelativeReportStatisticsTests(unittest.TestCase):
    def test_shared_format_and_edge_cases(self):
        for ref, p5, med, p95, sd, expected in (
            (10., 8., 11., 13., .5, ('−20.00', '+10.00', '+30.00', '5.00')),
            (-2., -3., -2., -1., .5, ('−50.00', '0.00', '+50.00', '25.00')),
            (1., .99999, 1., 1.00001, .00001, ('0.00', '0.00', '0.00', '0.00')),
            (0., -1., 0., 1., .5, ('N/A',) * 4),
        ):
            with self.subTest(reference=ref):
                self.assertEqual(format_relative_statistics(ref, p5, med, p95, sd), expected)
                physical = dict(percentile_levels=[5., 50., 95.], percentiles=[p5, med, p95],
                                median=med, standard_deviation=sd)
                self.assertEqual(relative_statistics(ref, physical), expected)

    def _render(self, **overrides):
        column = dict(name='cv', unit='J/(mol*K)', reference=10., mean=32./3., median=11.,
                      std=2.0548046676563256, p5=8.3, p95=12.8, edges=[-5., 5., 15.],
                      counts=dict(candidates=[1, 4], inliers=[0, 4], selected=[0, 3]))
        column.update(overrides)
        manifest = dict(temperature_k=293.6, samples=[{}, {}, {}], selection={'policy': {
            'candidate_count': 5, 'inlier_count': 4, 'properties': ['cv']}})
        thermo = dict(candidate_count=5, inlier_count=4, selected_count=3, properties=[column])
        return manifest, thermo

    def test_table_uses_median_not_mean_and_keeps_absolute_histogram(self):
        manifest, thermo = self._render()
        html = _thermodynamics_section(manifest, thermo)
        self.assertIn('<td>10</td><td>+10.00</td><td>20.55</td><td>−17.00 – +28.00</td>', html)
        self.assertIn('Median [%]', html)
        self.assertNotIn('Selected mean', html)
        self.assertIn('Heat capacity [J/(mol*K)]', html)
        self.assertIn('Fraction per bin', html)

    def test_zero_near_zero_and_legacy_median(self):
        manifest, thermo = self._render(reference=0.)
        self.assertIn('<td>0</td><td>N/A</td><td>N/A</td><td>N/A</td>',
                      _thermodynamics_section(manifest, thermo))
        manifest, thermo = self._render(reference=.1)
        self.assertIn('Heat capacity †', _thermodynamics_section(manifest, thermo))
        manifest, thermo = self._render()
        del thermo['properties'][0]['median']
        self.assertIn('<td>10</td><td>N/A</td><td>20.55</td>',
                      _thermodynamics_section(manifest, thermo))

    def test_invalid_median_rejected(self):
        manifest, thermo = self._render(median=14.)
        with self.assertRaisesRegex(ValueError, 'Invalid report thermodynamic summary'):
            _thermodynamics_section(manifest, thermo)


if __name__ == '__main__':
    unittest.main()
