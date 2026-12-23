"""Selected-only XS statistics, offline SVG and exact input binding."""

import copy
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
import re

from tara_samples.export import report_xs


def fixture_report_xs(manifest, files, base_endf, njoy_exec, work, *, n_jobs, source_dataset=None):
    """Deterministic fake scientific result for stdlib-only orchestration tests."""
    ids = [0, *(r["sample_id"] for r in manifest["samples"])]
    grid = [10.**(-5 + 5*i/999) for i in range(1000)]
    def channel(value):
        return {key: [v]*1000 for key, v in (("reference", value+1), ("mean", value),
                                              ("std", 0.), ("min", value), ("max", value))}
    return {"dataset_id": manifest["dataset_id"], "dataset_sha256": manifest["dataset_sha256"],
            "source_sample_ids": ids, "endf_sha256": [report_xs._digest(files[i][0]) for i in ids],
            "energy_ev": grid, "total": channel(4.), "inelastic": channel(2.),
            "provenance": {"engine": "njoy", "temperature_k": manifest["temperature_k"],
                           "population": "selected_stochastic_samples", "selected_count": len(ids)-1,
                           "std_ddof": 0, "unit": "barn", "principal_atom_count": 1,
                           "energy_grid": {"spacing": "logarithmic", "min_ev": 1e-5, "max_ev": 1., "points": 1000},
                           "processing_emax_ev": 5., "nbin": 16, "tolerance": .001,
                           "base_endf_sha256": report_xs._digest(base_endf),
                           "runtime": {**manifest["runtime"], "engine": "njoy"}}}


class _Fixture:
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "base.endf"
        self.base.write_bytes(b"base")
        self.files = {i: (self.root / f"{i}.endf", 293.6) for i in (0, 7, 42)}
        for i, (path, _) in self.files.items():
            path.write_bytes(f"fixture-{i}".encode())
        self.manifest = {"dataset_id": "fixture", "dataset_sha256": "fixture-hash", "material": "graphite",
                         "temperature_k": 293.6, "reference": {"sample_id": 0},
                         "samples": [{"sample_id": 7}, {"sample_id": 42}],
                         "runtime": {"tara_version": "test", "tara_commit": "test", "njoy_sha256": "test"},
                         "ace_validation": {"base_endf_sha256": report_xs._digest(self.base)}}
        self.summary = fixture_report_xs(self.manifest, self.files, self.base, "fake", self.root, n_jobs=1)


class ReportXSRenderingTests(_Fixture, unittest.TestCase):
    def test_static_variability_only_and_complete_coordinates(self):
        html = report_xs.render_section(self.manifest, self.summary)
        self.assertIn('Thermal neutron scattering cross sections at 293.6 K', html)
        self.assertIn('min–max of all 2 selected evaluations', html)
        self.assertIn('not absorption', html)
        self.assertIn('1,000 logarithmically spaced points', html)
        self.assertNotIn('<button', html)
        self.assertNotIn('<script', html)
        self.assertNotIn('sample_1', html)
        svgs = [ET.fromstring(s) for s in re.findall(r'<svg .*?</svg>', html, re.DOTALL)]
        self.assertEqual(len(svgs), 2)
        for channel, svg in zip(('total', 'inelastic'), svgs, strict=True):
            for field, n in (("reference", 1000), ("mean", 1000), ("range-band", 2000), ("sd-band", 2000)):
                element = svg.find(f'.//*[@id="xs-{channel}-{field}"]')
                coords = element.attrib['points'].split()
                self.assertEqual(len(coords), n)
                self.assertEqual(coords[0].split(',')[0], '104.00')
                self.assertEqual(coords[999].split(',')[0], '750.00')
            self.assertEqual(len(svg.findall('.//{http://www.w3.org/2000/svg}polyline')), 2)
        report_xs.validate(self.manifest, self.summary, self.files)

    def test_selected_principal_atom_label_and_provenance(self):
        self.manifest.update(selected_component="H", xs_basis="selected_principal_atom",
                             ensemble={"reconstruction_records": ["ncmat"]}, xs_endf_set_sha256="fixture")
        for record in [self.manifest["reference"], *self.manifest["samples"]]:
            record["selected_component"] = "H"
        p = self.summary["provenance"]
        p.update(selected_component="H", xs_basis="selected_principal_atom")
        html = report_xs.render_section(self.manifest, self.summary)
        self.assertIn("barns per selected H principal atom, not a compound average", html)
        self.assertNotIn("--backend ncrystal", html)
        for key, value in (("selected_component", "C"), ("principal_atom_count", 2),
                           ("processing_emax_ev", 1.5), ("xs_basis", "compound_average")):
            invalid = copy.deepcopy(self.summary)
            invalid["provenance"][key] = value
            with self.assertRaisesRegex(ValueError, "selected principal-atom"):
                report_xs.validate(self.manifest, invalid, self.files)

    def test_shared_plot_preserves_report_svg_and_standalone_dimensions(self):
        grid, row = self.summary["energy_ev"], self.summary["total"]
        svg = report_xs.figure_svg(grid, row, "total", "Total")
        self.assertEqual(report_xs._chart(grid, row, "total", "Total"),
                         '<div class="figure">' + svg + '</div>')
        standalone = report_xs.figure_svg(grid, row, "total", "Total", standalone=True)
        self.assertEqual(standalone.replace(' width="780" height="356"', '', 1), svg)
        self.assertEqual(ET.fromstring(standalone).attrib['viewBox'], '0 0 780 356')

    def test_rejects_mismatched_inputs_and_provenance(self):
        for edit in (lambda s: s.update(dataset_id="wrong"),
                     lambda s: s.update(source_sample_ids=[0, 42, 7]),
                     lambda s: s["provenance"].update(temperature_k=300.),
                     lambda s: s["provenance"].update(base_endf_sha256="wrong"),
                     lambda s: s["provenance"]["runtime"].update(tara_commit="wrong"),
                     lambda s: s["total"]["std"].__setitem__(10, -1.),
                     lambda s: s["total"]["mean"].__setitem__(10, 5.),
                     lambda s: s["energy_ev"].__setitem__(100, 1.),
                     lambda s: s["inelastic"]["reference"].__setitem__(0, 99.)):
            bad = copy.deepcopy(self.summary)
            edit(bad)
            with self.subTest(bad=edit), self.assertRaises(ValueError):
                report_xs.render_section(self.manifest, bad)
        self.files[42][0].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            report_xs.validate(self.manifest, self.summary, self.files)

    def test_zero_channel_and_single_sample(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["samples"] = manifest["samples"][:1]
        summary = fixture_report_xs(manifest, self.files, self.base, "fake", self.root, n_jobs=1)
        summary["inelastic"] = {key: [0.]*1000 for key in summary["inelastic"]}
        html = report_xs.render_section(manifest, summary)
        self.assertIn('min–max of all 1 selected evaluations', html)
        self.assertNotIn('nan', html.lower())
        self.assertNotIn('inf,', html.lower())


@unittest.skipUnless(find_spec('numpy'), 'Numerical summary tests require NumPy')
class ReportXSStatisticsTests(_Fixture, unittest.TestCase):
    def result(self):
        import numpy as np
        from tara_samples.export.cross_sections import report_energy_grid
        grid = report_energy_grid()
        # Large reference must not affect moments. Distinct perturbations at
        # every point, including a constant nonzero column.
        first = 2. + grid
        second = 4. + 2*grid
        first[0] = second[0] = .1
        inelastic = np.stack((100. + grid, first, second))
        total = inelastic + np.array([4., 1., 3.])[:, None]
        total[1:, 0] = .3
        return SimpleNamespace(source_sample_ids=(0, 7, 42), energy_ev=grid,
                               total_barn=total, inelastic_barn=inelastic,
                               temperature_k=293.6, processing_emax_ev=5., principal_atom_count=1,
                               base_endf_sha256=self.summary['provenance']['base_endf_sha256'],
                               endf_sha256=tuple(self.summary['endf_sha256']), runtime=self.summary['provenance']['runtime'])

    def test_numpy_moments_reference_exclusion_and_no_mutation(self):
        import numpy as np
        result = self.result()
        before = (result.total_barn.tobytes(), result.inelastic_barn.tobytes())
        summary = report_xs.summarize(self.manifest, result)
        for name, matrix in (("total", result.total_barn), ("inelastic", result.inelastic_barn)):
            row = summary[name]
            np.testing.assert_array_equal(row['reference'], matrix[0])
            np.testing.assert_array_equal(row['mean'], matrix[1:].mean(0))
            np.testing.assert_array_equal(row['std'], matrix[1:].std(0, ddof=0))
            np.testing.assert_array_equal(row['min'], matrix[1:].min(0))
            np.testing.assert_array_equal(row['max'], matrix[1:].max(0))
        report_xs.validate(self.manifest, summary, self.files)
        self.assertEqual(before, (result.total_barn.tobytes(), result.inelastic_barn.tobytes()))
        self.assertNotIn('previews', summary)

    def test_call_uses_exact_files_grid_and_existing_parallel_policy(self):
        from tara_samples.export import cross_sections
        result = self.result()
        with patch.object(cross_sections, 'calculate_report_cross_sections', return_value=result) as calculate:
            summary = report_xs.calculate(self.manifest, self.files, self.base, 'native', self.root, n_jobs=2)
        calculate.assert_called_once_with({i: p for i, (p, _) in self.files.items()}, self.base, 293.6,
                                           material='graphite', njoy_exec='native', n_jobs=2, scratch_parent=self.root)
        self.assertEqual(summary, report_xs.summarize(self.manifest, result))
        with patch.object(cross_sections, 'calculate_report_cross_sections') as calculate:
            self.base.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'accepted ENDF/ACE inputs'):
                report_xs.calculate(self.manifest, self.files, self.base, 'native', self.root, n_jobs=1)
            calculate.assert_not_called()

    def test_rejects_changed_native_shape_identity_and_negative_values(self):
        for edit in (lambda r: setattr(r, 'source_sample_ids', (0, 42, 7)),
                     lambda r: setattr(r, 'energy_ev', r.energy_ev[::-1]),
                     lambda r: setattr(r, 'total_barn', r.total_barn[:-1]),
                     lambda r: r.inelastic_barn.__setitem__((0, 0), -1.),
                     lambda r: r.total_barn.__setitem__((1, 0), 0.)):
            result = self.result()
            edit(result)
            with self.assertRaises(ValueError):
                report_xs.summarize(self.manifest, result)


if __name__ == '__main__':
    unittest.main()
