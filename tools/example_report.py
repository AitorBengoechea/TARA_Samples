"""Build a clearly labelled, synthetic example of the existing evaluation report.

No scientific runtime, dataset, ENDF, ACE processing or manifest is involved.
The real report template and presentation-only chart renderer are reused.
"""

from bisect import bisect_right
from math import exp
from pathlib import Path
from statistics import mean, median, pstdev, quantiles
from string import Template

from tara_samples.export import report_science, report_xs


TEMPLATE = Path(__file__).resolve().parents[1] / 'tara_samples/export/report_template.html'


def _replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Example report template changed: {old!r}')
    return text.replace(old, new, 1)


def _synthetic_spectra(records):
    # Purely illustrative, smooth curves; not TARA PDOS calculations or data.
    grid = [i / 1000 for i in range(201)]

    def curve(offset):
        return [float(10 * (x / .2) * (1 - x / .2) *
                      (exp(-((x - .065 - offset) / .025) ** 2) +
                       1.8 * exp(-((x - .155 + offset) / .022) ** 2)))
                for x in grid]

    reference = curve(0.)
    curves = [curve((index - 5.5) * .0015) for index in range(1, 11)]
    columns = list(zip(*curves))
    return {'selected_count': len(records), 'energy_ev': grid,
            'source_sample_ids': [record['sample_id'] for record in records],
            'reference_per_ev': reference, 'mean_per_ev': [mean(column) for column in columns],
            'std_per_ev': [pstdev(column) for column in columns],
            'min_per_ev': [min(column) for column in columns],
            'max_per_ev': [max(column) for column in columns]}


def _synthetic_xs(manifest):
    """Illustrative curves only; no native processing or ENDF provenance."""
    ids = [0, *(r['sample_id'] for r in manifest['samples'])]
    grid = [10.**(-5 + 5*i/999) for i in range(1000)]
    def channel(elastic):
        reference = [(1. + elastic) + 2. * exp(-x / .1) for x in grid]
        curves = [[v * (1. + (i-5.5) * .012 * exp(-x / .3))
                   for x, v in zip(grid, reference, strict=True)] for i in range(1, len(ids))]
        columns = list(zip(*curves))
        return {'reference': reference, 'mean': [mean(c) for c in columns],
                'std': [pstdev(c) for c in columns], 'min': [min(c) for c in columns],
                'max': [max(c) for c in columns]}
    return {'dataset_id': manifest['dataset_id'], 'dataset_sha256': manifest['dataset_sha256'],
            'source_sample_ids': ids, 'endf_sha256': ['0'*64 for _ in ids], 'energy_ev': grid,
            'total': channel(2.), 'inelastic': channel(0.),
            'provenance': {'engine': 'njoy', 'temperature_k': manifest['temperature_k'],
                           'population': 'selected_stochastic_samples', 'selected_count': len(ids)-1,
                           'std_ddof': 0, 'unit': 'barn', 'principal_atom_count': 1,
                           'energy_grid': {'spacing': 'logarithmic', 'min_ev': 1e-5, 'max_ev': 1., 'points': 1000},
                           'processing_emax_ev': 5., 'nbin': 16, 'tolerance': .001,
                           'base_endf_sha256': manifest['ace_validation']['base_endf_sha256'],
                           'runtime': manifest['runtime']}}


def _synthetic_property(name, unit, reference, step):
    edges = [reference + (i - 2.5) * step for i in range(6)]
    values = [reference + v * step for v in (-1.9, -1.2, -.8, -.3, -.1, .2, .4, .8, 1.3, 1.8)]
    counts = [0] * 5
    for value in values:
        counts[bisect_right(edges, value) - 1] += 1
    p = quantiles(values, n=20, method='inclusive')
    return {'name': name, 'unit': unit, 'reference': reference,
            'mean': mean(values), 'median': median(values), 'std': pstdev(values),
            'p5': p[0], 'p95': p[-1],
            'edges': edges, 'counts': {'candidates': [400, 1100, 2000, 1100, 400],
                                      'inliers': [150, 900, 1900, 900, 150],
                                      'selected': counts}}


def render_example():
    """Produce a fixed graphite example, independent of the simulated request."""
    records = [{'export_index': i, 'sample_id': 91 * i} for i in range(1, 11)]
    properties = [_synthetic_property('cv', 'J/(mol*K)', 8.0, .35),
                  _synthetic_property('teff', 'K', 700., 12.),
                  _synthetic_property('entropy', 'J/(mol*K)', 5.0, .30),
                  _synthetic_property('zero_point_energy', 'meV/atom', 170., 2.5)]
    # Identifiers here exist only to satisfy the chart renderer's consistency checks.
    identity = {'dataset_id': 'synthetic-example', 'temperature_k': 293.6}
    version = 'illustrative-only'
    manifest = dict(identity, material='graphite', samples=records,
                    runtime={'tara_version': version}, selection={'policy': {
                        'candidate_count': 5000, 'inlier_count': 4000,
                        'properties': [p['name'] for p in properties]}})
    characterization = dict(identity, tara_version=version, spectra=_synthetic_spectra(records),
                            thermodynamics={'candidate_count': 5000, 'inlier_count': 4000,
                                            'selected_count': 10, 'properties': properties})
    science = report_science.render_sections(manifest, characterization)
    manifest.update(dataset_sha256='illustrative-only', reference={'sample_id': 0},
                    ace_validation={'base_endf_sha256': 'illustrative-only'})
    xs = report_xs.render_section(manifest, _synthetic_xs(manifest))
    science += _replace_once(xs, 'Evaluated from the delivered ENDF files using NJOY THERMR.',
                             'Synthetic example only; no ENDF or NJOY calculation was performed.')
    science = _replace_once(science,
        'Compare the unperturbed reference with the variability of the requested ensemble.',
        'Synthetic example: compare an illustrative reference with invented selected spectra.')
    science = _replace_once(science,
        'Complete spectrum data are not embedded. Original sample IDs in <code>manifest.json</code> permit exact subsequent reconstruction with the matching dataset and TARA.',
        'All plotted curves and sample IDs are synthetic; no dataset or reconstruction manifest exists for this example. In production, the portable ensemble allows all selected spectra to be exported using <code>bash export_ensemble vdos</code>.')
    science = _replace_once(science,
        'Compare the complete candidate population, statistical inliers and the selected ensemble. The reference is evaluated separately.',
        'Synthetic example: invented candidate, inlier and selected distributions. These values are not calculated thermodynamics.')
    selection = ('<p>Production selects representative thermodynamic inliers at the requested temperature '
                 'using native heat capacity, effective temperature, entropy and zero-point energy. '
                 'The populations below are invented; no selection was executed.</p>'
                 '<div class="selection triple">' + ''.join(
                     f'<div><div class="number">{value:,}</div><div class="label">{label}</div></div>'
                     for value, label in ((5000, 'Example candidates'), (4000, 'Example inliers'),
                                          (10, 'Example selected spectra'))) + '</div>')
    template = TEMPLATE.read_text(encoding='utf-8')
    template = _replace_once(template, '<title>Stochastic Thermal Neutron Scattering Law ENDF Evaluation Report</title>',
                            '<title>Illustrative example — TARA Samples evaluation report</title>')
    template = _replace_once(template,
        '<h1>Stochastic Thermal Neutron Scattering Law ENDF Evaluation Report</h1>',
        '<h1>Stochastic Thermal Neutron Scattering Law ENDF Evaluation Report — illustrative example</h1>')
    template = _replace_once(template,
        'Published spectra and ensemble selection.',
        'Example role: published spectra and ensemble selection; no dataset accessed.')
    template = _replace_once(template,
        '<strong>Development dataset.</strong> Not an officially qualified nuclear data evaluation.',
        '<strong>Illustrative report — synthetic data only.</strong> All populations, curves, numerical results and sample identifiers are invented. No dataset was processed; no ENDF or ACE checks were performed. Do not use this example as scientific evidence.')
    if template.count('<td class="passed">Passed</td>') != 3:
        raise ValueError('Example report verification rows changed.')
    template = template.replace('<td class="passed">Passed</td>', '<td>Not performed (example)</td>')
    template = _replace_once(template,
        'For reproducibility, see <a href="manifest.json"><code>manifest.json</code></a> in the archive root for the exact dataset, selection policy and seed, file-to-sample mapping, software versions, revisions and checksums.',
        'A real report identifies its dataset, selection policy, seed, file-to-sample mapping, versions, revisions and checksums in the archive manifest. This example has no archive, runtime provenance or reproducibility manifest.')
    return Template(template).substitute(material='Graphite (example)', state='solid', temperature='293.6',
        encoded='', library='Illustrative source only', deliverable='10 example stochastic evaluations + 1 reference (not generated)',
        selection=selection, science=science,
        writer_check='', ace_file='samples/sample_1.endf (example path)',
        base_evaluation=('<p class="checknote">Base neutron evaluation: illustrative library · '
                         '<code>example-neutron.endf</code> · illustrative acquisition. '
                         'In production, its library, acquisition mode and exact SHA-256 are recorded '
                         'separately from the thermal source. No source was acquired here.</p>'),
        tara_version=' No scientific runtime was executed.',
        njoy_role=('Example role: ENDF generation and ACE processing; not run. '
                   'Production records the verified managed release and revision when available, '
                   'and the executed binary SHA-256. No runtime identity exists for this example.'),
        ncrystal_role='Alternative ENDF backend; not run.', samples_logo='./logo/logo_mod.png',
        tara_logo='./logo/logo_2.jpg', aprende_logo='./logo/aprende_logo.png')
