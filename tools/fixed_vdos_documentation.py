"""Read-only presentation of stored fixed-VDOS solid characterization.

The standalone HTML page uses static tables/details with progressive
enhancement for temperature selection.
No thermodynamic calculation or backend invocation is performed here.
"""
from base64 import b64encode
from html import escape, unescape
from hashlib import file_digest
import json
import re

from tara_samples._shared.relative_statistics import format_relative_statistics
from tools import ensemble_vdos_documentation as vdos
from tools import ensemble_xs_documentation as xs_doc


def applies(metadata):
    return metadata.get('state') == 'solid' and metadata.get('temperature_model') == 'fixed_vdos'


def literal(value):
    if value is None:
        return 'Unrecorded'
    if isinstance(value, bool):
        return 'Yes' if value else 'No'
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def table(headers, rows, *, caption=None):
    header = ''.join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(literal(v))}</td>' for v in row) + '</tr>' for row in rows)
    cap = f'<caption>{escape(caption)}</caption>' if caption else ''
    return f'<table>{cap}<thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'


def details(title, content, *, opened=False, temperature=False):
    attrs = (' open' if opened else '') + (' class="temperature-panel"' if temperature else '')
    return f'<details{attrs}><summary>{escape(title)}</summary>\n\n{content}\n\n</details>'


def figure(alt, path, caption):
    return f'<figure><img src="{escape(path, quote=True)}" alt="{escape(alt, quote=True)}"><figcaption>{escape(caption)}</figcaption></figure>'


LABELS = {'cv': 'Heat capacity at constant volume', 'entropy': 'Entropy',
          'internal_energy': 'Internal energy', 'zero_point_energy': 'Zero-point energy',
          'msd': 'Mean square displacement', 'free_energy': 'Free energy',
          'teff': 'Effective temperature', 'moment_-2': 'Moment −2',
          'moment_-1': 'Moment −1', 'moment_1': 'Moment 1',
          'moment_2': 'Moment 2', 'log_moment': 'Logarithmic moment'}
UNITS = {'J/(mol*K)': 'J/(mol·K)', 'angstrom^2': 'Å²', 'meV^-2': 'meV⁻²',
         'meV^-1': 'meV⁻¹', 'meV^2': 'meV²'}


def relative_statistics(reference, physical):
    """Adapt stored material statistics to the shared HTML percentage format."""
    if reference == 0:
        return ('N/A',) * 4
    p = dict(zip(physical['percentile_levels'], physical['percentiles']))
    return format_relative_statistics(reference, p[5.], physical['median'], p[95.],
                                      physical['standard_deviation'])


def thermodynamic_content(ref, stats, values, columns, count):
    physical = table(['Parameter', 'Convention'], [
        ('Physical model', 'Harmonic approximation'), ('VDOS model', 'Temperature-independent'),
        ('Atomic mass [amu]', f"{ref['mass_amu']:.8g}"),
        ('Atomic mass source', 'NCrystal — NCMAT atom data' if ref['mass_source'] == 'ncmat_resolved_atomdata' else ref['mass_source']),
        ('Molar quantities', 'Per mole of sampled atoms'), ('Mean square displacement', ref['msd_convention'].replace('_', ' '))])
    statistics = table(['Parameter', 'Convention'], [
        ('Population', f'All {count:,} accepted stochastic spectra' if stats is not None else 'Ensemble characterization pending'),
        ('Sample weighting', 'Uniform'), ('Reference evaluation', 'Excluded from ensemble statistics'), ('Rejected candidates', 'Excluded from ensemble statistics'),
        ('P5', '5th percentile'), ('Median', '50th percentile'), ('P95', '95th percentile'),
        ('Percentile interpolation', 'Linear'), ('SD', 'Population standard deviation')])
    convention = details('Statistical and physical conventions',
        '<h4>Physical conventions</h4>' + physical + '<h4>Statistical conventions</h4>' + statistics +
        '<p>The P5–P95 interval describes the central 90% of the ensemble, not an experimentally validated uncertainty interval.</p>'
        '<h4>Relative representation</h4><p>Reference values use the units in brackets. Percentile deviations = 100 × (percentile − reference) / |reference|. '
        'Relative SD = 100 × population SD / |reference|. Positive and negative deviations indicate values above and below the reference. '
        'Zero references yield N/A; near-zero references can produce very large percentages. Absolute statistics remain in the HDF5.</p>')
    groups = {}
    for i, (prop, temp, unit) in enumerate(columns):
        label = LABELS.get(prop, prop)
        row = [f'{label} [{UNITS.get(unit, unit)}]', f'{values[i]:.8g}']
        if stats is not None:
            s = stats[i]['physical']
            rel = relative_statistics(float(values[i]), s)
            # A reference lying within one population SD of zero warrants a
            # visible caution, without inventing property-specific thresholds.
            if values[i] != 0 and abs(values[i]) <= s['standard_deviation']:
                row[0] += ' †'
            row.extend(rel)
        groups.setdefault(temp, []).append(row)
    headers = ['Property', 'Reference'] + (['P5 [%]', 'Median [%]', 'P95 [%]', 'SD [%]'] if stats is not None else [])
    parts = ['<p>Harmonic characterization. Reference values are absolute; ensemble statistics are relative to the reference.</p>', convention]
    if stats is None:
        parts.append('<p><strong>Ensemble characterization pending.</strong></p>')
    def group_table(rows):
        result = table(headers, rows)
        if any(row[0].endswith(' †') for row in rows):
            result += '<p>† The reference magnitude is no greater than the population SD; percentages require care. Consult absolute statistics in the HDF5.</p>'
        return result
    if None in groups:
        parts.extend(['<h3>Temperature-independent properties</h3>', group_table(groups.pop(None))])
    if groups:
        parts.append('<h3>Temperature-dependent properties</h3>')
        parts.append('<div id="temperature-tables">\n' + '\n'.join(details(f'{temp:g} K', group_table(rows), opened=(i == 0), temperature=True) for i, (temp, rows) in enumerate(groups.items())) + '\n</div>')
    return '\n\n'.join(parts)


def component_sections(component, meta, path, dataset_id):
    """Build compound-only additions to the existing five-section page.

    Parameters
    ----------
    component : dict
        Validated selected and fixed species and stored atomic fractions.
    meta : dict
        Recorded dataset metadata, including historical source identifiers.
    path : pathlib.Path
        Read-only dataset file used for the checksum.
    dataset_id : str
        Stored HDF5 dataset identity.

    Returns
    -------
    dict of str
        HTML fragments keyed by the existing page sections.
    """
    atom = escape(component['atom'])
    fixed_atoms = escape(', '.join(component['fixed']))
    composition = ' · '.join(f'{escape(a)} {f:.6g}' for a, f in sorted(component['fractions'].items()))
    header = ('<p style="text-align:center;background:#f4f7f8;border-left:3px solid #226b68;padding:12px">'
              f'Physical state: <strong>Solid</strong> · Dataset: <strong>{escape(component["display"])}</strong>'
              f' · Composition (atomic fractions): <strong>{composition}</strong></p>')
    reference = (f'<p>The reference VDOS describes {atom} in the intact compound. Only its vibrational '
                 f'spectrum is selected for stochastic perturbation. Fixed companion species: {fixed_atoms}.</p>'
                 + table(['Atomic species', 'Role', 'Atomic fraction'],
                         [(a, 'Selected' if a == component['atom'] else 'Fixed', f'{v:.8g}')
                          for a, v in sorted(component['fractions'].items())]))
    scope = (f'<p>Selected-component evaluation: <strong>{atom}</strong>. The intact compound is retained '
             'in native conversion. A selected-component evaluation alone is not a complete-material transport library.</p>')
    source = meta.get('external_sources', {}).get('sources', {}).get('neutron_endf')
    if source:
        scope += table(['Neutron evaluation characteristic', 'Recorded value'],
                       [('Source library', source.get('nuclear_data_library')),
                        ('Source filename', source.get('filename')), ('SHA-256', source.get('sha256'))])
    with path.open('rb') as stream:
        checksum = file_digest(stream, 'sha256').hexdigest()
    provenance = table(['Dataset characteristic', 'Recorded value'], [
        ('Dataset ID', dataset_id), ('HDF5 schema', '6'), ('Reference sample ID', '0'),
        ('Generator commit', meta.get('generator_commit')), ('TARA generation commit', meta.get('tara_commit')),
        ('File size [bytes]', f'{path.stat().st_size:,}'), ('SHA-256', checksum)])
    return dict(header=header, reference=reference, xs=scope, provenance=provenance,
                thermo=f'<p>Selected {atom} atom basis; these are not bulk compound thermodynamic properties.</p>',
                construction=f'<p>Only {atom} vibrational dynamics are perturbed. Fixed companion species: {fixed_atoms}.</p>')


def render_page(path, identifier, name, meta, count, energy, cases, configs, rows, engines, thermo, figures, marker, basis,
                *, xs_content=None, component=None, dataset_id=None):
    # The existing renderer supplies validated identities, populations and arrays.
    name = unescape(name)
    name = re.sub(r'\\([\\|`*_\[\]~])', r'\1', name)
    source_rows = [(key.lstrip('.').upper(), value['nuclear_data_library'],
                    'Sampled reference evaluation' if key.lstrip('.').lower() == meta['reference_format'].lower()
                    else 'Auxiliary reconstruction source') for key, value in sorted(meta['sources'].items())]
    def common(key):
        return '; '.join(literal(json.loads(v)) for v in sorted({json.dumps(c.get(key), sort_keys=True) for c in configs}))
    def bound(key):
        return '; '.join(f'±{v:.8g}' for v in sorted({c[key] for c in configs}))
    def section(title, rows):
        return details(title, table(['Parameter', 'Recorded value'], rows))
    ref = table(['Reference library / format', 'Energy range [meV]', 'Grid points', 'Model'], [[
        f"{meta['nuclear_data_library']} / {meta['reference_format'].upper()}",
        f'{energy[0]*1000:.8g}–{energy[-1]*1000:.8g}', f'{len(energy):,}', 'Fixed VDOS solid']])
    ref_detail = details('Full reference characteristics and auxiliary source',
        table(['Reference characteristic', 'Value'], [('Atomic species', meta['atom_label']), ('Material state', meta['state']),
              ('Reference library', meta['nuclear_data_library']), ('Reference format', meta['reference_format'].upper()),
              ('Temperature model', meta['temperature_model']), ('Sampling temperature', 'Not applicable (fixed VDOS)'),
              ('Energy range [meV]', f'{energy[0]*1000:.8g}–{energy[-1]*1000:.8g}'), ('Grid points', f'{len(energy):,}'),
              ('Density convention', 'Stored per eV; reference normalization requested' if meta.get('auto_normalize_reference') is True else 'Stored per eV')]) +
        table(['Input format', 'Source library', 'Role'], source_rows))
    domains = f'{min(cases["n_domains"])}–{max(cases["n_domains"])}'
    construction = [section('Scientific basis and perturbation assumptions', [('Sampling basis', unescape(basis)),
        ('Scientific justification', meta.get('sampling_configuration', {}).get('scientific_justification')),
        ('Assigned energy displacement [meV]', bound('max_energy_shift_mev')), ('Assigned amplitude variation [%]', bound('max_amplitude_shift_pct')), ('Acoustic origin fixed', common('freeze_origin'))]),
        details('Energy-domain partitioning', table(['Parameter', 'Recorded value'], [('Domain resolutions', domains), ('Grid partition method', common('grid_partition_method')),
        ('Automatic partition prominence [%]', common('automatic_partition_prominence_pct')), ('Ensemble partition strategy', meta.get('domain_splitting_strategy')), ('Manual energy ranges [eV]', 'See exact case intervals below')]) +
        table(['Case', 'Domains', 'Manual energy ranges [eV]'], [[r[0], r[1], c.get('manual_energy_ranges')] for r,c in zip(rows, configs)])),
        details('Sampling and spectrum reconstruction methods', table(['Method', 'Recorded value'], [(key.replace('_', ' ').capitalize(), common(key)) for key in ('sampling_method','correlation_strategy','variable_coupling','amplitude_method','spatial_method')] + [('Ensemble random seed', meta.get('random_seed'))]) + '<p>See the <a href="../generator.md">expert generation guide</a>.</p>'),
        details('Case populations and ensemble composition', table(['Case','Domains','Origin fixed','Accepted spectra','Fraction [%]'],
        [[*r, f'{int(c["n_samples"])/count*100:.2f}'] for r,c in zip(rows,cases)]) + '<p>Case fractions are ensemble design choices, not physical probabilities.</p>')]
    validation = meta.get('thermodynamic_validation')
    verification = table(['Recorded acceptance information','Value'], [(label,validation.get(key)) for label,key in [
        ('Verification temperature [K]','temperature_k'),('Relative tolerance','relative_tolerance'),('Equality convention','equality'),
        ('Stochastic candidates','candidate_samples'),('Accepted stochastic spectra','accepted_samples'),('Rejected duplicates','rejected_duplicates'),
        ('Reference included','includes_reference'),('MSD descriptor mass [amu]','msd_mass_amu'),('Policy','policy'),('Descriptors','properties')]]) if validation else '<p>No stored thermodynamic duplicate-verification record is available.</p>'
    construction.append(details('Numerical uniqueness and stored verification', verification + '<p>Descriptor mass and tolerance are numerical conventions, not physical uncertainty bounds. Numerical uniqueness does not establish experimental agreement or validate all possible ENDF exports.</p>'))
    if vdos.FILENAME in figures:
        content = (f'<p>{escape(vdos.description(count))}</p>' +
                   figure(f'{name} ensemble VDOS variability',
                          f'figures/{identifier}/{vdos.FILENAME}', vdos.CAPTION))
        construction.append(details('Energy-resolved VDOS characterization', content))
    else:
        construction.append(details('Energy-resolved VDOS characterization — pending',
                                    f'<p>{escape(vdos.PENDING)}</p>'))
    download = f'<a href="../../materials/{identifier}.h5">Download {identifier}.h5</a>'
    versions = table(['Software','Recorded version at generation'], [(label, meta.get(key) or 'Not reported') for label,key in [('Dataset generator','generator_version'),('TARA','tara_version')]])
    extra = component_sections(component, meta, path, dataset_id) if component else {}
    fragment = '\n\n'.join(part for part in [
        f'<h1>{escape(name)}</h1>', f'<p>{escape(meta["nuclear_data_library"])} reference · {count:,} stochastic spectra</p>',
        extra.get('header'),
        '<p><strong>Exploratory dataset — not an experimentally qualified uncertainty distribution.</strong></p>',
        '<h2>1. Reference evaluation</h2>', extra.get('reference'), ref, ref_detail,
        figure(f'{name} reference VDOS', f'figures/{identifier}/reference_vdos.svg', 'Unperturbed reference (sample ID 0). Energy in meV, density in inverse meV.'),
        '<h2>2. Thermodynamic properties</h2>', extra.get('thermo'), thermo,
        '<h2>3. Thermal neutron scattering</h2>', extra.get('xs'), f'<p>Stored reconstruction metadata: {escape(", ".join({"ncrystal":"NCrystal", "njoy":"NJOY"}.get(e,e) for e in engines))}. <a href="../../README.md#quick-start--local-graphical-application">Generate ENDF evaluations</a>.</p>',
        (xs_content if xs_content is not None else
         '<p><strong>Characterization pending.</strong> No verified processed scattering-law ensemble or cross-section statistics are supplied. Thermodynamic or VDOS spread cannot be interpreted directly as neutron cross-section spread.</p>'),
        '<h2>4. Construction of the stochastic ensemble</h2>', extra.get('construction'), f'<p>{count:,} accepted stochastic spectra. Assigned perturbation bounds are not pointwise bounds on final spectral densities; deformation, amplitude transitions and normalization can redistribute density.</p>', *construction,
        '<h2>5. Access and provenance</h2>', f'<p><strong>{download}</strong> — {path.stat().st_size/1_000_000:.2f} MB</p>', versions, extra.get('provenance')] if part is not None)
    return standalone_html(marker, name, fragment, identifier, figures, xs_present=xs_content is not None)


def standalone_html(marker, name, fragment, identifier, figures, *, xs_present=False):
    # Inline only SVGs produced by the validated renderer, encoded as image data.
    for filename, svg in figures.items():
        fragment = fragment.replace(f'src="figures/{identifier}/{filename}"',
            'src="data:image/svg+xml;base64,' + b64encode(svg.encode()).decode('ascii') + '"')
    page = marker + '\n<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>' + escape(name) + '''</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;color:#202b36;background:#fff;margin:0 auto;padding:24px;max-width:980px}h1,h2,h3{line-height:1.25}h2{border-bottom:1px solid #d5dbe0;padding-bottom:8px;margin-top:32px}h3{margin-top:24px}table{width:100%;border-collapse:collapse;font-size:.88rem;margin:14px 0;table-layout:auto}th,td{text-align:left;padding:8px;border:1px solid #d5dbe0;overflow-wrap:anywhere}th{background:#edf1f4}td:not(:first-child){font-variant-numeric:tabular-nums}details{border:1px solid #d5dbe0;border-radius:6px;padding:10px 12px;margin:10px 0}summary{cursor:pointer;font-weight:600}figure{margin:16px 0}img{max-width:100%;height:auto}figcaption{font-size:.85rem;color:#526171}button{font:inherit;padding:8px 14px;background:white;border:1px solid #718192;border-radius:5px;cursor:pointer;margin:4px}button[aria-pressed=true]{background:#263e55;color:white}button:focus-visible{outline:2px solid #3979a9;outline-offset:2px}[hidden]{display:none!important}.enhanced .temperature-panel{padding:0;border:0}.enhanced .temperature-panel>summary{display:none}a{color:#174f83}@media(max-width:600px){body{padding:12px}th,td{padding:4px;font-size:.7rem}button{padding:6px 9px}}
.temperature-controls{display:flex;flex-flow:row nowrap;gap:8px;overflow-x:auto;padding:4px 2px 6px;margin:8px 0}.temperature-controls button{flex:0 0 auto;white-space:nowrap;margin:0}
</style></head><body>''' + fragment + '''
<script>
'use strict';
const container = document.getElementById('temperature-tables');
if (container) {
  const panels = Array.from(container.querySelectorAll('details.temperature-panel'));
  if (panels.length) {
    const controls = document.createElement('div'); controls.className = 'temperature-controls';
    controls.setAttribute('role','group'); controls.setAttribute('aria-label','Calculation temperature');
    const active = document.createElement('div'); active.id = 'active-temperature-table';
    active.setAttribute('aria-live', 'polite');
    const table = panels[0].querySelector('table').cloneNode(true);
    const note = document.createElement('p'); note.hidden = true;
    active.append(table, note);
    const buttons = panels.map((panel, i) => {
      const button = document.createElement('button'); button.type = 'button';
      button.textContent = panel.querySelector('summary').textContent;
      button.setAttribute('aria-controls', active.id);
      button.addEventListener('click', () => select(i)); controls.append(button); return button;
    });
    function select(index) {
      // Preserve the table and column headers; change only its data and caution.
      const panel = panels[index];
      table.tBodies[0].replaceWith(panel.querySelector('tbody').cloneNode(true));
      note.textContent = panel.querySelector('p')?.textContent || '';
      note.hidden = !note.textContent;
      buttons.forEach((button,i) => button.setAttribute('aria-pressed', String(i === index)));
    }
    container.replaceChildren(controls, active); select(0);
  }
}
</script></body></html>\n'''
    if xs_present:
        page = page.removesuffix("</body></html>\n") + "\n" + xs_doc.TEMPERATURE_SCRIPT + "\n</body></html>\n"
    return page
