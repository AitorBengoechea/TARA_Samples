"""Render compact, offline SVG diagnostics without scientific dependencies."""

import math
from html import escape

from .._shared.relative_statistics import format_relative_statistics


_NAMES = {"cv": "Heat capacity", "teff": "Effective temperature",
          "entropy": "Entropy", "zero_point_energy": "Zero-point energy"}
_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
           "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")
_POPULATIONS = ("candidates", "inliers", "selected")
_POPULATION_COLORS = ("#7b8490", "#1f77b4", "#d17a20")


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Invalid report number.")
    return value


def _series(values, *, length=None, nonnegative=False, increasing=False):
    if not isinstance(values, list) or len(values) < 2 or (length is not None and len(values) != length):
        raise ValueError("Invalid report series length.")
    for value in values:
        _number(value)
    if nonnegative and min(values) < 0:
        raise ValueError("Negative report density or coordinate.")
    if increasing and any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError("Non-increasing report coordinates.")
    return values


def _ticks(limit):
    target = limit / 7
    scale = 10 ** math.floor(math.log10(target))
    step = next(factor * scale for factor in (1, 2, 2.5, 5, 10) if factor * scale >= target)
    return [i * step for i in range(math.floor(limit / step) + 1)]


def _points(x, y, px, py):
    # Full native point count; rounding affects screen coordinates only.
    return " ".join(f"{px(a):.2f},{py(b):.2f}" for a, b in zip(x, y, strict=True))


def _polyline(points, color, width, extra=""):
    return (f'<polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{extra}/>')


def _spectra_section(manifest, spectra):
    records = manifest["samples"]
    count = len(records)
    if (spectra["selected_count"] != count
            or spectra["source_sample_ids"] != [record["sample_id"] for record in records]):
        raise ValueError("Report spectra population differs from the accepted ensemble.")
    energy = _series(spectra["energy_ev"], increasing=True, nonnegative=True)
    grid = [x * 1000 for x in energy]
    reference = _series(spectra["reference_per_ev"], nonnegative=True)
    mean, std, minimum, maximum = [_series(spectra[name], length=len(grid), nonnegative=True)
                                  for name in ("mean_per_ev", "std_per_ev", "min_per_ev", "max_per_ev")]
    if len(reference) > len(grid):
        raise ValueError("Invalid reference support.")
    for lo, m, sd, hi in zip(minimum, mean, std, maximum, strict=True):
        tolerance = 64 * math.ulp(1.0) * hi
        if (lo > hi or lo - m > tolerance or m - hi > tolerance
                or sd - (hi - lo) / 2 > tolerance
                or (lo == hi and (sd != 0 or m != lo)) or (count == 1 and lo != hi)):
            raise ValueError("Invalid report VDOS population moments.")
    low = [max(0., m - sd) for m, sd in zip(mean, std, strict=True)]
    high = [m + sd for m, sd in zip(mean, std, strict=True)]
    previews = spectra["previews"]
    npreview = min(12, count)
    positions = [0] if npreview == 1 else [i * (count - 1) // (npreview - 1) for i in range(npreview)]
    if len(previews) != npreview:
        raise ValueError("Invalid number of report spectrum previews.")
    for position, preview in zip(positions, previews, strict=True):
        if (preview["sample_id"] != records[position]["sample_id"]
                or preview["export_index"] != records[position]["export_index"]):
            raise ValueError("Report preview does not match the accepted sample mapping.")
        _series(preview["density_per_ev"], nonnegative=True)
        if len(preview["density_per_ev"]) > len(grid):
            raise ValueError("Invalid report preview support.")
    xmax = grid[-1] * 1.05
    ymax = max(max(reference), max(high), max(maximum),
               *(max(p["density_per_ev"]) for p in previews)) / 1000 * 1.05
    if not (math.isfinite(xmax) and math.isfinite(ymax) and xmax > 0 and ymax > 0):
        raise ValueError("Invalid report spectrum axis limits.")
    left, right, top, bottom = 104, 750, 64, 356
    px = lambda x: left + (right-left) * x / xmax
    py = lambda y: bottom - (bottom-top) * y / ymax

    def density_points(values):
        return _points(grid[:len(values)], [value / 1000 for value in values], px, py)

    lines = ['<svg viewBox="0 0 780 430" role="img" aria-label="Reference and selected ensemble phonon spectra" xmlns="http://www.w3.org/2000/svg">',
             '<rect width="780" height="430" fill="white"/>',
             '<g font-family="DejaVu Sans,sans-serif" font-size="13" fill="black">',
             f'<text x="427" y="42" font-size="24" text-anchor="middle">{escape(str(manifest["material"]).capitalize())} — vibrational spectra</text>']
    for tick in _ticks(xmax):
        pos = px(tick)
        lines += [f'<path d="M{pos:.2f} {bottom} v5" stroke="black"/>',
                  f'<text x="{pos:.2f}" y="377" text-anchor="middle">{tick:g}</text>']
    for tick in _ticks(ymax):
        pos = py(tick)
        lines += [f'<path d="M{left} {pos:.2f} h-5" stroke="black"/>',
                  f'<text x="94" y="{pos+4:.2f}" text-anchor="end">{tick:g}</text>']
    lines.append(f'<rect x="{left}" y="{top}" width="{right-left}" height="{bottom-top}" fill="none" stroke="black"/>')
    def band(identifier, lower, upper, color, opacity):
        polygon = density_points(upper) + " " + _points(grid[::-1], [v / 1000 for v in lower[::-1]], px, py)
        return f'<polygon id="{identifier}" points="{polygon}" fill="{color}" fill-opacity="{opacity}"/>'

    lines += ['<g id="band-layer">', band("vdos-range-band", minimum, maximum, "#c3d8e9", ".6"),
              band("vdos-sd-band", low, high, "#7eadd1", ".55"),
              _polyline(density_points(mean), "#216797", 1.8, ' id="vdos-mean"'), '</g>',
              '<g id="curves-layer" style="display:none">']
    for i, preview in enumerate(previews):
        index, sample_id = preview["export_index"], preview["sample_id"]
        lines.append(_polyline(density_points(preview["density_per_ev"]), _COLORS[i % len(_COLORS)],
                               1, f' opacity=".8" aria-label="sample_{index} (dataset ID {sample_id})"'))
    lines += ['</g>', _polyline(density_points(reference), "black", 2, ' stroke-dasharray="5 3"'),
              '<rect x="626" y="72" width="116" height="28" rx="3" fill="white" stroke="#ccc"/>',
              '<path d="M635 86 h26" stroke="black" stroke-width="2" stroke-dasharray="5 3"/><text x="669" y="90">Reference</text>',
              '<text x="427" y="411" font-size="17" text-anchor="middle">Energy [meV]</text>',
              '<text transform="translate(24 210) rotate(-90)" font-size="17" text-anchor="middle">Phonon spectrum [1/meV]</text></g></svg>']
    access_note = (
        'Complete spectrum data are not embedded. Extract the archive and run <code>bash export_ensemble vdos</code> with the compatible TARA environment to export the reference and all selected spectra from <code>ensemble.h5</code> to <code>vdos.csv</code>.'
        if manifest.get("ensemble") else
        'Complete spectrum data are not embedded. Original sample IDs in <code>manifest.json</code> permit exact subsequent reconstruction with the matching dataset and TARA.')
    return ('<section class="section science" aria-labelledby="spectra"><h2 id="spectra">Vibrational spectra</h2>'
            '<p>Compare the unperturbed reference with the variability of the requested ensemble.</p>'
            '<div class="toolbar" role="group" aria-label="Spectrum display">'
            '<button type="button" class="active" data-mode="band" aria-pressed="true">Variability</button>'
            '<button type="button" data-mode="curves" aria-pressed="false">Overlay</button>'
            '<button type="button" data-mode="reference" aria-pressed="false">Reference</button></div>'
            '<div class="figure">' + ''.join(lines) + '</div>'
            f'<p id="spectrum-caption" class="figure-caption" data-count="{count}" data-previews="{npreview}">'
            f'Black dashed: reference. Blue line: mean; dark band: mean ± population SD; light band: min–max of all {count:,} selected spectra.</p>'
            '<p class="checknote">All selected stochastic spectra are equally weighted, excluding the reference. '
            'Density outside each physical support is zero for these statistics only. The lower SD display bound is clipped at zero. '
            'The pointwise bands are descriptive, not percentile intervals or experimentally qualified uncertainty bounds. '
            f'The {npreview} individual previews are evenly spaced in export-index order, not a second statistical selection. '
            + access_note + '</p></section>')


def _histogram(column, counts):
    edges = _series(column["edges"], increasing=True)
    reference = _number(column["reference"])
    if not edges[0] <= reference <= edges[-1]:
        raise ValueError("Reference falls outside common histogram edges.")
    fractions = []
    for name in _POPULATIONS:
        population = column["counts"][name]
        if (len(population) != len(edges) - 1 or any(type(n) is not int or n < 0 for n in population)
                or sum(population) != counts[name] or counts[name] <= 0):
            raise ValueError("Report histogram counts differ from the accepted population.")
        fractions.append([n / counts[name] for n in population])
    label = _NAMES[column["name"]]
    unit = escape(str(column["unit"]))
    lo, hi = edges[0], edges[-1]
    left, right, top, bottom = 57, 327, 15, 154
    ymax = max(max(row) for row in fractions) * 1.13
    px = lambda x: left + (right-left)*(x-lo)/(hi-lo)
    py = lambda y: bottom - (bottom-top)*y/ymax
    x_ticks = [lo+(hi-lo)*i/4 for i in range(5)]
    precision = next((p for p in range(4, 17) if len({f'{v:.{p}g}' for v in x_ticks}) == len(x_ticks)), 16)
    svg = [f'<div class="property-chart"><h3>{label}</h3>',
           f'<svg viewBox="0 0 340 198" role="img" aria-label="{label}: fraction per bin by population" xmlns="http://www.w3.org/2000/svg">',
           '<g font-family="DejaVu Sans,sans-serif" font-size="9.5" fill="black">',
           f'<rect x="{left}" y="{top}" width="{right-left}" height="{bottom-top}" fill="white" stroke="black"/>']
    for i, value in enumerate(x_ticks):
        x = px(value)
        # Avoid label collisions for extremely narrow distributions.
        label_value = f'{value:.{precision}g}'
        if precision > 7 and i not in (0, 4):
            label_value = ""
        svg += [f'<path d="M{x:.2f} {bottom} v4" stroke="black"/>',
                f'<text x="{x:.2f}" y="171" text-anchor="middle">{label_value}</text>']
    for i in range(4):
        value = ymax*i/3
        y = py(value)
        svg += [f'<path d="M{left} {y:.2f} h-4" stroke="black"/>',
                f'<text x="51" y="{y+3:.2f}" text-anchor="end">{value:.3g}</text>']
    for fraction, color in zip(fractions, _POPULATION_COLORS, strict=True):
        coords = [(edges[0], 0)]
        for a, b, value in zip(edges[:-1], edges[1:], fraction, strict=True):
            coords.extend(((a, value), (b, value)))
        coords.append((edges[-1], 0))
        x, y = zip(*coords)
        svg.append(_polyline(_points(x, y, px, py), color, 1.6))
    ref = px(reference)
    svg += [f'<path d="M{ref:.2f} {top} V{bottom}" stroke="black" stroke-width="1.3" stroke-dasharray="4 3"/>',
            f'<text x="192" y="190" text-anchor="middle">{label} [{unit}]</text>',
            '<text transform="translate(13 86) rotate(-90)" text-anchor="middle">Fraction per bin</text></g></svg></div>']
    return ''.join(svg)


def _thermodynamics_section(manifest, thermo):
    title = ('<section class="section science" aria-labelledby="thermo"><h2 id="thermo">Thermodynamic properties at '
             f'{_number(manifest["temperature_k"]):g} K</h2>')
    if thermo is None:
        return title + ('<p>Physical thermodynamic characterization is unavailable for this input or runtime. '
                        'Native selection was performed, but its physical-unit conversion is not qualified for these conditions.</p></section>')
    policy = manifest["selection"]["policy"]
    counts = {"candidates": policy["candidate_count"], "inliers": policy["inlier_count"], "selected": len(manifest["samples"])}
    if any(thermo[key] != value for key, value in (("candidate_count", counts["candidates"]),
            ("inlier_count", counts["inliers"]), ("selected_count", counts["selected"]))):
        raise ValueError("Report thermodynamic population counts differ from the selection policy.")
    if [column["name"] for column in thermo["properties"]] != policy["properties"]:
        raise ValueError("Report thermodynamic property order differs from selection.")
    figures, rows = [], []
    near_zero = False
    for column in thermo["properties"]:
        figures.append(_histogram(column, counts))
        ref, _, std, p5, p95 = [_number(column[key]) for key in ("reference", "mean", "std", "p5", "p95")]
        # Older transient characterization plans lack the median; never substitute the mean.
        median = _number(column["median"]) if "median" in column else None
        if std < 0 or p5 > p95 or (median is not None and not p5 <= median <= p95):
            raise ValueError("Invalid report thermodynamic summary.")
        low, middle, high, sd = format_relative_statistics(ref, p5, median, p95, std)
        interval = 'N/A' if low == high == 'N/A' else f'{low} – {high}'
        caution = ref != 0 and abs(ref) <= std
        near_zero = near_zero or caution
        label = _NAMES[column["name"]] + (' †' if caution else '')
        rows.append(f'<tr><td>{label}<span class="units">{escape(str(column["unit"]))}</span></td>'
                    f'<td>{ref:.8g}</td><td>{middle}</td><td>{sd}</td><td>{interval}</td></tr>')
    caution_note = ('<p class="checknote">† Reference magnitude is no greater than the population SD; percentages require care.</p>'
                    if near_zero else '')
    legend = ''.join(f'<span><i style="background:{color}"></i>{label.capitalize()}</span>'
                     for label, color in zip(_POPULATIONS, _POPULATION_COLORS, strict=True))
    return (title + '<p>Compare the complete candidate population, statistical inliers and the selected ensemble. The reference is evaluated separately.</p>'
            '<div class="legend">' + legend + '<span><i class="ref-line"></i>Reference</span></div>'
            '<div class="property-grid">' + ''.join(figures) + '</div>'
            '<div class="table-scroll"><table class="numerical"><thead><tr><th>Property</th><th>Reference</th><th>Median [%]</th>'
            '<th>Std. dev. [%]</th><th>P5–P95 [%]</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'
            '<p class="checknote">Reference values and histogram axes are absolute, in the indicated units. '
            'Selected-ensemble percentile deviations = 100 × (percentile − reference) / |reference|; '
            'relative standard deviation = 100 × population SD / |reference|. '
            'Positive and negative deviations indicate values above and below the reference. '
            'Zero references yield N/A; a median absent from an older characterization is also N/A. '
            'Near-zero references may produce very large percentages.</p>' + caution_note +
            '<p class="checknote">Harmonic fixed-VDOS model; molar quantities refer to a mole of sampled atoms. '
            'Zero-point energy is temperature independent. Histograms use common bin edges and fractions within each population. '
            'Selected standard deviations use the population convention. The selected representatives do not necessarily preserve the probability weights of candidates or inliers. '
            'These exploratory distributions are not physical uncertainty intervals.</p></section>')


def render_sections(manifest, characterization):
    if (characterization["dataset_id"] != manifest["dataset_id"]
            or characterization["temperature_k"] != manifest["temperature_k"]
            or characterization["tara_version"] != manifest["runtime"].get("tara_version")):
        raise ValueError("Report characterization does not match the accepted evaluation.")
    spectra = _spectra_section(manifest, characterization["spectra"])
    if manifest.get("selection") is None:
        if characterization.get("thermodynamics") is not None:
            raise ValueError("Statistical thermodynamics require a selection policy.")
        return spectra
    return spectra + _thermodynamics_section(manifest, characterization["thermodynamics"])


SCRIPT = '''<script>
(()=>{
const buttons=[...document.querySelectorAll('[data-mode]')];
const band=document.getElementById('band-layer'),curves=document.getElementById('curves-layer');
const caption=document.getElementById('spectrum-caption');
function show(mode){
  for(const button of buttons){const active=button.dataset.mode===mode;button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));}
  band.style.display=mode==='band'?'':'none';
  curves.style.display=mode==='curves'?'':'none';
  caption.textContent={band:'Black dashed: reference. Blue line: mean; dark band: mean ± population SD; light band: min–max of all '+Number(caption.dataset.count).toLocaleString('en-US')+' selected spectra.',
    curves:'Black dashed: reference. Coloured lines: '+caption.dataset.previews+' selected spectrum previews.',
    reference:'Unperturbed reference spectrum.'}[mode];
}
for(const button of buttons)button.addEventListener('click',()=>show(button.dataset.mode));
show('band');
})();
</script>'''
