"""Present validated population VDOS summaries; no replay or scientific calculation."""
import math
from xml.sax.saxutils import escape

import numpy as np


PENDING = ('No stored energy-resolved ensemble VDOS statistics are available for this dataset. '
           'The reference remains available; no ensemble variability is inferred.')
CAPTION = ('Unperturbed reference (sample ID 0), pointwise mean, mean ± population SD, and '
           'observed minimum–maximum. Energy in meV; density in inverse meV. The lower SD '
           'display bound is clipped at zero; stored statistics are unchanged.')
FILENAME = 'ensemble_vdos.svg'


def description(count):
    return (f'All {count:,} accepted stochastic spectra, equally weighted, excluding the reference '
            'and rejected duplicates. Population SD uses ddof=0. Density outside individual '
            'physical support is zero for these statistics only. The mean ± SD and min–max '
            'bands are pointwise descriptive summaries, not percentile intervals, simultaneous '
            'confidence bands or experimentally qualified uncertainty bounds.')


def pdos_ticks(limit):
    """Return readable, round ticks for a nonnegative display axis."""
    target = limit / 7
    scale = 10 ** math.floor(math.log10(target))
    step = next(factor * scale for factor in (1, 2, 2.5, 5, 10)
                if factor * scale >= target)
    return [i * step for i in range(math.floor(limit / step) + 1)]


def figure(name, reference_energy, reference_density, summary, marker):
    """Draw the stored arrays on their full grid, and the reference on its own support.

    ``summary`` comes from the shared validated HDF5 reader. The only numerical
    operations here are display-unit conversion, SD display bounds and SVG scaling.
    No resampling, renormalization or modification of any stored array occurs.
    """
    x = summary['energy_ev'] * 1000
    mean = summary['mean_per_ev'] / 1000
    sd = summary['std_per_ev'] / 1000
    minimum = summary['min_per_ev'] / 1000
    maximum = summary['max_per_ev'] / 1000
    xr = np.asarray(reference_energy) * 1000
    yr = np.asarray(reference_density) / 1000
    low, high = np.maximum(0., mean - sd), mean + sd
    xmax = float(x[-1]) * 1.05
    ymax = float(max(maximum.max(), high.max(), yr.max())) * 1.05
    if not np.isfinite([xmax, ymax]).all() or xmax <= 0 or ymax <= 0:
        raise ValueError('Invalid ensemble VDOS display range.')
    left, right, top, bottom = 104, 750, 105, 385

    def px(value):
        return left + (right-left) * (value/xmax)

    def py(value):
        return bottom - (bottom-top) * (value/ymax)

    def points(energy, density):
        return ' '.join(f'{px(a):.3f},{py(b):.3f}' for a, b in zip(energy, density))

    def band(identifier, lower, upper, color, opacity):
        coords = points(x, lower) + ' ' + points(x[::-1], upper[::-1])
        return f'<polygon id="{identifier}" points="{coords}" fill="{color}" opacity="{opacity}"/>'

    lines = [marker,
             '<svg xmlns="http://www.w3.org/2000/svg" width="780" height="450" viewBox="0 0 780 450" role="img" aria-labelledby="vdos-title">',
             f'<title id="vdos-title">{escape(name)} — ensemble VDOS variability</title>',
             '<rect width="780" height="450" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif" font-size="13" fill="#263746">',
             f'<text x="427" y="31" font-size="21" text-anchor="middle">{escape(name)} — ensemble VDOS variability</text>',
             f'<text x="427" y="50" font-size="12" text-anchor="middle">{summary["accepted_samples"]:,} accepted stochastic spectra</text>',
             '<path d="M104 69 h30" stroke="black" stroke-width="2" stroke-dasharray="5 3"/>',
             '<text x="143" y="73">Reference</text>',
             '<path d="M395 69 h30" stroke="#216797" stroke-width="2"/>',
             '<text x="434" y="73">Mean</text>',
             '<rect x="104" y="82" width="30" height="12" fill="#7eadd1" opacity=".55"/>',
             '<text x="143" y="93">Mean ± population SD</text>',
             '<rect x="395" y="82" width="30" height="12" fill="#c3d8e9" opacity=".6"/>',
             '<text x="434" y="93">Minimum–maximum</text>']
    for value in pdos_ticks(xmax):
        a = px(value)
        lines += [f'<path d="M{a:.3f} {top} V{bottom}" stroke="#dce4e9"/>',
                  f'<text x="{a:.3f}" y="406" text-anchor="middle">{value:g}</text>']
    for value in pdos_ticks(ymax):
        b = py(value)
        lines += [f'<path d="M{left} {b:.3f} H{right}" stroke="#dce4e9"/>',
                  f'<text x="94" y="{b+4:.3f}" text-anchor="end">{value:g}</text>']
    lines += [band('vdos-range-band', minimum, maximum, '#c3d8e9', '.6'),
              band('vdos-sd-band', low, high, '#7eadd1', '.55'),
              f'<polyline id="vdos-mean" points="{points(x, mean)}" fill="none" stroke="#216797" stroke-width="2" stroke-linejoin="round"/>',
              f'<polyline id="vdos-reference" points="{points(xr, yr)}" fill="none" stroke="black" stroke-width="1.7" stroke-dasharray="5 3" stroke-linejoin="round"/>',
              f'<rect x="{left}" y="{top}" width="{right-left}" height="{bottom-top}" fill="none" stroke="#263746"/>',
              '<text x="427" y="434" font-size="17" text-anchor="middle">Energy [meV]</text>',
              '<text transform="translate(24 245) rotate(-90)" font-size="17" text-anchor="middle">Phonon spectrum [1/meV]</text>',
              '</g></svg>']
    return '\n'.join(lines) + '\n'
