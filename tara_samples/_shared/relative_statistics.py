"""Reference-relative numerical formatting shared by scientific HTML renderers.

Presentation only: no selection, reconstruction or stored statistics are changed.
"""

import math


def format_relative_statistics(reference, p5, median, p95, std):
    """Return signed P5/median/P95 deviations and unsigned population SD (%).

    Use the magnitude of the reference as the denominator, even for a negative
    reference. A zero reference or unavailable/nonfinite result yields N/A.
    """
    if reference == 0:
        return ('N/A',) * 4
    scale = abs(reference)

    def fmt(value, signed=False):
        if value is None or not math.isfinite(value):
            return 'N/A'
        if abs(value) < .005:
            return '0.00'
        return format(value, '+.2f' if signed else '.2f').replace('-', '−')

    deviations = [None if value is None else 100 * ((value - reference) / scale)
                  for value in (p5, median, p95)]
    return (*[fmt(value, True) for value in deviations], fmt(100 * (std / scale)))
