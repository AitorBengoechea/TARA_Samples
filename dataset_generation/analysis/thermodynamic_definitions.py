"""Audited physical units, temperature grid and stable property-column order."""
from tara_samples._shared.physical_units import (
    SUPPORTED_TARA_VERSIONS, AREA_ATOL, EV_TO_J_MOL, R,
    INDEPENDENT_PROPERTIES, DEPENDENT_PROPERTIES,
)

TEMPERATURES_K = (293.6, 600.0, 900.0, 1200.0)

# Stable matrix column order. All definitions and conversions originate in P16.
# A None temperature identifies an independent property.
PROPERTY_COLUMNS = tuple(
    (name, None, unit) for name, unit, _ in INDEPENDENT_PROPERTIES
) + tuple(
    (name, temperature, unit)
    for temperature in TEMPERATURES_K
    for name, unit, _ in DEPENDENT_PROPERTIES
)
