"""Audited physical units, temperature grid and stable property-column order."""
from scipy.constants import Avogadro, Boltzmann, elementary_charge

# Explicitly reviewed native unit convention. Re-audit before accepting new
# TARA versions: e.g. a change to native Cv units must not be converted twice.
SUPPORTED_TARA_VERSIONS = ("1.1.10",)
TEMPERATURES_K = (293.6, 600.0, 900.0, 1200.0)
AREA_ATOL = 1e-12
EV_TO_J_MOL = elementary_charge * Avogadro
R = Boltzmann * Avogadro

# (native TARA property identifier, publication unit, conversion factor)
INDEPENDENT_PROPERTIES = (
    ("zero_point_energy", "meV/atom", 3000.0),
    ("moment_-2", "meV^-2", 1e-6),
    ("moment_-1", "meV^-1", 1e-3),
    ("moment_1", "meV", 1e3),
    ("moment_2", "meV^2", 1e6),
    ("log_moment", "meV", 1e3),
)
DEPENDENT_PROPERTIES = (
    ("cv", "J/(mol*K)", 3.0 * R),
    ("entropy", "J/(mol*K)", 3.0 * EV_TO_J_MOL),
    ("internal_energy", "kJ/mol", 3.0 * EV_TO_J_MOL / 1000.0),
    ("msd", "angstrom^2", 1.0),
    ("free_energy", "kJ/mol", 3.0 * EV_TO_J_MOL / 1000.0),
    ("teff", "K", 1.0),
)

# Stable matrix column order. All definitions and conversions originate in P16.
# A None temperature identifies an independent property.
PROPERTY_COLUMNS = tuple(
    (name, None, unit) for name, unit, _ in INDEPENDENT_PROPERTIES
) + tuple(
    (name, temperature, unit)
    for temperature in TEMPERATURES_K
    for name, unit, _ in DEPENDENT_PROPERTIES
)
