"""Audited TARA physical-unit definitions shared by production and utilization."""
from scipy.constants import Avogadro, Boltzmann, elementary_charge

# Native unit convention maintained by TARA main under the coordinated
# dependency policy. Native physical-identity tests guard these conversions.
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
