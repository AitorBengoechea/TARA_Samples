"""Resolve selected-reference mass and calculate its physical thermodynamics."""
from __future__ import annotations

import math
from scipy.constants import physical_constants
from dataset_generation.analysis.physical_thermodynamics import characterize_reference


def _ncmat_mass(source_bytes, atom_label):
    # Resolve the selected source's actual AtomData, including @ATOMDB and
    # isotope mixtures. Do not use a periodic-table mass or the auxiliary LEAPR.
    import NCrystal as nc

    material = nc.directLoad(source_bytes.decode("utf-8"), dtype="ncmat",
                             doInfo=True, doScatter=False, doAbsorption=False)
    matches = [di.atomData for di in material.info.dyninfos
               if di.atomData.displayLabel() == atom_label]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one NCMAT mass for {atom_label!r}.")
    return matches[0].averageMassAMU()


def resolve_reference_mass(settings, source_bytes, reconstruction):
    """Return the physical mass in amu and its source-specific provenance."""
    if settings.reference_format == "leapr":
        awr = float(reconstruction["njoy"]["principal_scatterer"]["awr"])
        neutron_mass = physical_constants["neutron mass in u"][0]
        mass = awr * neutron_mass
        source = "leapr_principal_scatterer_awr"
    elif settings.reference_format == "ncmat":
        mass = float(_ncmat_mass(source_bytes, settings.atom_label))
        source = "ncmat_resolved_atomdata"
    else:
        raise ValueError(f"Unsupported reference format: {settings.reference_format!r}.")
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError("Selected reference must provide a finite positive atomic mass.")
    return mass, source


def calculate_reference(settings, reference, source_bytes, reconstruction):
    """Calculate once for fixed-VDOS solids; leave future liquid modelling unchanged."""
    if settings.material_state != "solid":
        return None
    mass, source = resolve_reference_mass(settings, source_bytes, reconstruction)
    result = characterize_reference(reference.energy_grid, reference.density_values,
                                    mass_amu=mass, atom_label=settings.atom_label)
    return dict(result, mass_source=source, reference_format=settings.reference_format)
