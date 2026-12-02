"""Load a material's reference spectrum through the installed TARA readers."""

from __future__ import annotations

from pathlib import Path

from core.data.input_pdos import PhononSpectra
from input_output.leapr.core import LeaprFile
from input_output.leapr.material_adapter import material_model_from_leapr
from input_output.leapr.temperature import resolve_leapr_temperature, select_leapr_temperature_block
from input_output.ncrystal.core import NCrystalFile
from input_output.ncrystal.liquids import load_liquid_ncmat, parse_custom_liquids

from . import RunSettings


def load_reference(settings: RunSettings, source_path: Path) -> tuple[PhononSpectra, float | None, float | None]:
    """Load the selected reference through the ACE notebook's TARA readers.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.
    source_path : pathlib.Path
        Original LEAPR or NCMAT template.

    Returns
    -------
    spectrum : PhononSpectra
        Physical vibrational spectrum for sampling.
    reference_temperature_k : float or None
        Temperature of the source LEAPR block. NCMAT provides a material
        VDOS without a separate tabulated VDOS block selected by this script.
    selected_temperature_k : float or None
        Physical temperature selected for the LEAPR calculation, distinct
        from the source block temperature when a negative card reuses it.
    """
    if settings.engine == "ncrystal":
        if settings.material_state == "liquid":
            liquid = load_liquid_ncmat(source_path)
            entries = parse_custom_liquids(liquid)
            if not any(item.atom == settings.atom_label for item in entries):
                raise ValueError(f"No custom liquid settings for {settings.atom_label!r}.")
        template = NCrystalFile.from_file(str(source_path))
        spectrum = PhononSpectra(
            pdos=template.pdos_for_atom(settings.atom_label), auto_normalize=settings.auto_normalize,
        )
        return spectrum, None, None

    template = LeaprFile.from_file(str(source_path))
    if settings.material_state == "liquid":
        material = material_model_from_leapr(
            template, state="liquid", temperature=settings.temperature_k,
            principal_label=settings.atom_label, secondary_label=settings.secondary_label,
        )
        block, selected_temperature = select_leapr_temperature_block(template, settings.temperature_k)
        return material.dynamics.continuous, float(block["temp"]), selected_temperature

    # As in the solid notebook, validate the requested temperature and retain the first VDOS.
    selected_temperature = resolve_leapr_temperature(template, settings.temperature_k)
    reference_temperature = resolve_leapr_temperature(template, warn_on_reuse=False)
    spectrum = PhononSpectra(pdos=template.pdos, auto_normalize=settings.auto_normalize)
    return spectrum, reference_temperature, selected_temperature
