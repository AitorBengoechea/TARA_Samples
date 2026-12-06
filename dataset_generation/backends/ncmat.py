"""NCMAT-specific structured extraction and reconstruction adapter."""
from __future__ import annotations

from fractions import Fraction
import math
import re


def _target_dyninfo(records):
    """Keep the target species metadata, dropping its old VDOS arrays."""
    from input_output.ncrystal.parsers import expand_ncmat_array_values

    retained = []
    in_array = False
    for record in records:
        key = record[0].lower()
        if key in ("element", "fraction", "type", "temperature", "debye_temp"):
            retained.append(record)
            in_array = False
        elif key in ("vdos_egrid", "vdos_density", "vdos"):
            expand_ncmat_array_values(" ".join(record[1:]))
            in_array = True
        elif in_array:
            expand_ncmat_array_values(" ".join(record))
        else:
            raise ValueError(f"Unsupported target NCMAT DYNINFO field: {key!r}.")
    return retained


def _extract_ncmat(settings, path):
    """Extract NCMAT section parameters without the selected species' VDOS.

    Parameters
    ----------
    settings : RunSettings
        Material configuration identifying the sampled species.
    path : pathlib.Path
        Source NCMAT file.

    Returns
    -------
    dict
        Format version, section records, target species and material config.
        Unperturbed species and extension parameters are preserved as
        tokenized records, not as the original document or raw text blocks.
    """
    from input_output.ncrystal.core import NCrystalFile
    from input_output.ncrystal.parsers import chunk_blocks
    from input_output.ncrystal.liquids import parse_custom_liquids

    template = NCrystalFile.from_file(str(path))
    template.pdos_for_atom(settings.atom_label)
    text = path.read_text(encoding="utf-8")
    sections = []
    target_count = 0
    for tag, values in chunk_blocks(text.splitlines()).items():
        if tag in ("CUSTOM_VDOS", "CUSTOM_VDOSEBINS"):
            raise ValueError("Global custom VDOS cannot be mapped unambiguously to the sampled species.")
        blocks = [values] if not values or isinstance(values[0], str) else values
        for lines in blocks:
            records = [line.split() for line in lines if line.split()]
            is_target = tag == "DYNINFO" and any(
                row == ["element", settings.atom_label] for row in records
            )
            if is_target:
                if [row for row in records if row[0] == "type"] != [["type", "vdos"]]:
                    raise ValueError("Selected NCMAT species must have type vdos.")
                target_count += 1
                records = _target_dyninfo(records)
            sections.append({"tag": tag, "records": records, "sampled_vdos": is_target})
    if target_count != 1:
        raise ValueError(f"Expected exactly one NCMAT dynamics block for {settings.atom_label!r}.")
    state = template.state_of_substance.lower()
    if state and state != settings.material_state:
        raise ValueError(f"NCMAT state {state!r} differs from configured {settings.material_state!r}.")
    liquid = any(section["tag"] == "CUSTOM_LIQUIDS" for section in sections)
    if liquid != (settings.material_state == "liquid"):
        raise ValueError("Liquid NCMAT requires CUSTOM_LIQUIDS; solids must not contain it.")
    if liquid:
        entries = parse_custom_liquids(text)
        if sum(item.atom == settings.atom_label for item in entries) != 1:
            raise ValueError(f"Expected one liquid model for {settings.atom_label!r}.")
    # NCrystal's magic configuration comments can carry physical settings
    # (e.g. lcaxis). Retain the values, not the source comments/document.
    cfg = re.findall(r"NCRYSTALMATCFG\[([^\]\r\n]*)\]", text)
    fractions = {}
    for block in template.dyninfo:
        atom = block["element"]
        if atom in fractions:
            raise ValueError(f"Repeated NCMAT dynamics species: {atom!r}.")
        fractions[atom] = float(Fraction(block["fraction"]))
    if any(not math.isfinite(f) or f <= 0 for f in fractions.values()) or not math.isclose(sum(fractions.values()), 1, abs_tol=1e-6):
        raise ValueError("NCMAT species fractions must be positive and sum to unity.")
    return {
        "version": template.version, "atom_label": settings.atom_label,
        "sections": sections, "material_config": cfg, "fractions": fractions,
        "liquid": liquid,
    }


def _ncmat_text(parameters, grid, density):
    """Render structured NCMAT records and insert the selected VDOS once."""
    lines = [f"NCMAT v{int(parameters['version'])}"]
    lines.extend(f"# NCRYSTALMATCFG[{cfg}]" for cfg in parameters["material_config"])
    inserted = 0
    for section in parameters["sections"]:
        lines.append("@" + section["tag"])
        lines.extend("  " + " ".join(record) for record in section["records"])
        if section["sampled_vdos"]:
            inserted += 1
            lines.append(f"  vdos_egrid {grid[0]:.15g} {grid[-1]:.15g}")
            for i in range(0, len(density), 6):
                prefix = "  vdos_density " if i == 0 else "    "
                lines.append(prefix + " ".join(f"{v:.12g}" for v in density[i:i+6]))
    if inserted != 1:
        raise ValueError("NCMAT must contain exactly one sampled VDOS block.")
    return "\n".join(lines) + "\n"
