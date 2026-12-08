"""Generate the material catalogue in docs/materials.md from materials/manifest.json.

The historical script name is retained for existing commands and CI.
"""

import argparse
import json
import re
from html import escape
from pathlib import Path
from urllib.parse import quote


SOLIDS_HEADER = (
    "| Material | Stochastic samples | Reference library | Sampling basis |",
    "| --- | ---: | --- | --- |",
)
LIQUIDS_HEADER = (
    "| Material | Temperature (K) | Stochastic samples | Reference library | Sampling basis |",
    "| --- | ---: | ---: | --- | --- |",
)


def _cell(value: str) -> str:
    """Render a nonempty string as literal text in a Markdown table cell."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty table text, got {value!r}.")
    text = escape(" ".join(value.split()), quote=False)
    return re.sub(r"([\\|`*_\[\]~])", r"\\\1", text)


def _label(value: str) -> str:
    """Capitalize a dataset label while preserving the case of subsequent letters."""
    text = _cell(value)
    return text[:1].upper() + text[1:]


def _material_rows(materials: list[dict]) -> tuple[list[str], list[str]]:
    """Return solid and liquid table rows in manifest order."""
    if not isinstance(materials, list):
        raise ValueError("The manifest's materials field must be a list.")
    solids, liquids = [], []
    for entry in materials:
        if not isinstance(entry, dict):
            raise ValueError("Each material entry must be an object.")
        material_id = entry["material_id"]
        count = entry["n_samples"]
        if type(count) is not int or count < 0:
            raise ValueError(f"{material_id}: n_samples must be a nonnegative integer.")
        if not isinstance(material_id, str):
            raise ValueError("material_id must be a string.")
        name = _label(material_id.replace("_", " "))
        configuration = entry.get("sampling_configuration", {})
        if not isinstance(configuration, dict):
            raise ValueError(f"{material_id}: sampling_configuration must be an object.")
        basis = configuration.get("basis")
        state = entry["material_state"]
        default_solid = (
            state == "solid"
            and configuration.get("type") == "default"
            and not configuration.get("overrides")
        )
        basis_label = "Unrecorded" if basis is None else _label(basis)
        columns = [
            f"[{name}](../materials/{quote(material_id, safe='')}.h5)",
            f"{count:,}",
            _cell(entry["nuclear_data_library"]),
            "[Default](#default-sampling)" if default_solid else basis_label,
        ]

        match state:
            case "solid":
                solids.append("| " + " | ".join(columns) + " |")
            case "liquid":
                temperature = entry.get("sampling_temperature_k")
                if type(temperature) not in (int, float) or not 0 < temperature < float("inf"):
                    raise ValueError(
                        f"{material_id}: liquid datasets require a positive, finite sampling_temperature_k."
                    )
                columns.insert(1, str(temperature))
                liquids.append("| " + " | ".join(columns) + " |")
            case state:
                raise ValueError(f"{material_id}: unsupported material state {state!r}.")
    return solids, liquids


def _replace_block(readme: str, section: str, lines: list[str]) -> str:
    """Replace the contents of a single generated block in the material document."""
    start = f"<!-- BEGIN GENERATED {section} -->"
    end = f"<!-- END GENERATED {section} -->"
    if readme.count(start) != 1 or readme.count(end) != 1 or readme.index(start) > readme.index(end):
        raise ValueError(f"Material document must contain one pair of ordered {section} markers.")
    before, _, remainder = readme.partition(start)
    _, _, after = remainder.partition(end)
    newline = "\r\n" if remainder.startswith("\r\n") else "\n"
    return before + newline.join((start, *lines, end)) + after


def render_readme(readme: str, materials: list[dict]) -> str:
    """Render the two catalogue tables while retaining the surrounding material document."""
    solids, liquids = _material_rows(materials)
    if not liquids:
        liquids = ["", "No liquid datasets are currently listed."]
    readme = _replace_block(readme, "SOLIDS", [*SOLIDS_HEADER, *solids])
    return _replace_block(readme, "LIQUIDS", [*LIQUIDS_HEADER, *liquids])


def main() -> None:
    """Regenerate the material catalogue, or fail if its generated tables are stale."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the tables without writing")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    readme_path = root / "docs" / "materials.md"
    manifest_path = root / "materials" / "manifest.json"
    try:
        readme = readme_path.read_bytes().decode("utf-8")
        materials = json.loads(manifest_path.read_text(encoding="utf-8"))["materials"]
        generated = render_readme(readme, materials)
        if generated != readme:
            if args.check:
                parser.exit(
                    1, "Material catalogue tables are stale. Run python tools/update_materials_readme.py.\n"
                )
            readme_path.write_bytes(generated.encode("utf-8"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
