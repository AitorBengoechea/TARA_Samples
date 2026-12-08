"""Render the hosted ENDF request summary from the published ZIP manifest."""

import argparse
import html
import json
import os
import string
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
# Escape Markdown punctuation (including table separators) in dynamic text.
_MARKDOWN_ENTITIES = str.maketrans({char: f"&#{ord(char)};" for char in string.punctuation
                                   if char not in ".,-:+/"})


def _text(value):
    """Keep a dynamic value on one line and render it as literal text."""
    return " ".join(str(value).split()).translate(_MARKDOWN_ENTITIES)


def render_summary(manifest, catalogue, artifact_url, logo_url):
    """Return Markdown for a successfully validated and uploaded ENDF ZIP.

    This is a presentation step, not an independent scientific validation.
    The workflow calls it only after the exporter and artifact upload succeed.
    """
    material = manifest["material"]
    entry = next(item for item in catalogue["materials"] if item["material_id"] == material)
    samples = manifest["samples"]
    reference = manifest.get("reference")
    includes_report = reference is not None and reference["file"] == "samples/sample_0.endf"
    contents = "report and provenance manifest" if includes_report else "provenance manifest"
    runtime = manifest["runtime"]
    ace = manifest["ace_validation"]
    records = [reference, *samples] if reference is not None else samples
    encoded_temperatures = sorted({sample["encoded_temperature_k"] for sample in records})
    ace_sample = (f'sample {_text(ace["export_index"])}; dataset sample ID {_text(ace["sample_id"])}'
                  if "export_index" in ace else f'sample {_text(ace["sample_id"])}')
    temperatures = ", ".join(str(value) for value in encoded_temperatures)
    rows = [
        ("Material", material.capitalize()),
        ("Requested temperature", f'{manifest["temperature_k"]} K'),
        ("Encoded temperature(s)", f"{temperatures} K"),
        ("Stochastic samples", len(samples)),
        ("Reference ENDF", reference["file"] if reference is not None else "Not included"),
        ("Reference library", manifest["reference_library"]),
        ("Catalogue stochastic samples", f'{entry["n_samples"]:,}'),
        ("Processing engine", manifest["engine"].upper()),
        ("Data format", "ENDF-6 · MF 7 / MT 4"),
    ]
    lines = [
        f'<img src="{html.escape(logo_url, quote=True)}" alt="TARA_Samples" width="360">',
        "", "## ✅ Your ENDF files are ready", "",
        f'### [⬇ Download ENDF samples]({artifact_url})', "",
        f"**endf-samples.zip** · {len(records)} ENDF files + {contents} · 7-day retention",
        "", "> **Development data.** The graphite ensemble is provided for testing, not as an official qualified dataset.",
        "", "### Request and dataset", "", "| Parameter | Value |", "| --- | --- |",
    ]
    lines.extend(f"| {label} | {_text(value)} |" for label, value in rows)
    lines.extend([
        "", "### Validation results", "",
        "| Check | Result |", "| --- | --- |",
        "| Distinct stochastic sample IDs | ✅ Passed |",
        "| ENDF MF 7 / MT 4 structure (all evaluations) | ✅ Passed |",
        "| Encoded temperature (all evaluations) | ✅ Passed |",
        f'| NJOY ACE conversion ({ace_sample}) | ✅ Passed |',
        "| ZIP artifact publication | ✅ Passed |", "",
        "<details>", "<summary>Scientific and software provenance</summary>", "",
        f'- Dataset ID: {_text(manifest["dataset_id"])}',
        f'- Dataset SHA-256: {_text(manifest["dataset_sha256"])}',
        f'- Selection seed: {_text(manifest["selection_seed"])}',
        '- Dataset sample IDs: ' + ", ".join(_text(sample["sample_id"]) for sample in samples),
        f'- TARA version: {_text(runtime["tara_version"])}',
        f'- TARA commit: {_text(runtime["tara_commit"])}',
        f'- Runtime image: {_text(runtime["runtime_image"])}',
        f'- NJOY SHA-256: {_text(runtime["njoy_sha256"])}',
        f'- ACE SHA-256: {_text(ace["ace_sha256"])}',
        f'- Base neutron ENDF SHA-256: {_text(ace["base_endf_sha256"])}',
        "", ("Open `report.html` after extracting the ZIP for the evaluation report; see `manifest.json` for the complete provenance."
             if includes_report else "See `manifest.json` in the ZIP for the complete provenance."),
        "", "</details>", "",
        "---", "Powered by TARA · APRENDE · ASNR · Horizon Europe", "",
    ])
    return "\n".join(lines)


def main():
    """Append the results to the current GitHub Actions job summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    artifact_url = os.environ["ARTIFACT_URL"]
    if not artifact_url:
        raise ValueError("The artifact upload did not provide a download URL.")
    logo_url = (f'{os.environ["GITHUB_SERVER_URL"]}/{os.environ["GITHUB_REPOSITORY"]}'
                f'/raw/{os.environ["GITHUB_SHA"]}/logo/logo_mod.png')
    with ZipFile(args.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    catalogue = json.loads((ROOT / "materials/manifest.json").read_text(encoding="utf-8"))
    summary = render_summary(manifest, catalogue, artifact_url, logo_url)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as output:
        output.write(summary)


if __name__ == "__main__":
    main()
