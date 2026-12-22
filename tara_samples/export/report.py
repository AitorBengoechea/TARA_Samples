"""Render the offline evaluation report from accepted provenance and compact diagnostics."""

from base64 import b64encode
from functools import lru_cache
from html import escape
from pathlib import Path
from string import Template

from ..dataset import ROOT
from . import report_science, report_xs


_PROPERTY_NAMES = {
    "cv": "native heat capacity", "teff": "effective temperature",
    "entropy": "entropy", "zero_point_energy": "zero-point energy",
}


def _text(value):
    return escape(str(value), quote=True)


@lru_cache(maxsize=3)
def _logo(filename, mime):
    """Use the original repository logos; no network or image dependency."""
    return f"data:{mime};base64," + b64encode((ROOT / "logo" / filename).read_bytes()).decode("ascii")


def _population(value, label):
    return (f'<div><div class="number">{value:,}</div>'
            f'<div class="label">{label}</div></div>')


def _selection(manifest):
    selection = manifest.get("selection")
    if selection is None:
        return ('<p>Reproducible seeded random draw without replacement; '
                'no thermodynamic inlier filtering was performed.</p>'
                '<div class="selection">' + _population(manifest["dataset_sample_count"],
                                                         "Candidate spectra") + '</div>')
    policy = selection["policy"]
    if policy["method"] != "ensemble_statistical":
        raise ValueError("Unsupported selection policy for evaluation report.")
    properties = ", ".join(_PROPERTY_NAMES.get(prop, prop) for prop in policy["properties"])
    properties = _text(properties[:1].upper() + properties[1:])
    return ('<p>Representative inliers selected using TARA thermodynamic properties at the '
            f'requested temperature. <span class="detail">{properties}.</span></p>'
            '<div class="selection triple">' + _population(policy["candidate_count"], "Candidate spectra") +
            _population(policy["inlier_count"], "Inliers retained") +
            _population(len(manifest["samples"]), "Selected spectra") + '</div>')


def render_report(manifest, *, characterization=None, xs_summary=None):
    """Render after all ENDF and ACE checks have passed; not a new physics check."""
    reference, samples = manifest["reference"], manifest["samples"]
    count = len(samples)
    temperature = manifest["temperature_k"]
    temperatures = sorted({record["encoded_temperature_k"] for record in [reference, *samples]})
    encoded = ('' if temperatures == [temperature] else
               '<br><span class="detail">Encoded: ' + _text(", ".join(map(str, temperatures))) + ' K</span>')
    backend = manifest["engine"]
    ncrystal = manifest.get("ncrystal", {})
    ace = manifest["ace_validation"]
    ace_file = next(record["file"] for record in samples
                    if record["sample_id"] == ace["sample_id"])
    base_evaluation = ""
    if source := ace.get("base_endf_source"):
        base_evaluation = ('<p class="checknote">Base neutron evaluation: '
                           f'{_text(source["nuclear_data_library"])} · <code>{_text(source["filename"])}</code>'
                           f' · {_text(source["acquisition"])} acquisition. '
                           'Exact SHA-256 and source provenance are recorded in the manifest.</p>')
    if component := manifest.get("selected_component"):
        base_evaluation += (f'<p class="checknote">Selected principal atom: {_text(component)}. '
                            'The delivered MF7 evaluates that component of the intact solid, not a compound average.</p>')
    writer_check = ""
    if backend == "njoy":
        njoy_role = "ENDF generation and ACE processing."
        ncrystal_role = "Alternative ENDF backend; not used in this evaluation."
    elif backend == "ncrystal":
        njoy_role = "ACE processing."
        ncrystal_role = "ENDF generation"
        if version := ncrystal.get("ncrystal_version"):
            ncrystal_role += f" (version {_text(version)})"
        ncrystal_role += f'; {_text(ncrystal["sample_writer"])} writer for stochastic evaluations.'
        control = ncrystal.get("same_sample_control") or {}
        if control.get("byte_identical") is True:
            control_file = next(record["file"] for record in samples
                                if record["sample_id"] == control["sample_id"])
            writer_check = ('<tr><td>Native / one-pass byte comparison</td><td><code>'
                            f'{_text(control_file)}</code></td><td class="passed">Passed</td></tr>')
    else:
        raise ValueError("Unsupported evaluation backend.")
    if release := manifest["runtime"].get("njoy_release"):
        njoy_role += f" Version {_text(release)}."
    elif manifest["runtime"].get("njoy_sha256"):
        njoy_role += " Release unrecorded; executable SHA-256 in manifest."
    version = manifest["runtime"].get("tara_version")
    tara_version = f" Version {_text(version)}." if version else ""
    template = Template(Path(__file__).with_name("report_template.html").read_text(encoding="utf-8"))
    science = "" if characterization is None else report_science.render_sections(manifest, characterization)
    if xs_summary is not None:
        science += report_xs.render_section(manifest, xs_summary)
    return template.substitute(
        material=_text(manifest["material"].capitalize()), state=_text(manifest["material_state"]),
        temperature=_text(temperature), encoded=encoded, library=_text(manifest["reference_library"]),
        deliverable=f'{count:,} stochastic {"evaluation" if count == 1 else "evaluations"} + 1 unperturbed reference',
        selection=_selection(manifest), science=science,
        ace_file=_text(ace_file), writer_check=writer_check, base_evaluation=base_evaluation,
        tara_version=tara_version, njoy_role=njoy_role, ncrystal_role=ncrystal_role,
        samples_logo=_logo("logo_mod.png", "image/png"), tara_logo=_logo("logo_2.jpg", "image/jpeg"),
        aprende_logo=_logo("aprende_logo.png", "image/png"),
    )
