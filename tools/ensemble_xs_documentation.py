"""Read-only presentation of validated material XS coverage summaries."""
from html import escape

from tara_samples.export.report_xs import figure_svg


CHANNEL_LABELS = {"total": "Total thermal scattering", "inelastic": "Inelastic thermal scattering"}
CAPTION = ("Black dashed: reference; blue line: mean; darker band: mean ± population SD; "
           "lighter band: observed minimum–maximum. The lower SD display bound is clipped at zero; "
           "stored statistics are unchanged.")


def _description(summary, accepted_count):
    """Describe the actual selected population and recorded XS convention."""
    selected = summary["selected_sample_ids"].shape[1]
    p = summary["provenance"][0]
    runtime = p["runtime"]
    if p.get("xs_basis") == "selected_principal_atom":
        generation = p["mf7_generation_runtime"]["ncrystal_version"]
        release = runtime.get("njoy_release")
        backend = (f'NCrystal {generation}: native MF7 generation from the intact compound; '
                   + "NJOY" + (f" {release}" if release else "")
                   + f": THERMR with the verified neutron evaluation, full {p['processing_emax_ev']:g} eV processing. "
                   + f"Cross sections in barns per selected principal {p['selected_component']} atom "
                   + f"(NATOM = {p['principal_atom_count']}). Not whole-compound cross sections.")
    elif p["engine"] == "ncrystal":
        backend = (f'NCrystal {runtime["ncrystal_version"]}: direct model XS from reconstructed NCMAT, '
                   'not calculated from delivered ENDF files. Cross sections in barns per atom.')
    else:
        release = runtime.get("njoy_release")
        backend = ("NJOY" + (f" {release}" if release else "") +
                   ": generated MF7 and THERMR using the verified neutron evaluation, full 5 eV processing. "
                   f'Cross sections in barns in the native principal-scatterer convention '
                   f'(NATOM = {p["principal_atom_count"]}).')
    selection = (f'At each temperature, {selected:,} of {accepted_count:,} accepted stochastic samples '
                 f'are selected independently (requested {summary["requested_samples"]:,}) using '
                 'Kennard–Stone coverage of the standardized thermodynamic feature space. '
                 'The unperturbed reference (sample ID 0) is excluded from the equally weighted '
                 'selected-sample statistics; population SD uses ddof=0.')
    limitation = ('This is an approximate coverage characterization, not the complete ensemble XS distribution. '
                  'The mean and standard deviation describe only the selected subset; the observed min–max '
                  'is not guaranteed to contain all accepted samples. The bands are not confidence, '
                  'percentile or experimentally qualified uncertainty intervals.')
    physical = ('Incident neutron energy: 10⁻⁵–1 eV, 1,000 logarithmically spaced points. '
                'Total thermal scattering includes elastic and inelastic scattering, not absorption. '
                'Different backend models need not agree numerically.')
    return selection, backend, physical, limitation


def _temperature_panel(summary, index, figure_dir, marker):
    """Return a static temperature panel and its two complete SVG assets."""
    temperature = float(summary["temperatures_k"][index])
    figures = {}
    body = []
    record = summary["provenance"][index]
    caption = CAPTION
    if record.get("xs_basis") == "selected_principal_atom":
        caption = f"Cross sections in barns per selected principal {record['selected_component']} atom. " + caption
    for channel, label in CHANNEL_LABELS.items():
        filename = f"ensemble_xs_{channel}_t_{index:04d}.svg"
        title = f"{label} — {temperature:g} K"
        row = {name: values[index] for name, values in summary[channel].items()}
        svg = figure_svg(summary["energy_ev"], row, f"{channel}-t{index:04d}", title, standalone=True)
        figures[filename] = marker + "\n" + svg + "\n"
        body.append(f'<figure><img src="{escape(figure_dir + "/" + filename, quote=True)}" '
                    f'alt="{escape(title, quote=True)}: reference and selected XS variability">'
                    f'<figcaption>{escape(title)}. {escape(caption)}</figcaption></figure>')
    opened = " open" if index == 0 else ""
    panel = (f'<details id="xs-temperature-{index}" class="temperature-panel"{opened}>'
             f'<summary>{temperature:g} K</summary>\n' + "\n".join(body) + "\n</details>")
    return panel, figures


def render(name, figure_dir, summary, accepted_count, marker):
    """Render all stored temperature summaries without scientific recalculation.

    Parameters
    ----------
    name : str
        Material display name.
    figure_dir : str
        Relative path for generated material figure assets.
    summary : dict
        Validated compact HDF5 XS summary returned by the shared reader.
    accepted_count : int
        Complete accepted stochastic population.
    marker : str
        Existing generated-file ownership marker.

    Returns
    -------
    tuple of str and dict
        HTML fragment and eight standalone SVG assets; no stored arrays are
        resampled, normalized or modified by the rendering.
    """
    description = "\n".join(f"<p>{escape(text)}</p>" for text in _description(summary, accepted_count))
    panels, figures = [], {}
    for index in range(len(summary["temperatures_k"])):
        panel, assets = _temperature_panel(summary, index, figure_dir, marker)
        panels.append(panel)
        figures.update(assets)
    fragment = (f'<h3>Approximate cross-section variability — {escape(name)}</h3>\n'
                + description + '\n<div id="xs-temperature-panels">\n'
                + "\n".join(panels) + "\n</div>")
    return fragment, figures


# Keep this enhancement independent of the existing thermodynamic selector.
# Without JavaScript, all four native details panels remain available.
TEMPERATURE_SCRIPT = """<script>
'use strict';
{
  const xsContainer = document.getElementById('xs-temperature-panels');
  if (xsContainer) {
    const panels = Array.from(xsContainer.querySelectorAll('details.temperature-panel'));
    if (panels.length) {
      const controls = document.createElement('div');
      controls.className = 'temperature-controls';
      controls.setAttribute('role', 'group');
      controls.setAttribute('aria-label', 'Cross-section calculation temperature');
      const buttons = panels.map((panel, index) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = panel.querySelector('summary').textContent;
        button.setAttribute('aria-controls', panel.id);
        button.addEventListener('click', () => select(index));
        controls.append(button);
        return button;
      });
      function select(index) {
        panels.forEach((panel, i) => {
          panel.hidden = i !== index;
          panel.open = i === index;
          buttons[i].setAttribute('aria-pressed', String(i === index));
        });
      }
      xsContainer.prepend(controls);
      xsContainer.classList.add('enhanced');
      select(0);
    }
  }
}
</script>"""
