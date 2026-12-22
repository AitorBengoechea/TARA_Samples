"""Transient selected-ensemble XS diagnostics and offline variability figures."""

import math
from html import escape
from hashlib import file_digest
from pathlib import Path

from . import report_science as science
from ..execution import performance


def _ids(manifest):
    ids = [manifest["reference"]["sample_id"], *(r["sample_id"] for r in manifest["samples"])]
    if (len(ids) < 2 or len(ids) > 1001 or any(type(i) is not int for i in ids)
            or ids[0] != 0 or ids != sorted(set(ids))):
        raise ValueError("Invalid XS report population.")
    return ids


def _digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def summarize(manifest, result, *, endf_sha256=None, njoy_export_runtime=None):
    """Reduce both native matrices in accepted export order; reference is separate."""
    import numpy as np
    from .cross_sections import report_energy_grid

    ids = _ids(manifest)
    grid = result.energy_ev
    if (list(result.source_sample_ids) != ids or result.temperature_k != manifest["temperature_k"]
            or grid.dtype != np.float64 or not np.array_equal(grid, report_energy_grid())):
        raise ValueError("XS results differ from the accepted population, temperature or report grid.")
    total, inelastic = result.total_barn, result.inelastic_barn
    for matrix in (total, inelastic):
        if (matrix.dtype != np.float64 or matrix.shape != (len(ids), grid.size)
                or not np.isfinite(matrix).all() or np.any(matrix < 0)):
            raise ValueError("Invalid native XS matrix for the report.")
    if np.any(total < inelastic):
        raise ValueError("Total thermal scattering is smaller than inelastic scattering.")

    def moments(matrix):
        chosen = matrix[1:]
        lo, hi = chosen.min(axis=0), chosen.max(axis=0)
        mean, std = chosen.mean(axis=0), chosen.std(axis=0, ddof=0)
        # Mathematically constant columns have exactly zero spread. Avoid
        # roundoff in the two-pass reduction when all input values are equal.
        constant = lo == hi
        mean[constant], std[constant] = lo[constant], 0.0
        return {key: values.tolist() for key, values in (
            ("reference", matrix[0]), ("mean", mean), ("std", std), ("min", lo), ("max", hi))}

    engine = result.runtime.get("engine", "njoy")
    p = {"engine": engine, "temperature_k": result.temperature_k,
         "population": "selected_stochastic_samples", "selected_count": len(ids)-1,
         "std_ddof": 0, "unit": "barn", "principal_atom_count": result.principal_atom_count,
         "energy_grid": {"spacing": "logarithmic", "min_ev": float(grid[0]),
                         "max_ev": float(grid[-1]), "points": int(grid.size)},
         "runtime": result.runtime}
    if manifest.get("selected_component") is not None:
        p.update(selected_component=manifest["selected_component"], xs_basis=manifest["xs_basis"])
    if engine == "njoy":
        p.update(processing_emax_ev=result.processing_emax_ev, nbin=16, tolerance=.001,
                 base_endf_sha256=result.base_endf_sha256)
        hashes = result.endf_sha256
    elif engine == "ncrystal":
        from .ensemble_xs import ordered_set_digest

        if endf_sha256 is None or njoy_export_runtime is None:
            raise ValueError("NCrystal report requires separate delivered ENDF and NJOY export bindings.")
        if (result.processing_emax_ev is not None or result.base_endf_sha256 is not None
                or result.endf_sha256 or result.principal_atom_count != 1):
            raise ValueError("Direct NCrystal results cannot claim THERMR inputs or processing limits.")
        p.update(input_kind="reconstructed_ncmat", ncmat_set_sha256=ordered_set_digest(ids, result.ncmat_sha256),
                 njoy_export_runtime=njoy_export_runtime)
        hashes = endf_sha256
    else:
        raise ValueError("Unsupported XS report engine.")
    return {"dataset_id": manifest["dataset_id"], "dataset_sha256": manifest["dataset_sha256"],
            "source_sample_ids": ids, "endf_sha256": list(hashes),
            "energy_ev": grid.tolist(), "total": moments(total), "inelastic": moments(inelastic),
            "provenance": p}


def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_model_provenance(manifest, p, ids):
    """Check model provenance without implying that NCrystal processed ENDF files."""
    from .ensemble_xs import ordered_set_digest

    runtime = p["runtime"]
    njoy_runtime = p.get("njoy_export_runtime", {})
    if (p.get("input_kind") != "reconstructed_ncmat" or not _valid_digest(p.get("ncmat_set_sha256"))
            or p["principal_atom_count"] != 1 or runtime.get("engine") != "ncrystal"
            or not runtime.get("ncrystal_version")
            or any(key in p for key in ("nbin", "tolerance", "processing_emax_ev", "base_endf_sha256"))
            or any(runtime.get(key) != manifest["runtime"].get(key) for key in ("tara_version", "tara_commit"))
            or not isinstance(njoy_runtime, dict) or not njoy_runtime.get("endf_parserpy_version")
            or any(njoy_runtime.get(key) != manifest["runtime"].get(key)
                   for key in ("tara_version", "tara_commit", "njoy_sha256"))):
        raise ValueError("NCrystal XS report provenance differs from the accepted model or runtime.")
    if manifest.get("engine") == "ncrystal":
        records = [manifest["reference"], *manifest["samples"]]
        if (p["ncmat_set_sha256"] != ordered_set_digest(ids, [r["ncmat_sha256"] for r in records])
                or runtime["ncrystal_version"] != manifest["ncrystal"]["ncrystal_version"]):
            raise ValueError("NCrystal XS model differs from the prepared MF7 generation inputs.")


def validate(manifest, summary, files=None):
    """Bind transient diagnostics to the same manifest and exact ENDF bytes."""
    ids = _ids(manifest)
    p = summary["provenance"]
    if (summary["dataset_id"] != manifest["dataset_id"]
            or summary["dataset_sha256"] != manifest["dataset_sha256"]
            or summary["source_sample_ids"] != ids or p["selected_count"] != len(ids)-1
            or p["temperature_k"] != manifest["temperature_k"]
            or p["population"] != "selected_stochastic_samples"
            or p["std_ddof"] != 0 or p["unit"] != "barn"
            or type(p["principal_atom_count"]) is not int or p["principal_atom_count"] < 1):
        raise ValueError("XS report provenance differs from the accepted evaluation.")
    component = manifest.get("selected_component")
    if component is not None and (
            component not in ("H", "C") or manifest.get("xs_basis") != "selected_principal_atom"
            or p.get("selected_component") != component or p.get("xs_basis") != manifest["xs_basis"]
            or p["engine"] != "njoy" or p["principal_atom_count"] != 1
            or p.get("processing_emax_ev") != 5.0
            or any(r.get("selected_component") != component for r in [manifest["reference"], *manifest["samples"]])):
        raise ValueError("XS report differs from the selected principal-atom evaluation.")
    runtime = p["runtime"]
    if p["engine"] == "njoy":
        if (p["base_endf_sha256"] != manifest["ace_validation"]["base_endf_sha256"]
                or p["nbin"] != 16 or p["tolerance"] != .001
                or p["processing_emax_ev"] not in (1.5, 5.0)
                or any(runtime.get(key) != manifest["runtime"].get(key)
                       for key in ("tara_version", "tara_commit", "njoy_sha256"))):
            raise ValueError("XS report provenance differs from the accepted NJOY evaluation.")
    elif p["engine"] == "ncrystal":
        validate_model_provenance(manifest, p, ids)
    else:
        raise ValueError("Unsupported XS report engine.")
    hashes = summary["endf_sha256"]
    if (len(hashes) != len(ids) or any(not isinstance(h, str) or len(h) != 64
                                     or any(c not in "0123456789abcdef" for c in h) for h in hashes)):
        raise ValueError("Missing or invalid XS input hashes.")
    if files is not None and (set(files) != set(ids) or hashes != [_digest(files[i][0]) for i in ids]):
        raise ValueError("XS report ENDF input checksum mismatch.")
    grid = science._series(summary["energy_ev"], length=1000, increasing=True)
    if (grid[0] != 1e-5 or grid[-1] != 1.0 or p["energy_grid"] != {
            "spacing": "logarithmic", "min_ev": 1e-5, "max_ev": 1.0, "points": 1000}):
        raise ValueError("Invalid XS report grid.")
    # The exact NumPy grid is checked in summarize(). At the rendering
    # boundary verify the serialized logarithmic coordinates without NumPy.
    if any(not math.isclose(math.log10(e), -5 + 5*i/999, rel_tol=0., abs_tol=4e-15)
           for i, e in enumerate(grid)):
        raise ValueError("Invalid logarithmic XS report coordinates.")
    for name in ("total", "inelastic"):
        row = summary[name]
        for field in ("reference", "mean", "std", "min", "max"):
            science._series(row[field], length=len(grid), nonnegative=True)
        for lo, m, sd, hi in zip(row["min"], row["mean"], row["std"], row["max"], strict=True):
            # Same display consistency allowance as the VDOS renderer;
            # this is not a tolerance for scientific equivalence of inputs.
            tolerance = 64 * math.ulp(1.0) * hi
            if (lo > hi or lo-m > tolerance or m-hi > tolerance or sd-(hi-lo)/2 > tolerance
                    or (lo == hi and (m != lo or sd != 0)) or (len(ids) == 2 and lo != hi)):
                raise ValueError("Invalid XS report population moments.")
    for field in ("reference", "min", "max"):
        if any(a < b for a, b in zip(summary["total"][field], summary["inelastic"][field], strict=True)):
            raise ValueError("Inconsistent total and inelastic XS summaries.")
    if "xs_report" in manifest and manifest["xs_report"] != p:
        raise ValueError("XS report differs from archived provenance.")


def calculate(manifest, files, base_endf, njoy_exec, work, *, n_jobs, source_dataset=None):
    """Prefer the compatible model; otherwise retain the exact delivered-ENDF route."""
    from .cross_sections import calculate_report_cross_sections

    ids = _ids(manifest)
    if set(files) != set(ids) or _digest(base_endf) != manifest["ace_validation"]["base_endf_sha256"]:
        raise ValueError("XS report inputs differ from accepted ENDF/ACE inputs.")
    result = None
    summary_options = {}
    with performance.measure("xs_report_calculation"):
        component = manifest.get("selected_component")
        if component is not None:
            from .cross_sections import calculate_cross_sections, report_energy_grid

            result = calculate_cross_sections(
                {i: files[i][0] for i in ids}, base_endf, manifest["temperature_k"],
                report_energy_grid(), njoy_exec=njoy_exec, n_jobs=n_jobs,
                scratch_parent=work, expected_component=component)
        elif manifest.get("material_state") == "solid":
            from . import ncrystal_xs

            # Bind the actual delivered population separately from model inputs.
            endf_hashes = [_digest(files[i][0]) for i in ids]
            result = ncrystal_xs.calculate_report(manifest, source_dataset, n_jobs=n_jobs, scratch_parent=work)
            if result is not None:
                from importlib.metadata import version

                summary_options = {"endf_sha256": endf_hashes,
                    "njoy_export_runtime": {**manifest["runtime"], "endf_parserpy_version": version("endf-parserpy")}}
        if result is None:
            result = calculate_report_cross_sections(
                {i: files[i][0] for i in ids}, base_endf, manifest["temperature_k"],
                material=manifest["material"], njoy_exec=njoy_exec, n_jobs=n_jobs, scratch_parent=work)
    if _digest(base_endf) != manifest["ace_validation"]["base_endf_sha256"]:
        raise ValueError("Base neutron ENDF changed during report calculation.")
    with performance.measure("xs_report_statistics"):
        summary = summarize(manifest, result, **summary_options)
        validate(manifest, summary, files)
    return summary


def figure_svg(grid, row, name, label, *, standalone=False):
    """Render stored XS statistics as a static SVG on the existing report grid.

    Parameters
    ----------
    grid : sequence of float
        Incident neutron energy coordinates in eV.
    row : dict
        Reference, mean, std, min and max in barns, aligned with grid.
    name, label : str
        Curve-ID suffix and figure title.
    standalone : bool
        Include intrinsic image dimensions for a standalone SVG asset.

    Returns
    -------
    str
        Complete SVG, without surrounding HTML.
    """
    name, label = escape(name, quote=True), escape(label, quote=True)
    ref, mean, sd, lo, hi = (row[k] for k in ("reference", "mean", "std", "min", "max"))
    lower = [max(0., m-s) for m, s in zip(mean, sd, strict=True)]
    upper = [m+s for m, s in zip(mean, sd, strict=True)]
    left, right, top, bottom = 104, 750, 48, 284
    limit = max(max(ref), max(hi), max(upper)) * 1.05
    if not math.isfinite(limit):
        raise ValueError("Invalid XS report axis limit.")
    # An absent scattering channel can be identically zero.
    if limit == 0:
        limit = 1.0
    scale = 10 ** math.floor(math.log10(limit / 6))
    step = next(k*scale for k in (1, 2, 2.5, 5, 10) if k*scale >= limit/6)
    ymax = math.ceil(limit/step)*step
    px = lambda x: left + (right-left)*(math.log10(x)+5)/5
    py = lambda y: bottom - (bottom-top)*y/ymax

    def points(values):
        return science._points(grid, values, px, py)

    def band(identifier, lower, upper, color, opacity):
        polygon = points(upper) + " " + science._points(grid[::-1], lower[::-1], px, py)
        return f'<polygon id="xs-{name}-{identifier}" points="{polygon}" fill="{color}" fill-opacity="{opacity}"/>'

    dimensions = ' width="780" height="356"' if standalone else ''
    lines = [f'<svg{dimensions} viewBox="0 0 780 356" role="img" aria-label="{label}: reference and selected variability" xmlns="http://www.w3.org/2000/svg">',
             '<rect width="780" height="356" fill="white"/>',
             '<g font-family="DejaVu Sans,sans-serif" font-size="13" fill="black">',
             f'<text x="427" y="30" font-size="21" text-anchor="middle">{label}</text>']
    for decade, tick in zip(range(-5, 1), ('10⁻⁵', '10⁻⁴', '10⁻³', '10⁻²', '10⁻¹', '1'), strict=True):
        x = px(10.**decade)
        lines += [f'<path d="M{x:.2f} {top} V{bottom}" stroke="#e5e9ec"/>',
                  f'<path d="M{x:.2f} {bottom} v5" stroke="black"/>',
                  f'<text x="{x:.2f}" y="305" text-anchor="middle">{tick}</text>']
    for i in range(round(ymax/step)+1):
        value = i*step
        y = py(value)
        lines += [f'<path d="M{left} {y:.2f} H{right}" stroke="#e5e9ec"/>',
                  f'<path d="M{left} {y:.2f} h-5" stroke="black"/>',
                  f'<text x="94" y="{y+4:.2f}" text-anchor="end">{value:g}</text>']
    lines += [band("range-band", lo, hi, "#c3d8e9", ".6"),
              band("sd-band", lower, upper, "#7eadd1", ".55"),
              science._polyline(points(mean), "#216797", 1.8, f' id="xs-{name}-mean"'),
              science._polyline(points(ref), "black", 1.8, f' id="xs-{name}-reference" stroke-dasharray="5 3"'),
              f'<rect x="{left}" y="{top}" width="{right-left}" height="{bottom-top}" fill="none" stroke="black"/>',
              '<text x="427" y="337" font-size="17" text-anchor="middle">Incident neutron energy [eV]</text>',
              '<text transform="translate(24 166) rotate(-90)" font-size="17" text-anchor="middle">Cross section [barn]</text></g></svg>']
    return "".join(lines)


def _chart(grid, row, name, label):
    """Preserve the existing report HTML wrapper around the shared SVG."""
    return '<div class="figure">' + figure_svg(grid, row, name, label) + '</div>'


def render_section(manifest, summary):
    """Render two static variability indicators; no script or numeric matrix."""
    validate(manifest, summary)
    p = summary["provenance"]
    count = p["selected_count"]
    grid = summary["energy_ev"]
    model = p["engine"] == "ncrystal"
    basis = ("Calculated directly with NCrystal from reconstructed NCMAT models; not a calculation from the delivered ENDF files."
             if model else "Evaluated from the delivered ENDF files using NJOY THERMR.")
    units = ("barns per atom in the monoatomic NCrystal material convention" if model else
             "barns in the native THERMR principal-scatterer convention")
    if manifest.get("selected_component") is not None:
        units = f'barns per selected {escape(manifest["selected_component"])} principal atom, not a compound average'
    access = ''
    if manifest.get("ensemble") and manifest.get("xs_endf_set_sha256"):
        access = (' Extract the archive and run <code>bash export_ensemble xs --backend njoy --base-endf /path/to/neutron.endf</code> '
                  'for delivered-ENDF cross sections using the recorded runtime and exact neutron input.')
        if not manifest.get("selected_component") and "ncmat" in manifest["ensemble"].get("reconstruction_records", []):
            access += (' Alternatively, <code>bash export_ensemble xs --backend ncrystal</code> calculates model cross sections '
                       'when the stored NCMAT model and runtime are compatible. The two engines need not agree exactly.')
    return (f'<section class="section science" aria-labelledby="xs-heading"><h2 id="xs-heading">Thermal neutron scattering cross sections at {p["temperature_k"]:g} K</h2>'
            f'<p>Compare the unperturbed reference with the variability of the {count:,} selected stochastic evaluations.</p>'
            f'<p class="detail">{escape(str(manifest["material"]).capitalize())} · Incident energy: 10⁻⁵–1 eV (1,000 logarithmically spaced points) · {basis}</p>'
            + science.variability_legend() + '<div class="xs-figures">'
            + _chart(grid, summary["total"], "total", "Total thermal scattering")
            + _chart(grid, summary["inelastic"], "inelastic", "Inelastic scattering") + '</div>'
            f'<p class="figure-caption">Black dashed: reference. Blue line: mean; dark band: mean ± population SD; light band: min–max of all {count:,} selected evaluations.</p>'
            f'<p class="checknote">All selected stochastic evaluations are equally weighted, excluding the reference. Total thermal scattering includes elastic and inelastic scattering, not absorption. Cross sections are in {units}. The lower SD display bound is clipped at zero. Pointwise bands are descriptive, not confidence or experimentally qualified uncertainty intervals.</p>'
            '<p class="checknote">The report grid is a default for visualization. User-defined incident-energy arrays are supported independently by the XS calculation interface within its qualified domain. Complete numerical XS matrices are not embedded in the report.'
            + access + '</p></section>')
