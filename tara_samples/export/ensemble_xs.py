"""Verified delivered-ENDF and direct model XS replay from an extracted bundle."""

import csv
import hashlib
import json
import os
from pathlib import Path


_RUNTIME_KEYS = ("tara_version", "tara_commit", "njoy_sha256", "endf_parserpy_version")


def ordered_set_digest(ids, hashes):
    """Bind original IDs and exact input digests in export-index order."""
    pairs = list(zip(ids, hashes, strict=True))
    if (not pairs or any(type(i) is not int or not isinstance(h, str) or len(h) != 64
                         or any(c not in "0123456789abcdef" for c in h) for i, h in pairs)):
        raise ValueError("Invalid ordered input checksum.")
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("ascii")).hexdigest()


# Preserve the existing ENDF identity API. The NCMAT path uses the same encoding.
endf_set_digest = ordered_set_digest


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inputs(manifest, root, source_ids):
    records = [manifest["reference"], *manifest["samples"]]
    if (len(source_ids) < 2 or len(source_ids) > 1001 or source_ids[0] != 0
            or list(source_ids) != sorted(set(source_ids)) or len(records) != len(source_ids)):
        raise ValueError("Invalid XS export population.")
    directory = root / "samples"
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Extract the original samples/ ENDF directory for XS export.")
    files = {}
    for index, (sample_id, record) in enumerate(zip(source_ids, records, strict=True)):
        name = f"samples/sample_{index}.endf"
        if (record["sample_id"] != sample_id or record["export_index"] != index
                or record["file"] != name or record["role"] != ("reference" if index == 0 else "stochastic")):
            raise ValueError("XS export ENDF mapping differs from the accepted ensemble.")
        path = root / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or invalid delivered ENDF evaluation: {name}.")
        files[sample_id] = path
    hashes = tuple(_digest(p) for p in files.values())
    if endf_set_digest(source_ids, hashes) != manifest.get("xs_endf_set_sha256"):
        raise ValueError("Delivered ENDF set checksum differs from manifest.json.")
    return files, hashes


def calculate(manifest, root, source_ids, energy_ev, *, base_endf, njoy_exec, n_jobs):
    """Calculate the archived population on the independent explicit-energy path."""
    import numpy as np
    from . import cross_sections as xs

    if "xs_endf_set_sha256" not in manifest or "xs_report" not in manifest:
        raise ValueError("Verified XS export requires a bundle with ordered ENDF checksums; older portable exports remain supported.")
    if base_endf is None:
        raise ValueError("Supply the exact neutron evaluation with --base-endf (Python: base_endf).")
    grid = xs._energy_array(xs.report_energy_grid() if energy_ev is None else energy_ev)
    files, hashes = _inputs(manifest, root, source_ids)
    base = Path(base_endf).expanduser().resolve(strict=True)
    base_hash = manifest["ace_validation"]["base_endf_sha256"]
    provenance = manifest["xs_report"]
    _check_report_population(manifest, source_ids)
    if provenance["engine"] == "njoy":
        if (provenance["base_endf_sha256"] != base_hash
                or provenance["nbin"] != 16 or provenance["tolerance"] != .001):
            raise ValueError("XS report provenance differs from the accepted ensemble.")
        expected = provenance["runtime"]
    else:
        from .report_xs import validate_model_provenance

        validate_model_provenance(manifest, provenance, source_ids)
        expected = provenance["njoy_export_runtime"]
    if not base.is_file() or _digest(base) != base_hash:
        raise ValueError("Base neutron ENDF checksum differs from the archived ACE input.")
    if (not isinstance(expected, dict) or any(expected.get(k) != manifest["runtime"].get(k) for k in _RUNTIME_KEYS[:3])
            or any(not expected.get(k) for k in ("tara_version", "njoy_sha256", "endf_parserpy_version"))):
        raise ValueError("Invalid archived XS runtime provenance.")
    from processing.backends.njoy_executable import resolve_njoy_executable

    executable = resolve_njoy_executable(njoy_exec or os.environ.get("TARA_NJOY_EXEC") or "njoy")
    runtime = xs._runtime(executable)
    if any(runtime.get(k) != expected.get(k) for k in _RUNTIME_KEYS):
        raise ValueError("Use the recorded TARA, NJOY and ENDF parser runtime for XS export.")
    component = manifest.get("selected_component")
    options = {}
    if component is not None:
        if (component not in ("H", "C") or manifest.get("xs_basis") != "selected_principal_atom"
                or provenance.get("selected_component") != component or provenance.get("xs_basis") != manifest["xs_basis"]
                or provenance["engine"] != "njoy" or provenance["principal_atom_count"] != 1
                or provenance.get("processing_emax_ev") != 5.0):
            raise ValueError("Invalid selected principal-atom XS provenance.")
        options["expected_component"] = component
    result = xs.calculate_cross_sections(files, base, manifest["temperature_k"], grid,
                                         njoy_exec=executable, n_jobs=n_jobs, **options)
    if (result.source_sample_ids != tuple(source_ids) or not np.array_equal(result.energy_ev, grid)
            or result.temperature_k != manifest["temperature_k"] or result.processing_emax_ev != 5.
            or (provenance["engine"] == "njoy" and result.principal_atom_count != provenance["principal_atom_count"])
            or result.base_endf_sha256 != base_hash or result.endf_sha256 != hashes
            or any(result.runtime.get(k) != expected.get(k) for k in _RUNTIME_KEYS)):
        raise ValueError("XS calculation identity differs from the archived evaluation.")
    for matrix in (result.total_barn, result.inelastic_barn):
        if (matrix.dtype != np.float64 or matrix.shape != (len(source_ids), grid.size)
                or not np.isfinite(matrix).all() or np.any(matrix < 0)):
            raise ValueError("Invalid native XS matrix for export.")
    if np.any(result.total_barn < result.inelastic_barn):
        raise ValueError("Total thermal scattering is smaller than inelastic scattering.")
    return result


def _check_report_population(manifest, source_ids):
    p = manifest.get("xs_report")
    if (not 2 <= len(source_ids) <= 1001 or source_ids[0] != 0
            or list(source_ids) != [r["sample_id"] for r in [manifest["reference"], *manifest["samples"]]]
            or list(source_ids) != sorted(set(source_ids))
            or not isinstance(p, dict) or p["temperature_k"] != manifest["temperature_k"]
            or p["selected_count"] != len(source_ids)-1 or p["engine"] not in ("njoy", "ncrystal")
            or p["unit"] != "barn" or p["population"] != "selected_stochastic_samples"):
        raise ValueError("XS report provenance differs from the accepted ensemble.")


def calculate_model(data, metadata, manifest, source_ids, energy_ev, *, n_jobs):
    """Calculate selected native NCMAT models; no neutron/ENDF inputs required."""
    import numpy as np
    from . import cross_sections as xs, ncrystal_xs

    if "xs_endf_set_sha256" not in manifest or "xs_report" not in manifest:
        raise ValueError("XS export requires a bundle with ordered ENDF checksums; older portable exports remain supported.")
    _check_report_population(manifest, source_ids)
    p = manifest["xs_report"]
    if manifest.get("selected_component") is not None:
        raise ValueError("Direct NCrystal model XS are not qualified for selected compound components.")
    parameters = ncrystal_xs.parameters_for(data, metadata)
    if parameters is None:
        raise ValueError("NCrystal XS requires compatible monoatomic solid NCMAT reconstruction records.")
    if not ncrystal_xs.available():
        raise ValueError("NCrystal XS requires an installed compatible NCrystal runtime.")
    expected_hash = None
    expected_version = manifest.get("ncrystal", {}).get("ncrystal_version")
    if p["engine"] == "ncrystal":
        from .report_xs import validate_model_provenance

        validate_model_provenance(manifest, p, source_ids)
        expected_hash = p["ncmat_set_sha256"]
        expected_version = p["runtime"]["ncrystal_version"]
    elif manifest.get("engine") == "ncrystal":
        records = [manifest["reference"], *manifest["samples"]]
        expected_hash = ordered_set_digest(source_ids, [r["ncmat_sha256"] for r in records])
    current = ncrystal_xs.runtime()
    if (any(current.get(k) != manifest["runtime"].get(k) for k in ("tara_version", "tara_commit"))
            or (expected_version is not None and current["ncrystal_version"] != expected_version)):
        raise ValueError("Use the recorded TARA and, when available, NCrystal runtime for model XS export.")
    grid = xs._energy_array(xs.report_energy_grid() if energy_ev is None else energy_ev)
    result = ncrystal_xs.calculate(data, metadata, parameters, list(range(len(source_ids))),
                                   source_ids, manifest["temperature_k"], grid, n_jobs=n_jobs)
    observed_hash = ordered_set_digest(source_ids, result.ncmat_sha256)
    if (result.runtime != current or result.source_sample_ids != tuple(source_ids)
            or result.temperature_k != manifest["temperature_k"] or not np.array_equal(result.energy_ev, grid)
            or result.processing_emax_ev is not None or result.base_endf_sha256 is not None
            or result.endf_sha256 or result.principal_atom_count != 1
            or (expected_hash is not None and observed_hash != expected_hash)):
        raise ValueError("NCrystal XS calculation identity differs from the archived model.")
    for matrix in (result.total_barn, result.inelastic_barn):
        if (matrix.dtype != np.float64 or matrix.shape != (len(source_ids), grid.size)
                or not np.isfinite(matrix).all() or np.any(matrix < 0)):
            raise ValueError("Invalid native NCrystal XS matrix for export.")
    if np.any(result.total_barn < result.inelastic_barn):
        raise ValueError("Total thermal scattering is smaller than inelastic scattering.")
    return result


def read_energy_file(path):
    """Read one incident energy in eV per line, preserving order and repeats."""
    import numpy as np

    grid = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if grid.shape[1] != 1 or grid.shape[0] == 0:
        raise ValueError("Energy file must contain one incident energy in eV per line (no header).")
    return grid[:, 0]


def write_csv(path, grid, matrix):
    """Serialize float64 values in export-index order with round-trip precision."""
    import numpy as np

    if (matrix.ndim != 2 or matrix.shape[1] != grid.size or not np.isfinite(matrix).all()
            or np.any(matrix < 0)):
        raise ValueError("Invalid XS matrix for CSV export.")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["energy_ev", *(f"sample_{i}" for i in range(matrix.shape[0]))])
        for energy, row in zip(grid, matrix.T, strict=True):
            writer.writerow([format(energy, ".17g"), *(format(v, ".17g") for v in row)])
