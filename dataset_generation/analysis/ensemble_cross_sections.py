"""Characterize a selected stochastic coverage subset with existing native XS adapters."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dataset_generation.analysis.kennard_stone import select_xs_sample_ids
from dataset_generation.analysis.thermodynamic_definitions import TEMPERATURES_K
from tara_samples._shared import ensemble_cross_sections as contract


NATIVE_SOLID_ROUTE = "ncrystal_mf7_njoy"


def choose_engine(reconstruction, base_endf):
    """Select the existing direct NCrystal model, else the verified NJOY path.

    Absence or unsupported composition permits fallback. Validation or native
    failures from an installed compatible engine must propagate.
    """
    from tara_samples.export import ncrystal_xs, ncrystal_mf7

    parameters = reconstruction.get("ncrystal")
    if parameters is not None and not parameters["liquid"] and set(parameters["fractions"]) == {parameters["atom_label"]}:
        ncrystal_mf7._template(parameters)
        if ncrystal_xs.available():
            return "ncrystal"
    if base_endf is not None and Path(base_endf).is_file():
        if "njoy" in reconstruction:
            return "njoy"
        # CAT-00c: NCMAT-only compound solids, natural H or C target.
        # This is selected-component MF7 + THERMR, not direct compound XS.
        if (parameters is not None and not parameters["liquid"]
                and len(parameters["fractions"]) > 1
                and parameters["atom_label"] in ("H", "C")
                and parameters["atom_label"] in parameters["fractions"]):
            return NATIVE_SOLID_ROUTE
    raise ValueError("Ensemble XS requires compatible NCrystal records or NJOY with a verified neutron source.")


def check_native_solid_readiness(reference, parameters, atom, base_endf):
    """Exercise the selected-component export and TARA pairing before sampling."""
    from inspect import signature
    from processing.backends.njoy_executable import resolve_njoy_executable
    from processing.core.config import AceGenerationConfig
    from dataset_generation.backends.tara import generate_endf

    if "expected_component" not in signature(AceGenerationConfig.from_endf).parameters:
        raise RuntimeError("The installed TARA revision lacks selected-component neutron pairing.")
    resolve_njoy_executable(os.environ.get("TARA_NJOY_EXEC") or "njoy")
    temperature = TEMPERATURES_K[0]
    with TemporaryDirectory(prefix="native-solid-preflight-") as directory:
        path = generate_endf(engine="ncrystal", parameters=parameters,
            metadata={"state": "solid", "temperature_model": "fixed_vdos", "atom_label": atom},
            energy_ev=reference.energy_grid, density_per_ev=reference.density_values,
            original_starts_at_zero=bool(reference.original_starts_at_zero),
            temperature_k=temperature, workdir=Path(directory))
        config = AceGenerationConfig.from_endf(base_endf_path=str(base_endf),
            tsl_endf_files={"0": str(path)}, temperature=temperature, emax=5.0,
            nbin=16, tol=.001, mti=221, expected_component=atom)
        if config.natom != 1:
            raise ValueError("Selected-component MF7 must represent exactly one principal atom.")


def _summarize(matrix):
    """Reduce a reference row and selected stochastic XS rows in barns.

    Parameters
    ----------
    matrix : ndarray
        Float64 cross sections of shape (selected_count + 1, energy_points);
        row zero is the independent reference.

    Returns
    -------
    dict
        Reference and pointwise population moments/extrema, all in barns.
    """
    chosen = matrix[1:]
    lo, hi = chosen.min(axis=0), chosen.max(axis=0)
    mean, std = chosen.mean(axis=0), chosen.std(axis=0, ddof=0)
    constant = lo == hi
    mean[constant], std[constant] = lo[constant], 0.0
    return dict(reference=matrix[0].copy(), mean=mean, std=std, min=lo, max=hi)


def _generate_njoy_sample(sample_id, energy, density, origin, parameters, metadata,
                          temperature, workdir, dedicated, mf7_engine="njoy"):
    """Generate a transient MF7 from one stored spectrum using TARA."""
    from tara_samples.execution import parallel_tasks

    if dedicated:
        parallel_tasks.configure_sample_worker_threads()
    from threadpoolctl import threadpool_limits
    from dataset_generation.backends.tara import generate_endf
    identity = []
    with threadpool_limits(limits=1):
        if dedicated:
            parallel_tasks.limit_loaded_python_pools()
        path = generate_endf(engine=mf7_engine, parameters=parameters, metadata=metadata,
                             energy_ev=energy, density_per_ev=density,
                             original_starts_at_zero=origin, temperature_k=temperature,
                             workdir=workdir, runtime_report=identity.append)
    runtime_key = "ncrystal_version" if mf7_engine == "ncrystal" else "njoy_sha256"
    if len(identity) != 1 or not identity[0].get(runtime_key):
        raise ValueError("Missing native MF7 generation runtime identity.")
    path = Path(path).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(workdir.resolve()):
        raise ValueError("Native XS MF7 escaped its transient workspace.")
    return sample_id, path, identity[0]


def _njoy_xs(dataset, metadata, parameters, ids, temperature, grid, base_endf, scratch, *, mf7_engine="njoy"):
    """Produce temporary MF7 files and use the existing full-5-eV XS adapter.

    Only selected IDs plus reference are replayed. At most one temperature's
    selected input tapes are retained; the private workspace is always removed.
    """
    from dataset_generation.persistence.replay import read_sample
    from tara_samples._shared.replay import restore_reference
    from tara_samples.execution import parallel_tasks
    from tara_samples.export import cross_sections as xs

    reference = restore_reference(dataset.root.reference,
        original_starts_at_zero=dataset.root.reference._v_attrs.original_starts_at_zero,
        normalized=metadata["auto_normalize_reference"])
    workers = parallel_tasks.worker_count(-1, len(ids))
    with TemporaryDirectory(prefix="ensemble-xs-njoy-", dir=scratch) as directory:
        root = Path(directory)

        def calls():
            for i in ids:
                spectrum = reference if i == 0 else read_sample(dataset, i)
                workdir = root / f"sample-{i}"
                workdir.mkdir()
                args = (i, spectrum.energy_grid, spectrum.density_values,
                        bool(spectrum.original_starts_at_zero), parameters, metadata,
                        temperature, workdir, workers > 1)
                yield args if mf7_engine == "njoy" else (*args, mf7_engine)

        files, runtimes = {}, {}
        for i, path, identity in parallel_tasks.completed_calls(_generate_njoy_sample, calls(), workers,
                                                       stage="ensemble_xs_mf7"):
            if i not in ids or i in files:
                raise ValueError("Unexpected or duplicate generated XS sample ID.")
            files[i] = path
            runtimes[i] = identity
        if set(files) != set(ids):
            raise ValueError("Missing generated XS MF7 evaluation.")
        component = {"expected_component": metadata["atom_label"]} if mf7_engine == "ncrystal" else {}
        result = xs.calculate_cross_sections({i: files[i] for i in ids}, base_endf,
            temperature, grid, njoy_exec=os.environ.get("TARA_NJOY_EXEC") or "njoy",
            n_jobs=-1, scratch_parent=root, **component)
        if mf7_engine == "ncrystal":
            identity = runtimes[ids[0]]
            if (not identity.get("ncrystal_version") or any(r != identity for r in runtimes.values())
                    or result.principal_atom_count != 1):
                raise ValueError("Selected-component XS requires one scatterer and one NCrystal runtime.")
            return result, identity
        if any(not identity.get("njoy_sha256") or
               any(result.runtime.get(key) != value for key, value in identity.items())
               for identity in runtimes.values()):
            raise ValueError("Generated MF7 and XS processing used different NJOY runtimes.")
        return result


def _native_provenance(result, ids, engine, temperature, grid, metadata):
    """Validate native coordinates, population and engine identity before reduction."""
    from tara_samples.export.cross_sections import _validate_rows
    from tara_samples.export.ensemble_xs import ordered_set_digest

    if (result.source_sample_ids != tuple(ids) or result.temperature_k != temperature
            or not np.array_equal(result.energy_ev, grid) or result.runtime.get("engine") != engine
            or any(result.runtime.get(k) != metadata.get(k) for k in ("tara_version", "tara_commit"))):
        raise ValueError("Native XS results differ from the selected population, grid or runtime.")
    total, inelastic = result.total_barn, result.inelastic_barn
    for matrix in (total, inelastic):
        if matrix.dtype != np.float64 or matrix.shape != (len(ids), grid.size):
            raise ValueError("Invalid native ensemble XS matrix.")
    for a, b in zip(total, inelastic, strict=True):
        _validate_rows(np.stack((a, b)), grid)
    natom = result.principal_atom_count
    if isinstance(natom, (bool, np.bool_)) or not isinstance(natom, (int, np.integer)) or natom < 1:
        raise ValueError("Invalid native XS principal-scatterer count.")
    record = dict(temperature_k=temperature, engine=engine, runtime=result.runtime,
                  principal_atom_count=int(natom))
    if engine == "ncrystal":
        if (result.endf_sha256 or result.base_endf_sha256 is not None
                or result.processing_emax_ev is not None or result.principal_atom_count != 1):
            raise ValueError("Direct NCrystal must not claim NJOY input provenance.")
        record.update(input_kind="reconstructed_ncmat",
                      input_set_sha256=ordered_set_digest(ids, result.ncmat_sha256))
    else:
        base_hash = metadata.get("external_sources", {}).get("sources", {}).get("neutron_endf", {}).get("sha256")
        if (result.ncmat_sha256 or result.base_endf_sha256 != base_hash
                or result.processing_emax_ev != 5.0):
            raise ValueError("NJOY XS did not use the verified neutron input and full processing domain.")
        record.update(input_kind="generated_mf7_endf", input_set_sha256=ordered_set_digest(ids, result.endf_sha256),
                      base_endf_sha256=result.base_endf_sha256, processing_emax_ev=5.0, nbin=16, tolerance=.001)
    return record


def characterize_ensemble_xs(dataset, metadata, reconstruction, properties, requested, *,
                             base_endf=None, scratch_parent=None):
    """Select per temperature and calculate compact approximate XS summaries.

    Parameters
    ----------
    dataset : tables.File
        Completed private compact dataset, open in the generator.
    metadata, reconstruction : dict
        Persisted dataset metadata and engine-specific reconstruction parameters.
    properties : ndarray
        Complete accepted stochastic property rows in original ID order.
    requested : int
        Target stochastic rows per temperature, at most 1000.
    base_endf : pathlib.Path or None
        Verified neutron source required by the NJOY fallback.
    scratch_parent : pathlib.Path or None
        Private existing directory for transient calculations.

    Returns
    -------
    dict
        Selected IDs, incident energies and temperatures, channel summaries
        in barns and actual native provenance per temperature. No raw XS
        matrices or individual MF7/NCMAT inputs are persisted.
    """
    from tara_samples.export import cross_sections as xs, ncrystal_xs

    if (tuple(TEMPERATURES_K) != contract.TEMPERATURES_K
            or metadata.get("state") != "solid" or metadata.get("temperature_model") != "fixed_vdos"
            or len(properties) != metadata["n_samples"] or type(requested) is not int
            or not 1 <= requested <= 1000):
        raise ValueError("Invalid fixed-VDOS ensemble XS characterization request.")
    engine = choose_engine(reconstruction, base_endf)
    grid = xs.report_energy_grid()
    chosen = select_xs_sample_ids(properties, requested)
    summary = dict(temperatures_k=np.asarray(TEMPERATURES_K, dtype=np.float64),
                   energy_ev=grid, selected_sample_ids=chosen, requested_samples=requested,
                   provenance=[], total={key: [] for key in contract.STATISTICS},
                   inelastic={key: [] for key in contract.STATISTICS})
    for temperature, selected in zip(TEMPERATURES_K, chosen, strict=True):
        ids = [0, *(int(i) for i in selected)]
        print(f"Ensemble XS | {temperature:g} K | {engine} | {len(ids)-1} selected + reference", flush=True)
        if engine == "ncrystal":
            result = ncrystal_xs.calculate(dataset, metadata, reconstruction["ncrystal"],
                ids, ids, temperature, grid, n_jobs=-1, scratch_parent=scratch_parent)
        elif engine == NATIVE_SOLID_ROUTE:
            result, mf7_runtime = _njoy_xs(dataset, metadata, reconstruction["ncrystal"], ids,
                temperature, grid, base_endf, scratch_parent, mf7_engine="ncrystal")
        else:
            result = _njoy_xs(dataset, metadata, reconstruction["njoy"], ids,
                              temperature, grid, base_endf, scratch_parent)
        processing = "njoy" if engine == NATIVE_SOLID_ROUTE else engine
        record = _native_provenance(result, ids, processing, temperature, grid, metadata)
        if engine == NATIVE_SOLID_ROUTE:
            record.update(mf7_generation_engine="ncrystal", mf7_generation_runtime=mf7_runtime,
                          selected_component=metadata["atom_label"], xs_basis="selected_principal_atom")
        summary["provenance"].append(record)
        for channel, matrix in (("total", result.total_barn), ("inelastic", result.inelastic_barn)):
            for key, values in _summarize(matrix).items():
                summary[channel][key].append(values)
        del result
    for channel in contract.CHANNELS:
        summary[channel] = {key: np.stack(values) for key, values in summary[channel].items()}
    contract.validate_summary(summary, accepted_samples=len(properties), metadata=metadata)
    return summary
