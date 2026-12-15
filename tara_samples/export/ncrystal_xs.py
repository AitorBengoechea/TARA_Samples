"""Direct NCrystal model XS, using existing reconstruction and TARA Analyzer.

This path deliberately does not process the delivered ENDF evaluation. It is
restricted to the same monoatomic solid NCMAT representation as MF7 export.
"""
from importlib.metadata import distribution, version
from itertools import chain
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import cross_sections as xs, ncrystal_mf7
from .. import dataset as published
from ..execution import parallel_tasks, performance


def parameters_for(data, metadata):
    """Return compatible stored reconstruction records, or None if absent/unsupported."""
    path = "/reconstruction/ncrystal/parameters_json"
    if metadata["state"] != "solid" or path not in data:
        return None
    parameters = published._read_json(data.get_node(path))
    if parameters["liquid"] or set(parameters["fractions"]) != {parameters["atom_label"]}:
        return None
    # Malformed records are not a reason to silently change the report engine.
    ncrystal_mf7._template(parameters)
    return parameters


def available():
    """Test optional engine availability before starting any calculation."""
    try:
        import NCrystal
    except ModuleNotFoundError as error:
        if error.name == "NCrystal":
            return False
        raise
    # An installed but broken scientific runtime must fail, not silently fall back.
    from processing.backends.ncrystal_processor import NcrystalProcessor, prepare_ncrystal_vdos
    from analyzer.backends.ncrystal_engine import NCrystalEngine
    from analyzer.parsers.ncrystal_parser import NCrystalParser
    return True


def runtime():
    tara = distribution("tara")
    install = json.loads(tara.read_text("direct_url.json") or "{}")
    return {"engine": "ncrystal", "tara_version": tara.version,
            "tara_commit": (install.get("vcs_info", {}).get("commit_id")
                            or os.environ.get("TARA_SAMPLES_TARA_COMMIT")),
            "ncrystal_version": version("NCrystal")}


def _worker(sample_id, path, digest, temperature, atom_label, grid, dedicated):
    if dedicated:
        parallel_tasks.configure_sample_worker_threads()
    import NCrystal as NC
    from processing.backends.ncrystal_processor import NcrystalProcessor
    from analyzer.backends.ncrystal_engine import NCrystalEngine
    from analyzer.parsers.ncrystal_parser import NCrystalParser
    from threadpoolctl import threadpool_limits

    if xs._digest(path) != digest:
        raise ValueError("Prepared NCMAT changed before XS calculation.")
    with threadpool_limits(limits=1):
        if dedicated:
            parallel_tasks.limit_loaded_python_pools()
        # Same transient-state lifecycle as the accepted direct NCrystal control.
        NC.clearCaches()
        try:
            cfg = f"{path};temp={temperature!r}K"
            mat = NC.load(cfg)
            inelastic, coherent, incoherent = NcrystalProcessor._load_scattering_components(cfg)
            # Unused mass/spectrum placeholders: only integrated scattering is requested.
            engine = NCrystalEngine(str(path), temperature, atom_label, mat, None,
                                    1., np.empty(0), np.empty(0), scatter_inelastic=inelastic,
                                    scatter_coherent_elastic=coherent,
                                    scatter_incoherent_elastic=incoherent)
            integ = NCrystalParser().parse(sample_id, engine, energy_grid=grid,
                                           calc_thermodynamics=False, calc_xs_total=True,
                                           calc_xs_inelastic=True, calc_xs_elastic=False).integ
            channels = (integ.xs_total, integ.xs_inelastic)
            if any(c is None or not np.array_equal(c.index.to_numpy(), grid) for c in channels):
                raise ValueError("Missing NCrystal XS channel or changed incident-energy array.")
            rows = np.stack([c.to_numpy(dtype=np.float64) for c in channels])
            xs._validate_rows(rows, grid)
        finally:
            NC.clearCaches()
    if xs._digest(path) != digest:
        raise ValueError("Prepared NCMAT changed during XS calculation.")
    return sample_id, rows


def calculate(data, metadata, parameters, indices, source_ids, temperature, energy_ev, *, n_jobs,
              scratch_parent=None):
    """Replay selected HDF5 rows; report original IDs in the accepted order.

    The source HDF5 uses original IDs; the portable HDF5 uses local indices.
    Reuse the production NCMAT serializer and bounded TARA worker policy.
    """
    ids, indices = tuple(source_ids), tuple(indices)
    if (not 2 <= len(ids) <= xs._MAX_EVALUATIONS or len(ids) != len(indices)
            or ids[0] != 0 or indices[0] != 0 or ids != tuple(sorted(set(ids)))
            or indices != tuple(sorted(set(indices)))
            or any(type(i) is not int or i < 0 for i in (*ids, *indices))):
        raise ValueError("Invalid NCrystal XS selected population or replay mapping.")
    if isinstance(temperature, (bool, np.bool_)):
        raise ValueError("Temperature must be finite and positive in kelvin.")
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive in kelvin.")
    grid = xs._energy_array(energy_ev)
    workers = parallel_tasks.worker_count(n_jobs, len(ids))
    if not available():
        raise ValueError("NCrystal XS requires an installed compatible NCrystal runtime.")
    observed_runtime = runtime()
    section = ncrystal_mf7._template(parameters)
    reference = published._read_reference(data, metadata)
    spectra = chain(((0, reference),), published._reconstruct(data, metadata, list(indices[1:]),
                                                             reference=reference))
    positions = {i: k for k, i in enumerate(ids)}
    matrix = np.empty((len(ids), 2, grid.size), dtype=np.float64)
    hashes, seen = {}, set()
    with (TemporaryDirectory(prefix="tara-ncrystal-xs-", dir=scratch_parent) as directory,
          performance.measure("xs_native_processing")):
        def calls():
            for i, index, (actual, spectrum) in zip(ids, indices, spectra, strict=True):
                if actual != index:
                    raise ValueError("NCrystal XS reconstruction changed the accepted sample order.")
                path = Path(directory) / f"sample_{i:06d}.ncmat"
                ncrystal_mf7._prepare_ncmat(spectrum, parameters, section, path)
                hashes[i] = xs._digest(path)
                yield i, path, hashes[i], temperature, parameters["atom_label"], grid, workers > 1

        for i, rows in parallel_tasks.completed_calls(_worker, calls(), workers, stage="xs_native_task"):
            if i not in positions or i in seen:
                raise ValueError("Unexpected or duplicate NCrystal XS sample identity.")
            xs._validate_rows(rows, grid)
            matrix[positions[i]] = rows
            seen.add(i)
        if seen != set(ids) or set(hashes) != set(ids):
            raise ValueError("Missing NCrystal XS sample results.")
        if any(xs._digest(Path(directory) / f"sample_{i:06d}.ncmat") != hashes[i] for i in ids):
            raise ValueError("Prepared NCMAT changed during selected XS calculation.")
    if runtime() != observed_runtime:
        raise ValueError("NCrystal XS runtime changed during calculation.")
    return xs.CrossSections(ids, grid, matrix[:, 0], matrix[:, 1], temperature, None, 1, workers,
                            None, (), observed_runtime, tuple(hashes[i] for i in ids))


def calculate_report(manifest, source_dataset, *, n_jobs, scratch_parent):
    """Return a model result when supported; only absence permits NJOY fallback."""
    if manifest.get("material_state") != "solid":
        return None
    import tables

    path = published._dataset_path(manifest["material"]) if source_dataset is None else Path(source_dataset)
    with tables.open_file(path, mode="r") as data:
        if "/reconstruction/ncrystal/parameters_json" not in data:
            return None
        metadata, identity = published._dataset_metadata(data, manifest["material"],
                                                         manifest["temperature_k"], "ncrystal")
        parameters = parameters_for(data, metadata)
        if parameters is None or not available():
            return None
        if identity != manifest["dataset_id"] or xs._digest(path) != manifest["dataset_sha256"]:
            raise ValueError("Source dataset changed before NCrystal report calculation.")
        ids = [manifest["reference"]["sample_id"], *(r["sample_id"] for r in manifest["samples"])]
        result = calculate(data, metadata, parameters, ids, ids, manifest["temperature_k"],
                           xs.report_energy_grid(), n_jobs=n_jobs, scratch_parent=scratch_parent)
    if xs._digest(path) != manifest["dataset_sha256"]:
        raise ValueError("Source dataset changed during NCrystal report calculation.")
    return result
