"""Request-local thermal scattering XS from the exact delivered ENDF tapes.

Both generation backends use TARA's NJOY Processing and Analyzer interfaces.
No LEAPR regeneration, ACER rerun, independent integration or persistent XS
storage is required. The report policy is deliberately separate from the
explicit-energy calculation interface.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from importlib.metadata import distribution, version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .._shared.runtime_provenance import njoy_identity
from ..execution import parallel_tasks, performance


_FULL_EMAX = 5.0
_MAX_EVALUATIONS = 1001  # 1000 selected samples and the separate reference.
# GEN-03c.1c: exact agreement on six graphite evaluations at 293.6 K.
# Scope the reduced report limit to the tested neutron evaluation/runtime.
_GRAPHITE_BASE = "09af11fe72d5d6cdb9f6dff7c6a8a03dfa9f11a8fb6887336fa9bbb326dbad8b"
_GRAPHITE_NJOY = "6e4fddcf30538e222e40d04402362d3776a23c0569198246ccd2d1038357a4e9"
_GRAPHITE_TARA = "d69fd260c010c20092e70913539fa0770c785974"


@dataclass(frozen=True)
class CrossSections:
    """Rows follow source_sample_ids; columns follow the caller's energy array.

    Cross sections are in barns, excluding absorption. NJOY uses the native
    THERMR principal-scatterer convention (NATOM below); direct NCrystal uses
    the monoatomic material per-atom convention. Model results record NCMAT
    digests rather than ENDF/base-neutron inputs or THERMR processing limits.
    Reference ID 0, when supplied, is a separate row, not a population member.
    """
    source_sample_ids: tuple[int, ...]
    energy_ev: np.ndarray
    total_barn: np.ndarray
    inelastic_barn: np.ndarray
    temperature_k: float
    processing_emax_ev: float | None
    principal_atom_count: int
    workers: int
    base_endf_sha256: str | None
    endf_sha256: tuple[str, ...]
    runtime: dict
    ncmat_sha256: tuple[str, ...] = ()


def report_energy_grid():
    """Initial logarithmic perturbation-indicator grid; not a user API limit."""
    return np.geomspace(1e-5, 1.0, 1000)


def _energy_array(values):
    grid = np.asarray(values)
    if grid.ndim != 1 or grid.size == 0 or grid.dtype.kind not in "iuf":
        raise ValueError("Incident energies must be a nonempty one-dimensional real array in eV.")
    grid = np.array(grid, dtype=np.float64, copy=True)
    if not np.isfinite(grid).all() or np.any(grid <= 0):
        raise ValueError("Incident energies must be finite and positive.")
    # The existing TARA ACE/THERMR reference uses a 5 eV limit. Raw MF3
    # may contain zero padding out to much higher energies; it is not support.
    if grid.max() > _FULL_EMAX:
        raise ValueError("Requested energy exceeds the currently qualified 5 eV THERMR domain.")
    return grid


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _file(path):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty ENDF input: {path}.")
    return path


def _inputs(evaluations):
    if not isinstance(evaluations, Mapping) or not 1 <= len(evaluations) <= _MAX_EVALUATIONS:
        raise ValueError("Provide a mapping of 1–1001 source sample IDs to ENDF files.")
    ids = tuple(evaluations)
    if any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Source sample IDs must be nonnegative integers.")
    if sum(i != 0 for i in ids) > 1000:
        raise ValueError("At most 1000 selected stochastic evaluations are supported.")
    paths = tuple(_file(evaluations[i]) for i in ids)
    if len(set(paths)) != len(paths):
        raise ValueError("Each sample ID must identify its own ENDF file.")
    return ids, paths


def _runtime(executable):
    tara = distribution("tara")
    install = json.loads(tara.read_text("direct_url.json") or "{}")
    return {"engine": "njoy", "tara_version": tara.version,
            "tara_commit": install.get("vcs_info", {}).get("commit_id"),
            "endf_parserpy_version": version("endf-parserpy"),
            **njoy_identity(executable)}


def _report_emax(material, temperature, base_hash, runtime):
    if (material == "graphite" and temperature == 293.6
            and base_hash == _GRAPHITE_BASE
            and runtime.get("tara_version") == "1.1.17"
            and runtime.get("tara_commit") == _GRAPHITE_TARA
            and runtime.get("endf_parserpy_version") == "0.19.0"
            and runtime.get("njoy_sha256") == _GRAPHITE_NJOY):
        return 1.5
    return _FULL_EMAX


def _analysis_deck(config, base, path, *, quiet=True):
    """Adapt TARA's validated ACE deck, preserving its numerical controls."""
    from processing.deck_builders.ace_builder import build_ace_deck
    from processing.deck_builders.njoy_modules import build_moder_module, build_stop_card

    deck = build_ace_deck(
        base_endf_path=str(base), tsl_endf_path=str(path), base_za=config.base_za,
        base_mat=config.base_mat, tsl_mat=config.tsl_mat, temp=config.temperature,
        icoh=config.icoh, natom=config.natom, emax=config.emax, suffix=config.suffix,
        za1=config.za1, za2=config.za2, za3=config.za3, elas_mat=config.elas_mat,
        ielas=config.ielas, nbin=config.nbin, tol=config.tol, mti=config.mti, mte=config.mte)
    if deck.count("\nacer\n") != 1 or deck.count("\nthermr\n") != 1:
        raise ValueError("Unexpected TARA ACE deck structure.")
    head, tail = deck.split("\nacer\n", 1)[0].split("\nthermr\n", 1)
    lines = tail.splitlines()
    if (len(lines) != 4 or lines[0].split() != ["-75", "-22", "-23", "/"]
            or lines[1].split()[-2:] != ["2", "/"] or len(lines[1].split()) != 11):
        raise ValueError("Unexpected TARA THERMR control structure.")
    if quiet:
        card = lines[1].split()
        card[-2] = "0"
        lines[1] = " ".join(card)
    return (head + "\nthermr\n" + "\n".join(lines) + "\n"
            + build_moder_module(-23, 26) + build_stop_card())


def _validate_mf3(thermr, mt, grid):
    try:
        table = thermr[3][mt]["xstable"]
        energy = np.asarray(table["E"], dtype=np.float64)
        xs = np.asarray(table["xs"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid MF3 MT{mt} cross section.") from exc
    if (energy.ndim != 1 or energy.shape != xs.shape or energy.size < 2
            or not np.isfinite(energy).all() or not np.isfinite(xs).all()
            or np.any(energy <= 0) or np.any(np.diff(energy) < 0) or np.any(xs < 0)
            or energy[0] > grid.min() or energy[-1] < grid.max()):
        raise ValueError(f"Invalid or insufficient native MF3 MT{mt} support for requested energies.")


def _validate_rows(rows, grid):
    if (rows.dtype != np.float64 or rows.shape != (2, grid.size)
            or not np.isfinite(rows).all() or np.any(rows < 0) or np.any(rows[0] < rows[1])):
        raise ValueError("Invalid total/inelastic thermal scattering cross sections.")


def _extract_xs(thermr, mf7, base, temperature, sample_id, grid, mte):
    from analyzer.backends.njoy_engine import NjoyEngine
    from analyzer.parsers.njoy_parser import NjoyParser

    if (2 in mf7) != bool(mte):
        raise ValueError("MF7 elastic channel differs from the native processing configuration.")
    _validate_mf3(thermr, 221, grid)
    if mte:
        _validate_mf3(thermr, mte, grid)
    # Empty spectrum/mass placeholder is never used: only integrated MF3
    # cross sections are requested. TARA owns interpolation and channel sum.
    engine = NjoyEngine(str(base), temperature, 1.0, np.empty(0), np.empty(0), {7: mf7}, thermr)
    result = NjoyParser().parse(sample_id, engine, energy_grid=grid,
                                calc_thermodynamics=False, calc_xs_total=True,
                                calc_xs_inelastic=True, calc_xs_elastic=False).integ
    channels = (result.xs_total, result.xs_inelastic)
    if any(c is None or not np.array_equal(c.index.to_numpy(), grid) for c in channels):
        raise ValueError("Missing native XS channel or changed incident-energy array.")
    rows = np.stack([c.to_numpy(dtype=np.float64) for c in channels])
    _validate_rows(rows, grid)
    return rows


def _worker(sample_id, path, base, temperature, deck, mte, executable, scratch, grid, dedicated):
    if dedicated:
        parallel_tasks.configure_sample_worker_threads()
    from endf_parserpy import EndfParserPy
    from processing.backends.njoy_processor import NjoyProcessor
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        if dedicated:
            parallel_tasks.limit_loaded_python_pools()
        parser = EndfParserPy()
        processor = NjoyProcessor(njoy_exec=str(executable), temp_dir=str(scratch))
        with processor.execute(deck, input_tapes={"tape20": str(base), "tape70": str(path)}) as run:
            include = [(3, 221)] + ([(3, mte)] if mte else [])
            thermr = parser.parsefile(str(run.tape_path("tape26")), include=include)
            mf7 = parser.parsefile(str(path), include=[(7, 2)]).get(7, {})
            rows = _extract_xs(thermr, mf7, base, temperature, sample_id, grid, mte)
    return sample_id, rows


def _calculate(evaluations, base_endf, temperature, grid, *, njoy_exec, n_jobs, report_material=None, scratch_parent=None, expected_component=None):
    if isinstance(temperature, (bool, np.bool_)):
        raise ValueError("Temperature must be finite and positive in kelvin.")
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive in kelvin.")
    ids, paths = _inputs(evaluations)
    base = _file(base_endf)
    if base in paths:
        raise ValueError("The base neutron ENDF must be distinct from the thermal evaluations.")
    workers = parallel_tasks.worker_count(n_jobs, len(ids))
    from processing.backends.njoy_executable import resolve_njoy_executable
    from processing.core.config import AceGenerationConfig
    from processing.validators.tsl_temperature import validate_tsl_temperature

    executable = resolve_njoy_executable(njoy_exec)
    with performance.measure("xs_preflight"):
        base_hash, hashes = _digest(base), tuple(_digest(p) for p in paths)
        runtime = _runtime(executable)
        emax = (_FULL_EMAX if report_material is None else
                _report_emax(report_material, temperature, base_hash, runtime))
        if grid.max() > emax:
            raise ValueError("Requested energy exceeds the native THERMR processing limit.")
        for sample_id, path in zip(ids, paths, strict=True):
            validate_tsl_temperature(str(path), temperature, sample_id=str(sample_id))
        pairing = {} if expected_component is None else {"expected_component": expected_component}
        config = AceGenerationConfig.from_endf(
            base_endf_path=str(base), tsl_endf_files={str(i): str(p) for i, p in zip(ids, paths, strict=True)},
            temperature=temperature, emax=emax, nbin=16, tol=.001, mti=221, **pairing)
        if expected_component is not None and config.natom != 1:
            raise ValueError("Selected-component MF7 must represent one principal atom.")
        deck = _analysis_deck(config, base, paths[0])
    positions = {i: index for index, i in enumerate(ids)}
    matrix = np.empty((len(ids), 2, grid.size), dtype=np.float64)
    seen = set()
    with (TemporaryDirectory(prefix="tara-xs-", dir=scratch_parent) as directory,
          performance.measure("xs_native_processing")):
        calls = ((i, p, base, temperature, deck, config.mte, executable, Path(directory), grid, workers > 1)
                 for i, p in zip(ids, paths, strict=True))
        for sample_id, rows in parallel_tasks.completed_calls(_worker, calls, workers, stage="xs_native_task"):
            if sample_id not in positions or sample_id in seen:
                raise ValueError("Unexpected or duplicate XS sample identity.")
            _validate_rows(rows, grid)
            matrix[positions[sample_id]] = rows
            seen.add(sample_id)
    if seen != set(ids):
        raise ValueError("Missing XS sample results.")
    if (_digest(base) != base_hash or tuple(_digest(p) for p in paths) != hashes
            or _runtime(executable) != runtime):
        raise ValueError("An XS input or runtime changed during calculation.")
    return CrossSections(ids, grid, matrix[:, 0], matrix[:, 1], temperature, emax,
                         config.natom, workers, base_hash, hashes, runtime)


def calculate_cross_sections(evaluations, base_endf, temperature, energy_ev, *, njoy_exec, n_jobs=-1, scratch_parent=None, expected_component=None):
    """Calculate selected thermal-scattering XS on the caller's energy array.

    ``evaluations`` maps original sample IDs to actual ENDF files, in desired
    row order. ``base_endf`` is the caller's verified neutron source snapshot;
    it is never inferred from an unrelated catalogue. The result uses float64
    eV/barn arrays, including any repeated or unordered input coordinates.
    Full 5 eV THERMR processing is independent of the report policy; requested
    energies outside the established processing domain/native table support raise an error.
    ``scratch_parent`` optionally selects an existing directory for transient
    isolated NJOY tapes; no XS data or tapes persist after completion.
    Optional expected_component binds native solid MF7 to the selected H/C
    neutron evaluation through TARA's own pairing validator.
    """
    pairing = {} if expected_component is None else {"expected_component": expected_component}
    return _calculate(evaluations, base_endf, temperature, _energy_array(energy_ev),
                      njoy_exec=njoy_exec, n_jobs=n_jobs, scratch_parent=scratch_parent, **pairing)


def calculate_report_cross_sections(evaluations, base_endf, temperature, *, material, njoy_exec, n_jobs=-1, scratch_parent=None):
    """Calculate the provisional report grid using verified material context.

    The reduced 1.5 eV setting is restricted to the tested graphite neutron
    source, temperature and runtime. All other cases keep 5 eV. Callers must
    supply the actual material identity from the verified request/manifest.
    """
    if not isinstance(material, str) or not material:
        raise ValueError("Report calculation requires the verified material identity.")
    return _calculate(evaluations, base_endf, temperature, report_energy_grid(),
                      njoy_exec=njoy_exec, n_jobs=n_jobs, report_material=material, scratch_parent=scratch_parent)
