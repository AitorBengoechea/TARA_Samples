"""Final HDF5-only acceptance checks, one stochastic sample per material/engine."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import tables

from .manifest import _dataset_summary
from .reconstruction import read_parameters, require_backend


def check_endf(path: Path) -> None:
    """Check basic ENDF-6 record structure and a terminated MF 7 MT 4 section.

    This is a structural smoke test, not a physics or full ENDF validator.
    """
    active = None
    sections = set()
    count = 0
    with path.open(encoding="ascii") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            if len(line) < 75:
                raise ValueError("Truncated ENDF record.")
            mat, mf, mt = int(line[66:70]), int(line[70:72]), int(line[72:75])
            if active is not None:
                if (mat, mf, mt) == active:
                    count += 1
                    continue
                if (mat, mf, mt) == (active[0], 7, 0) and count >= 2:
                    sections.add(active[2])
                    active = None
                    continue
                raise ValueError("Unterminated or incomplete MF 7 section.")
            if mf == 7 and mt > 0 and mat > 0:
                active = (mat, mf, mt)
                count = 1
    if active is not None or 4 not in sections:
        raise ValueError("No complete MF 7 MT 4 thermal inelastic section.")


def acceptance_sample_id(seed: int, material: str, engine: str, n_samples: int) -> int:
    """Select one reproducible stochastic ID without changing TARA's random state."""
    digest = hashlib.sha256(f"acceptance:{seed}:{material}:{engine}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big")).randint(1, n_samples)


def _sample(info, sample_id: int):
    """Replay a selected sample using only persisted data and public TARA APIs.

    Parameters
    ----------
    info : tables.File
        Open schema-6 material file.
    sample_id : int
        Positive global stochastic sample identifier.

    Returns
    -------
    PhononSpectra
        Reconstructed physical spectrum, without right-side padding.
    """
    from core.config import TaraConfig
    from core.data.input_pdos import PhononSpectra
    from core.sampler.concrete_samplers import TaraSampler

    for row in info.root.case_index:
        if int(row["first_sample_id"]) <= sample_id < int(row["stop_sample_id"]):
            group = info.get_node("/samples", f"case_{int(row['case_id']):06d}")
            config = json.loads(group.config_json[:].tobytes().decode("utf-8"))
            generation = json.loads(group.generation_json[:].tobytes().decode("utf-8"))
            for block in group._v_groups.values():
                first, stop = int(block._v_attrs.first_sample_id), int(block._v_attrs.stop_sample_id)
                if not first <= sample_id < stop:
                    continue
                offset = sample_id - first
                if int(block.sample_id[offset]) != sample_id:
                    raise ValueError("Stochastic sample ID mismatch.")
                reference = info.root.reference
                meta = json.loads(info.root._v_attrs.metadata_json)
                spectrum = PhononSpectra.from_standardized(
                    reference.energy_ev[:], reference.density_per_ev[:],
                    original_starts_at_zero=reference._v_attrs.original_starts_at_zero,
                    normalized=meta["auto_normalize_reference"],
                )
                sampler = TaraSampler(
                    config=TaraConfig(**config), spectra=spectrum,
                    amplitude_method=generation["amplitude_method"], spatial_method=generation["spatial_method"],
                )
                amplitude = (block.amplitude_multipliers[offset]
                             if "amplitude_multipliers" in block._v_children else None)
                return sampler.reconstruct_sample(
                    boundaries=block.boundaries_ev[:], spatial_multipliers=block.spatial_multipliers[offset],
                    amplitude_multipliers=amplitude, mode=group._v_attrs.evaluation_mode,
                )
    raise ValueError(f"Stochastic sample {sample_id} not found.")


def _compare_sample(spectrum, expected):
    """Require equal physical support and strict numerical agreement with generation."""
    energy, density = expected
    if spectrum.energy_grid.shape != energy.shape or spectrum.density_values.shape != density.shape:
        raise ValueError("Reconstructed spectrum has a different physical support length.")
    np.testing.assert_allclose(spectrum.energy_grid, energy, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(spectrum.density_values, density, rtol=1e-12, atol=1e-12)


def validate_all(root, materials, seed, expected):
    """Run independent spectrum replay and ENDF acceptance for all materials.

    Parameters
    ----------
    root : pathlib.Path
        Private staging root containing only compact material datasets.
    materials : iterable of str
        Names of all materials sampled in this execution.
    seed : int
        Seed for reproducible random acceptance sample selection.
    expected : dict
        Temporary original spectra keyed by material and stochastic ID.
        Used only as comparison targets, never as reconstruction inputs.

    Raises
    ------
    RuntimeError
        If any required engine or reconstruction fails. No publication occurs.
    """
    backend = require_backend()
    failures = []
    passed = attempted = 0
    print("\nDATASET VALIDATION", flush=True)
    for material in materials:
        path = root / f"{material}.h5"
        try:
            summary = _dataset_summary(path, material)
            with tables.open_file(path, "r") as info:
                metadata = json.loads(info.root._v_attrs.metadata_json)
                parameters = read_parameters(info)
                for engine, values in sorted(parameters.items()):
                    attempted += 1
                    sample_id = acceptance_sample_id(seed, material, engine, summary["n_samples"])
                    try:
                        spectrum = _sample(info, sample_id)
                        _compare_sample(spectrum, expected[material][sample_id])
                        print(f"{material} | {engine} | sample_id={sample_id} | spectrum replay PASSED", flush=True)
                        energy, density = spectrum.energy_grid, spectrum.density_values
                        origin = spectrum.original_starts_at_zero
                        with tempfile.TemporaryDirectory(prefix=".endf-check-", dir=root) as temp:
                            workdir = Path(temp).resolve()
                            output = Path(backend.generate_endf(
                                engine=engine, parameters=values, metadata=metadata,
                                energy_ev=energy, density_per_ev=density,
                                original_starts_at_zero=origin,
                                temperature_k=summary["sampling_temperature_k"], workdir=workdir,
                            ))
                            if not output.is_absolute():
                                output = workdir / output
                            if output.is_symlink() or not output.resolve().is_relative_to(workdir):
                                raise ValueError("Acceptance output must be a regular file inside workdir.")
                            if not output.is_file():
                                raise ValueError("Acceptance calculation produced no ENDF file.")
                            check_endf(output)
                        passed += 1
                        print(f"{material} | {engine} | sample_id={sample_id} | PASSED", flush=True)
                    except Exception as error:
                        message = f"{material} | {engine} | sample_id={sample_id} | FAILED: {error}"
                        failures.append(message)
                        print(message, flush=True)
        except Exception as error:
            message = f"{material} | dataset | FAILED: {error}"
            failures.append(message)
            print(message, flush=True)
    print(f"Validation summary: {passed}/{attempted} engine checks passed; {len(failures)} failure(s).", flush=True)
    if failures or not attempted:
        raise RuntimeError("Dataset acceptance failed; no new material datasets published.")
