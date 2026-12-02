"""Record software, source and sampling provenance for the dataset."""

from __future__ import annotations

import hashlib
from importlib.metadata import distribution, version
import inspect
import json
from pathlib import Path
import sys

from core.config import TaraConfig
from input_output.leapr.core import LeaprFile

from . import RunSettings, __version__
from .sampling import origin_settings


def _generator_sha256() -> str:
    """Fingerprint all Python source files of the standalone generator.

    Returns
    -------
    str
        SHA-256 of a deterministic JSON manifest of relative source paths and
        file hashes. The manifest covers the entry point, parameter files and its modules.
    """
    root = Path(__file__).resolve().parents[1]
    paths = [
        root / "create_dataset.py",
        root / "dataset_parameters.py",
        root / "sampling_parameters.py",
        *sorted((root / "dataset_generation").glob("*.py")),
    ]
    hashes = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    manifest = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(manifest).hexdigest()


def _tara_installation() -> dict:
    """Record installed distribution and a fingerprint of imported Python sources.

    Returns
    -------
    dict
        Distribution version, VCS metadata (if present), and source hashes.
        A source fingerprint identifies code, not an inferred Git revision.
    """
    installed = distribution("tara")
    direct_url = installed.read_text("direct_url.json")
    vcs = json.loads(direct_url).get("vcs_info", {}) if direct_url else {}
    roots = {
        "core": Path(inspect.getfile(TaraConfig)).resolve().parent,
        "input_output": Path(inspect.getfile(LeaprFile)).resolve().parents[1],
    }
    hashes = {
        f"{name}/{path.relative_to(root).as_posix()}": hashlib.sha256(path.read_bytes()).hexdigest()
        for name, root in roots.items()
        for path in sorted(root.rglob("*.py"))
    }
    if not hashes:
        raise RuntimeError("Cannot fingerprint the imported TARA Python sources.")
    manifest = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return {
        "tara_version": installed.version,
        "tara_commit": vcs.get("commit_id"),
        "tara_requested_revision": vcs.get("requested_revision"),
        "tara_python_source_sha256": hashlib.sha256(manifest).hexdigest(),
        "tara_python_source_hashes": hashes,
        "generator_sha256": _generator_sha256(),
        "generator_version": __version__,
    }


def metadata(
    settings: RunSettings,
    material: str,
    source_path: Path,
    source_bytes: bytes,
    reference_temperature_k: float | None,
    selected_temperature_k: float | None,
) -> dict:
    """Build provenance for one reference and sampling design.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.
    material : str
        Name of the selected material directory.
    source_path : pathlib.Path
        Original material template path.
    source_bytes : bytes
        Original input contents used only for the provenance digest.
    reference_temperature_k : float or None
        Reference LEAPR block temperature, when applicable.

    selected_temperature_k : float or None
        Physical LEAPR evaluation temperature, if applicable.

    Returns
    -------
    dict
        Versioned provenance stored as JSON in the file.
    """
    return {
        "material": material,
        "nuclear_data_library": settings.nuclear_data_library,
        "state": settings.material_state,
        "reference_format": settings.reference_format,
        "temperature_k": settings.temperature_k,
        "reference_vdos_temperature_k": reference_temperature_k,
        "selected_leapr_temperature_k": selected_temperature_k,
        "atom_label": settings.atom_label,
        "secondary_label": settings.secondary_label,
        "source_filename": source_path.name,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        **_tara_installation(),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "numba", "pandas", "tables")},
        "python_version": sys.version.split()[0],
        "domain_splitting_strategy": settings.domain_splitting_strategy,
        "reference_partition_method": settings.grid_partition_method,
        "freeze_origin_settings": origin_settings(settings),
        "random_seed": settings.random_seed,
        "n_samples": settings.n_samples,
        "amplitude_method": settings.amplitude_method,
        "spatial_method": settings.spatial_method,
        "auto_normalize_reference": settings.auto_normalize or (
            settings.engine == "njoy" and settings.material_state == "liquid"
        ),
        "batch_size": settings.batch_size,
        "max_case_matrix_mib": settings.max_case_matrix_mib,
        "monte_carlo_rng": "numpy_global_mt19937_seeded_per_case",
        "spectra_storage": "tara_reference_and_original_multipliers",
        "evaluation_mode": "stochastic",
    }
