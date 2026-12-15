"""Record software, source and sampling provenance for the dataset."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from importlib.metadata import distribution, version
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from core.config import TaraConfig
from input_output.leapr.core import LeaprFile

from dataset_generation import RunSettings, __version__
from dataset_generation.sampling_engine.cases import origin_settings

# Only the existing low-level XS adapters and their executed replay/worker
# dependencies enter the generator fingerprint, not public selection, GUI,
# packaging or report workflows.
XS_ADAPTER_SOURCE_PATHS = (
    "tara_samples/dataset.py",
    "tara_samples/export/__init__.py",
    "tara_samples/export/cross_sections.py",
    "tara_samples/export/ncrystal_xs.py",
    "tara_samples/export/ncrystal_mf7.py",
    "tara_samples/export/ensemble_xs.py",
    "tara_samples/execution/__init__.py",
    "tara_samples/execution/parallel_tasks.py",
    "tara_samples/execution/performance.py",
)


def _manifest_sha256(hashes: dict) -> str:
    manifest = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(manifest).hexdigest()


def _generator_git(*args: str) -> str | None:
    """Run a Git query in the generator checkout, or return None on failure."""
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    # Do not let an inherited Git environment redirect provenance to another
    # repository (for example, when invoked from a Git hook).
    env = {key: value for key, value in os.environ.items()
           if key not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR",
                          "GIT_NAMESPACE", "GIT_INDEX_FILE")}
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            capture_output=True, text=True, check=True, timeout=5, env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _generator_commit() -> str | None:
    """Identify the Git HEAD of the generator checkout, if available.

    Returns
    -------
    str or None
        Full commit hash, or None for exported sources or unavailable Git.
        The source fingerprint separately identifies local Python changes.
    """
    return _generator_git("rev-parse", "--verify", "HEAD^{commit}") or None


def _generator_dirty() -> bool | None:
    """Identify uncommitted changes in the generator checkout.

    Returns
    -------
    bool or None
        True for staged, unstaged or non-ignored untracked changes, False
        for a clean working tree, or None when Git status is unavailable.
    """
    status = _generator_git(
        "status", "--porcelain=v1", "--untracked-files=normal", "--ignore-submodules=none",
    )
    return None if status is None else bool(status)


def _generator_sha256() -> str:
    """Fingerprint generator and co-versioned shared Python source files.

    Returns
    -------
    str
        SHA-256 of a deterministic JSON manifest of relative source paths and
        file hashes. It covers entry/settings, generator modules, shared leaf
        and inert parent, plus the reused native XS adapters, excluding unrelated utilization source.
    """
    root = Path(__file__).resolve().parents[2]
    paths = [
        *sorted((root / "dataset_generation").rglob("*.py")),
        root / "tara_samples/__init__.py",
        *sorted((root / "tara_samples/_shared").rglob("*.py")),
        *(root / name for name in XS_ADAPTER_SOURCE_PATHS),
    ]
    hashes = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    return _manifest_sha256(hashes)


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
    return {
        "tara_version": installed.version,
        "tara_commit": vcs.get("commit_id"),
        "tara_requested_revision": vcs.get("requested_revision"),
        "tara_python_source_sha256": _manifest_sha256(hashes),
        "tara_python_source_hashes": hashes,
        "generator_sha256": _generator_sha256(),
    }


def software_metadata() -> dict:
    """Collect a run-level snapshot of the software and scientific sources.

    Returns
    -------
    dict
        Software provenance shared by all materials in one generation run.
    """
    return {
        "generator_version": __version__,
        "generator_commit": _generator_commit(),
        "generator_dirty": _generator_dirty(),
        **_tara_installation(),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "numba", "pandas", "tables")},
        "python_version": sys.version.split()[0],
    }


def metadata(
    settings: RunSettings,
    material: str,
    source_path: Path,
    source_bytes: bytes,
    reference_temperature_k: float | None,
    selected_temperature_k: float | None,
    *,
    software: dict | None = None,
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
        Selected liquid sampling temperature, if applicable; None for solids.
    software : dict or None
        Shared run-level software provenance. Collect it here if not supplied.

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
        "temperature_model": "fixed_vdos" if settings.material_state == "solid" else "temperature_dependent",
        **({"temperature_k": settings.temperature_k} if settings.material_state == "liquid" else {}),
        "reference_vdos_temperature_k": reference_temperature_k,
        "selected_leapr_temperature_k": selected_temperature_k,
        "atom_label": settings.atom_label,
        "secondary_label": settings.secondary_label,
        "source_filename": source_path.name,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        **(software_metadata() if software is None else deepcopy(software)),
        **({"sampling_configuration": deepcopy(settings.sampling_configuration)}
           if settings.sampling_configuration is not None else {}),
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
        "max_batch_matrix_mib": settings.max_batch_matrix_mib,
        "monte_carlo_rng": "numpy_global_mt19937_seeded_per_case",
        "spectra_storage": "tara_reference_and_original_multipliers",
        "evaluation_mode": "stochastic",
    }
