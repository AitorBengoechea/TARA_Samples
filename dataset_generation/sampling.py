"""Construct sampling cases and generate TARA ensembles."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from core.config import TaraConfig
from core.data.input_pdos import PhononSpectra
from core.data.spectra_ensemble import SpectraEnsemble
from core.sampler.concrete_samplers import TaraSampler
from core.sampler.domain_partitioner import DomainPartitioner

from . import RunSettings


def _sampling_config(settings: RunSettings, freeze_origin: bool) -> TaraConfig:
    """Build the TARA sampling configuration from the grouped options.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.
    freeze_origin : bool
        Anchor the energy deformation at zero.

    Returns
    -------
    TaraConfig
        Base configuration for building the sampling cases.
    """
    return TaraConfig(
        max_energy_shift_mev=settings.max_energy_shift_mev,
        max_amplitude_shift_pct=settings.max_amplitude_shift_pct,
        n_samples=settings.n_samples,
        random_seed=settings.random_seed,
        sampling_method=settings.sampling_method,
        grid_partition_method=settings.grid_partition_method,
        manual_energy_ranges=settings.manual_energy_ranges,
        domain_splitting_strategy=(
            "fixed" if settings.domain_splitting_strategy == "systematic"
            else settings.domain_splitting_strategy
        ),
        automatic_partition_prominence_pct=settings.automatic_partition_prominence_pct,
        correlation_strategy=settings.correlation_strategy,
        variable_coupling=settings.variable_coupling,
        shared_grid_structure=settings.shared_grid_structure,
        freeze_origin=freeze_origin,
        fast_amplitude=settings.fast_amplitude_config,
    )


def origin_settings(settings: RunSettings) -> tuple[bool, ...]:
    """Resolve the independently selected acoustic-anchor settings.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.

    Returns
    -------
    tuple of bool
        Origin settings to apply to every selected partition.

    Raises
    ------
    ValueError
        If the selection is empty, repeated, or contains a non-boolean value.
    """
    origins = (
        settings.freeze_origin if isinstance(settings.freeze_origin, tuple)
        else (settings.freeze_origin,)
    )
    if (
        not origins
        or any(type(setting) is not bool for setting in origins)
        or len(set(origins)) != len(origins)
    ):
        raise ValueError("FREEZE_ORIGIN must be True, False, or a tuple of distinct booleans.")
    return origins


def _partition_configs(settings: RunSettings, reference: PhononSpectra, base: TaraConfig) -> list[TaraConfig]:
    """Build the full and coarser partitions using TARA's Top-K rules.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.
    reference : PhononSpectra
        Baseline spectrum used to detect and rank energy domains.
    base : TaraConfig
        Configuration for the original partition.

    Returns
    -------
    list of TaraConfig
        One configuration per systematic partition, or the base configuration
        for other strategies and explicitly defined manual ranges.
    """
    if settings.domain_splitting_strategy != "systematic" or base.grid_partition_method == "manual":
        return [base]

    partitioner = DomainPartitioner(reference, base)
    configs = [base]
    for count in range(2, partitioner.max_partitions):
        # Pass TARA's merged intervals back as fixed ranges so each case gets
        # its own sampling design and an explicit, nearly equal sample count.
        ranges = partitioner.get_top_k_partitions(count)
        configs.append(replace(
            base, grid_partition_method="manual", manual_energy_ranges=ranges,
        ))
    return configs


def sampling_cases(settings: RunSettings, reference: PhononSpectra) -> list[TaraConfig]:
    """Allocate the total sample count across partitions and origin settings.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.
    reference : PhononSpectra
        Reference shared by all cases.

    Returns
    -------
    list of TaraConfig
        Exact configurations to run, in output order.

    Raises
    ------
    ValueError
        If there are too few samples to populate all selected cases.
    """
    if settings.domain_splitting_strategy not in ("systematic", "fixed", "deterministic", "random"):
        raise ValueError("Unsupported DOMAIN_SPLITTING_STRATEGY.")
    if settings.amplitude_method not in ("fast", "precise") or settings.spatial_method not in ("diffeomorphic", "crossfade"):
        raise ValueError("Unsupported amplitude or spatial method.")
    if type(settings.hdf5_chunk_rows) is not int or settings.hdf5_chunk_rows < 1:
        raise ValueError("HDF5_CHUNK_ROWS must be a positive integer.")
    if settings.max_case_matrix_mib is not None and (
        not math.isfinite(settings.max_case_matrix_mib) or settings.max_case_matrix_mib <= 0
    ):
        raise ValueError("MAX_CASE_MATRIX_MIB must be positive or None.")
    origins = origin_settings(settings)
    partitions = _partition_configs(settings, reference, _sampling_config(settings, origins[0]))
    case_count = len(partitions) * len(origins)
    samples_per_case, remainder = divmod(settings.n_samples, case_count)
    if samples_per_case == 0:
        raise ValueError(f"N_SAMPLES must be at least {case_count} to cover all selected cases.")

    cases = []
    for partition_index, partition in enumerate(partitions):
        seed = partition.random_seed
        if partition_index:
            seed_sequence = np.random.SeedSequence([seed, partition_index])
            seed = int(seed_sequence.generate_state(1)[0])
        for freeze_origin in origins:
            # Reuse the partition seed across origin settings to isolate the
            # effect of the anchor when the cases have equal sample counts.
            count = samples_per_case + int(len(cases) < remainder)
            cases.append(replace(
                partition, n_samples=count, random_seed=seed, freeze_origin=freeze_origin,
            ))
    # Reject native deterministic runs that would truncate the requested K sweep.
    for config in cases:
        if config.domain_splitting_strategy == "deterministic":
            count = DomainPartitioner(reference, config).max_partitions
            if config.n_samples < max(1, count - 2):
                raise ValueError("Too few samples for TARA's deterministic topology blocks.")
    return cases


def _case_matrix_mib(reference: PhononSpectra, config: TaraConfig) -> float:
    """Estimate TARA's full float64 density allocation before sampling.

    Parameters
    ----------
    reference : PhononSpectra
        Reference energy grid.
    config : TaraConfig
        Case sample count and maximum spatial perturbation.

    Returns
    -------
    float
        Density matrix allocation in MiB, excluding temporary operators,
        sampling multipliers and HDF5 buffers.
    """
    grid = reference.energy_grid
    # Match the inspected sampler's extension rule, including two guard points.
    shift_ev = config.max_energy_shift_mev / 1000.0
    extra = math.ceil(shift_ev / float(np.mean(np.diff(grid)))) + 2 if shift_ev > 0 else 0
    return config.n_samples * (grid.size + extra) * np.dtype(np.float64).itemsize / 2**20


def generate_ensemble(settings: RunSettings, reference: PhononSpectra, config: TaraConfig) -> SpectraEnsemble:
    """Generate one complete stochastic design with reproducible case seeding.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.
    reference : PhononSpectra
        Shared unperturbed spectrum.
    config : TaraConfig
        Exact case configuration, including its seed.

    Returns
    -------
    SpectraEnsemble
        Complete TARA case, preserving its topology-level stratification.
    """
    matrix_mib = _case_matrix_mib(reference, config)
    if settings.max_case_matrix_mib is not None and matrix_mib > settings.max_case_matrix_mib:
        raise MemoryError(
            f"Case density allocation {matrix_mib:.1f} MiB exceeds MAX_CASE_MATRIX_MIB. "
            "Reduce N_SAMPLES or raise the limit after checking available memory."
        )
    print(f"  Estimated case density matrix: {matrix_mib:.1f} MiB (excluding work arrays)", flush=True)
    # TARA's legacy Monte Carlo uses the global NumPy stream for both
    # perturbations and random topology. Restore the caller's state afterwards.
    state = np.random.get_state()
    try:
        if config.sampling_method == "monte_carlo":
            np.random.seed(config.random_seed)
        sampler = TaraSampler(
            config=config, spectra=reference, amplitude_method=settings.amplitude_method,
            spatial_method=settings.spatial_method,
        )
        return sampler.generate_ensemble(batch_size=settings.batch_size)
    finally:
        np.random.set_state(state)


def case_role(settings: RunSettings, config: TaraConfig) -> str:
    """Return the case's partition role in the configured sampling design.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.
    config : TaraConfig
        Actual TARA case configuration.

    Returns
    -------
    str
        Full reference, Top-K, manual, or native varying topology role.
    """
    if config.domain_splitting_strategy != "fixed":
        return config.domain_splitting_strategy
    if settings.grid_partition_method == "manual":
        return "manual"
    return "top_k" if config.grid_partition_method == "manual" else "full"
