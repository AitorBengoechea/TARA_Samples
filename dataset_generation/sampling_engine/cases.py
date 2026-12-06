"""Construct sampling cases and generate TARA ensembles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import math

import numpy as np

from core.config import TaraConfig, TaraConfigError
from core.data.input_pdos import PhononSpectra
from core.data.spectra_batch import SpectrumBatch
from core.data.spectra_ensemble import EnsembleGeneration, SamplingBlock
from core.sampler.concrete_samplers import TaraSampler
from core.sampler.domain_partitioner import DomainPartitioner

from dataset_generation import RunSettings
from dataset_generation.sampling_engine import validate_sampling_operations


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

    Raises
    ------
    ValueError
        If TARA rejects the effective sampling configuration.
    """
    try:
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
    except TaraConfigError as error:
        raise ValueError(f"Invalid TARA sampling configuration: {error}") from error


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


def _partition_configs(
    settings: RunSettings, reference: PhononSpectra, base: TaraConfig,
) -> list[tuple[TaraConfig, int]]:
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
    list of (TaraConfig, int)
        Configurations with relative allocation weights. Only the systematic
        independent-domain sweep has different known dimensions per case.
    """
    if settings.domain_splitting_strategy != "systematic" or base.grid_partition_method == "manual":
        return [(base, 1)]

    partitioner = DomainPartitioner(reference, base)
    independent = base.correlation_strategy == "independent"
    configs = [(base, partitioner.max_partitions if independent else 1)]
    for count in range(2, partitioner.max_partitions):
        # Pass TARA's merged intervals back as fixed ranges so each case gets
        # its own sampling design and a weight proportional to its dimension.
        ranges = partitioner.get_top_k_partitions(count)
        configs.append((replace(
            base, grid_partition_method="manual", manual_energy_ranges=ranges,
        ), len(ranges) if independent else 1))
    return configs


def _allocate_samples(total: int, weights: list[int]) -> list[int]:
    """Allocate integer counts by largest remainder, with at least one per case.

    Half of the budget is shared equally across cases; the other half is
    proportional to their weights (independent sampling dimensions). In the
    systematic sweep the number of variables per domain is constant, so its
    common factor cancels. Equal weights retain equal allocation. Ties follow
    case order. Integer arithmetic avoids rounding errors for large budgets.
    """
    case_count = len(weights)
    if not case_count or any(weight <= 0 for weight in weights):
        raise ValueError("Allocation requires at least one case and positive weights.")
    if total < case_count:
        raise ValueError(f"N_SAMPLES must be at least {case_count} to cover all selected cases.")
    # Ideal fraction = 1/(2*C) + w_i/(2*sum(w)). Compute both terms
    # together, avoiding separate rounding of the two half-budgets.
    weight_sum = sum(int(weight) for weight in weights)
    denominator = 2 * case_count * weight_sum
    numerators = [int(total) * (weight_sum + case_count * int(weight)) for weight in weights]
    counts = [numerator // denominator for numerator in numerators]
    order = sorted(range(len(weights)), key=lambda i: -(numerators[i] % denominator))
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    # For very small budgets, rounding may leave a case empty. Transfer one
    # sample from the eligible case furthest above its ideal allocation.
    for i in range(len(counts)):
        if counts[i] == 0:
            donor = max((j for j in range(len(counts)) if counts[j] > 1),
                        key=lambda j: counts[j] * denominator - numerators[j])
            counts[donor] -= 1
            counts[i] = 1
    return counts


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
    validate_sampling_operations(settings)
    origins = origin_settings(settings)
    partitions = _partition_configs(settings, reference, _sampling_config(settings, origins[0]))
    counts = _allocate_samples(settings.n_samples,
                               [weight for _, weight in partitions for _ in origins])

    cases = []
    for partition_index, (partition, _) in enumerate(partitions):
        seed = partition.random_seed
        if partition_index:
            seed_sequence = np.random.SeedSequence([seed, partition_index])
            seed = int(seed_sequence.generate_state(1)[0])
        for freeze_origin in origins:
            # Reuse the partition seed across origin settings to isolate the
            # effect of the anchor when the cases have equal sample counts.
            count = counts[len(cases)]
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


def _batch_matrix_mib(reference: PhononSpectra, config: TaraConfig, batch_size: int) -> float:
    """Estimate one streamed float64 density matrix before sampling.

    Parameters
    ----------
    reference : PhononSpectra
        Reference energy grid.
    config : TaraConfig
        Case sample count and maximum spatial perturbation.
    batch_size : int
        Maximum number of numerical rows evaluated together.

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
    return min(config.n_samples, batch_size) * (grid.size + extra) * np.dtype(np.float64).itemsize / 2**20


def check_batch_matrix_limit(settings: RunSettings, reference: PhononSpectra, config: TaraConfig) -> float:
    """Check the density-matrix allocation guard without sampling a case.

    Parameters
    ----------
    settings : RunSettings
        Effective batch size and allocation limit.
    reference : PhononSpectra
        Reference energy grid for the case.
    config : TaraConfig
        Case sample count and maximum energy perturbation.

    Returns
    -------
    float
        Estimated density-matrix size in MiB.

    Raises
    ------
    MemoryError
        If the estimated matrix exceeds the configured limit.
    """
    matrix_mib = _batch_matrix_mib(reference, config, settings.batch_size)
    if settings.max_batch_matrix_mib is not None and matrix_mib > settings.max_batch_matrix_mib:
        raise MemoryError(
            f"Batch density allocation {matrix_mib:.1f} MiB exceeds MAX_BATCH_MATRIX_MIB. "
            "Reduce BATCH_SIZE or raise the limit after checking available memory."
        )
    return matrix_mib


def stream_ensemble(
    settings: RunSettings, reference: PhononSpectra, config: TaraConfig,
    on_batch: Callable[[SamplingBlock, int, SpectrumBatch], None],
) -> EnsembleGeneration:
    """Stream one complete stochastic design with reproducible case seeding.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.
    reference : PhononSpectra
        Shared unperturbed spectrum.
    config : TaraConfig
        Exact case configuration, including its seed.
    on_batch : callable
        Synchronous consumer of the topology block, case-local start index
        and evaluated spectrum batch.

    Returns
    -------
    EnsembleGeneration
        TARA generation record after all batches are delivered.
    """
    matrix_mib = check_batch_matrix_limit(settings, reference, config)
    print(f"  Estimated batch density matrix: {matrix_mib:.1f} MiB (excluding work arrays)", flush=True)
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
        return sampler.stream_ensemble(batch_size=settings.batch_size, on_batch=on_batch)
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
