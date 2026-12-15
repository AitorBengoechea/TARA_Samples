"""Standalone dataset generation modules; scientific sampling remains in TARA."""

from __future__ import annotations

from dataclasses import dataclass


__version__ = "0.6.1"
SCHEMA_VERSION = 6


@dataclass(frozen=True)
class RunSettings:
    """Run options supplied explicitly by dataset_generation.create_dataset.

    The entry point combines the two user-editable parameter files. Modules
    receive this snapshot instead of importing those files or copying
    their defaults.
    """

    reference_format: str
    material_state: str
    temperature_k: float | None
    reference_temperature_k: float | None
    atom_label: str
    secondary_label: str | None
    nuclear_data_library: str
    source_libraries: dict[str, str]
    max_energy_shift_mev: float
    max_amplitude_shift_pct: float
    n_samples: int
    random_seed: int
    sampling_method: str
    grid_partition_method: str
    manual_energy_ranges: list[tuple[float, float]] | None
    domain_splitting_strategy: str
    automatic_partition_prominence_pct: float
    correlation_strategy: str
    variable_coupling: str
    shared_grid_structure: bool
    freeze_origin: bool | tuple[bool, ...]
    fast_amplitude_config: bool
    amplitude_method: str
    spatial_method: str
    auto_normalize: bool
    batch_size: int
    hdf5_chunk_rows: int
    max_batch_matrix_mib: float | None

    # Optional for older callers constructing RunSettings directly.
    sampling_configuration: dict | None = None
    # Current flat-source production enables XS coverage; legacy low-level callers remain optional.
    xs_sample_count: int | None = None

    @property
    def engine(self) -> str:
        """Internal reader identifier; not an output engine selection."""
        return {"leapr": "njoy", "ncmat": "ncrystal"}[self.reference_format]
