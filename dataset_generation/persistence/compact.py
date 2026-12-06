"""Schema-6 compact reference and multiplier serialization."""
from __future__ import annotations

import numpy as np
import tables

from core.data.input_pdos import PhononSpectra
from core.data.spectra_ensemble import SamplingBlock
from dataset_generation import RunSettings
from dataset_generation.persistence.json_arrays import write_json_array as _write_json


def write_reference(dataset: tables.File, reference: PhononSpectra) -> None:
    """Save the unperturbed spectrum separately from the stochastic rows.

    Parameters
    ----------
    dataset : tables.File
        Writable HDF5 file.
    reference : PhononSpectra
        Source spectrum used to generate the ensemble.
    """
    reference_group = dataset.create_group("/", "reference")
    dataset.create_array(reference_group, "energy_ev", reference.energy_grid)
    dataset.create_array(reference_group, "density_per_ev", reference.density_values)
    reference_group._v_attrs.sample_id = 0
    reference_group._v_attrs.original_starts_at_zero = reference.original_starts_at_zero


def write_perturbation_block(
    settings: RunSettings, dataset: tables.File, group: tables.Group,
    block: SamplingBlock, number: int, first_id: int, coupled: bool,
    accepted_rows: np.ndarray,
) -> None:
    """Compress only accepted multiplier rows; keep schema-6 stored IDs dense."""
    filters = tables.Filters(complevel=4, complib="zlib", shuffle=True, fletcher32=True)
    count = len(accepted_rows)
    node = dataset.create_group(group, f"block_{number:06d}")
    dataset.create_array(node, "sample_id", np.arange(first_id, first_id + count, dtype=np.int64))
    dataset.create_array(node, "boundaries_ev", block.boundaries)
    node._v_attrs.n_domains = len(block.boundaries)
    node._v_attrs.first_sample_id = first_id
    node._v_attrs.stop_sample_id = first_id + count
    for name, values in (("spatial_multipliers", block.spatial_multipliers),
                         ("amplitude_multipliers", block.amplitude_multipliers)):
        if values is None:
            if name != "amplitude_multipliers" or not coupled:
                raise ValueError(f"Missing {name} in sampling block.")
            continue
        if name == "amplitude_multipliers" and coupled:
            raise ValueError("Unexpected separate amplitude multipliers in coupled sampling block.")
        if (values.dtype != np.float64 or values.ndim != 2
                or values.shape[0] != block.end_index - block.start_index
                or values.shape[1] not in (1, len(block.boundaries))):
            raise ValueError(f"Unexpected compact array layout for {name}.")
        chunk = min(settings.hdf5_chunk_rows, count)
        array = dataset.create_carray(
            node, name, tables.Float64Atom(), (count, values.shape[1]), filters=filters,
            chunkshape=(chunk, values.shape[1]),
        )
        for start in range(0, count, chunk):
            stop = min(start + chunk, count)
            array[start:stop] = values[accepted_rows[start:stop]]


_write_reference = write_reference
_write_perturbation_block = write_perturbation_block
