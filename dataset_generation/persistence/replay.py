"""Reconstruct one compact stored spectrum using the public TARA replay API."""
from __future__ import annotations

import json
from dataset_generation.persistence.json_arrays import decode_json_array


def read_sample(info, sample_id: int):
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
            config = decode_json_array(group.config_json[:])
            generation = decode_json_array(group.generation_json[:])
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


_sample = read_sample
