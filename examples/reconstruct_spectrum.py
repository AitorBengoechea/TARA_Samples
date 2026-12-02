"""Reconstruct one compact dataset spectrum using public TARA interfaces."""

import argparse
import json
from pathlib import Path

import numpy as np
import tables


def replay(path: Path, sample_id: int):
    """Return the physical energy and density arrays for one sample ID.

    Parameters
    ----------
    path : pathlib.Path
        Schema-6 material HDF5 file.
    sample_id : int
        Zero for the reference, or a positive stochastic sample ID.

    Returns
    -------
    tuple of numpy.ndarray
        Energy in eV and density in inverse eV.
    """
    with tables.open_file(path, mode="r") as data:
        if data.root._v_attrs.schema_version != 6:
            raise ValueError("Expected HDF5 schema 6.")
        reference = data.root.reference
        if sample_id == 0:
            return reference.energy_ev[:], reference.density_per_ev[:]
        if sample_id < 0:
            raise ValueError("Sample ID must be nonnegative.")
        from core.config import TaraConfig
        from core.data.input_pdos import PhononSpectra
        from core.sampler.concrete_samplers import TaraSampler

        for row in data.root.case_index:
            if not int(row["first_sample_id"]) <= sample_id < int(row["stop_sample_id"]):
                continue
            case = data.get_node("/samples", f"case_{int(row['case_id']):06d}")
            config = json.loads(case.config_json[:].tobytes())
            generation = json.loads(case.generation_json[:].tobytes())
            for block in case._v_groups.values():
                first, stop = int(block._v_attrs.first_sample_id), int(block._v_attrs.stop_sample_id)
                if not first <= sample_id < stop:
                    continue
                offset = sample_id - first
                if int(block.sample_id[offset]) != sample_id:
                    raise ValueError("Sample ID mismatch.")
                metadata = json.loads(data.root._v_attrs.metadata_json)
                restored = PhononSpectra.from_standardized(
                    reference.energy_ev[:], reference.density_per_ev[:],
                    original_starts_at_zero=reference._v_attrs.original_starts_at_zero,
                    normalized=metadata["auto_normalize_reference"],
                )
                sampler = TaraSampler(
                    config=TaraConfig(**config), spectra=restored,
                    amplitude_method=generation["amplitude_method"],
                    spatial_method=generation["spatial_method"],
                )
                amplitude = (block.amplitude_multipliers[offset]
                             if "amplitude_multipliers" in block._v_children else None)
                spectrum = sampler.reconstruct_sample(
                    boundaries=block.boundaries_ev[:],
                    spatial_multipliers=block.spatial_multipliers[offset],
                    amplitude_multipliers=amplitude,
                    mode=case._v_attrs.evaluation_mode,
                )
                return spectrum.energy_grid, spectrum.density_values
        raise ValueError(f"Sample ID {sample_id} not found.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material_file", type=Path)
    parser.add_argument("sample_id", type=int)
    args = parser.parse_args()
    energy, density = replay(args.material_file, args.sample_id)
    print(f"Sample {args.sample_id}: {len(energy)} physical points")
    print(f"Energy range: {energy[0]:.8g} to {energy[-1]:.8g} eV")
    print(f"Density integral: {np.trapezoid(density, energy):.12g}")


if __name__ == "__main__":
    main()
