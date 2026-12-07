"""Schema-6 replay primitives on caller-owned, already open HDF5 nodes.

Callers own file lifetime, ID/topology checks, JSON decoding policy and
reference-flag validation. TARA owns spectrum restoration and reconstruction.
No sampling, normalization, sorting, persistent state or whole-file scans.
"""


def restore_reference(source, *, original_starts_at_zero, normalized):
    """Restore the stored standardized arrays; TARA owns the returned copies."""
    from core.data.input_pdos import PhononSpectra

    return PhononSpectra.from_standardized(
        source.energy_ev.read(), source.density_per_ev.read(),
        original_starts_at_zero=original_starts_at_zero, normalized=normalized,
    )


def restore_sampler(reference, config, generation):
    """Restore one sampler from decoded settings without drawing new samples."""
    from core.config import TaraConfig
    from core.sampler.concrete_samplers import TaraSampler

    return TaraSampler(
        config=TaraConfig(**config), spectra=reference,
        amplitude_method=generation["amplitude_method"],
        spatial_method=generation["spatial_method"],
    )


def read_multipliers(block, rows, amplitude):
    """Read only the requested row/slice; leave coupled amplitude state absent.

    The caller supplies the optional amplitude node and the checked row or
    slice. PyTables returns arrays independently of the open file handle.
    """
    return (block.spatial_multipliers[rows],
            None if amplitude is None else amplitude[rows])
