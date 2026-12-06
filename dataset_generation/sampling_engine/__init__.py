"""Sampling engine components."""

import math
from numbers import Real

from dataset_generation import RunSettings


def validate_sampling_operations(settings: RunSettings) -> None:
    """Check generator sampling options that require no native imports.

    Parameters
    ----------
    settings : RunSettings
        Effective sampling and storage settings.

    Raises
    ------
    ValueError
        If an operator, storage chunk, or allocation limit is invalid.
    """
    if settings.domain_splitting_strategy not in ("systematic", "fixed", "deterministic", "random"):
        raise ValueError("Unsupported DOMAIN_SPLITTING_STRATEGY.")
    if (settings.amplitude_method not in ("fast", "precise")
            or settings.spatial_method not in ("diffeomorphic", "crossfade")):
        raise ValueError("Unsupported amplitude or spatial method.")
    if type(settings.hdf5_chunk_rows) is not int or settings.hdf5_chunk_rows < 1:
        raise ValueError("HDF5_CHUNK_ROWS must be a positive integer.")
    limit = settings.max_batch_matrix_mib
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, Real)
                              or not math.isfinite(limit) or limit <= 0):
        raise ValueError("MAX_BATCH_MATRIX_MIB must be a finite positive number or None.")
