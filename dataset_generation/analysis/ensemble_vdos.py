"""One-pass population moments of accepted, already prepared physical VDOS.

Only a private copy of the current batch and O(energy points) accumulators
are needed. No scratch spectrum files, replay, random numbers or sampling.
"""
from __future__ import annotations

import numpy as np

from tara_samples._shared.ensemble_vdos import (
    GRID_ATOL, GRID_RTOL, check_grid, population_count, validate_arrays,
)


class EnsembleVDOSAccumulator:
    """Merge equal-weight batch moments in accepted sample-ID order.

    Use a centered two-pass reduction within each batch and the parallel
    variance merge (Chan et al.). Late grid extensions imply zero density
    for all earlier samples at the new points. No padding is returned to
    the sampler or integrated as part of an individual physical spectrum.
    """

    def __init__(self, max_samples, reference_grid):
        self.max_samples = population_count(max_samples)
        check_grid(reference_grid)
        self._grid = reference_grid.copy()
        self._reference_grid = reference_grid.copy()
        self._count = 0
        self._mean = self._m2 = self._minimum = self._maximum = None
        self._failed = False

    @property
    def count(self):
        return self._count

    def _require_valid(self):
        if self._failed:
            raise RuntimeError("VDOS accumulator has failed.")

    def append(self, spectra):
        """Consume only physical (energy, density) prefixes; never mutate inputs."""
        self._require_valid()
        try:
            rows = list(spectra)
            if not rows:
                return
            m = len(rows)
            stop = self._count + m
            if stop > self.max_samples:
                raise ValueError("VDOS accumulator capacity exceeded.")
            grid = self._grid
            for energy, density in rows:
                if (energy.dtype != np.float64 or energy.ndim != 1 or len(energy) < 2
                        or density.dtype != np.float64 or density.shape != energy.shape):
                    raise ValueError("Invalid physical VDOS arrays.")
                common = min(len(grid), len(energy))
                # Exact prefixes of an already checked grid need no second
                # full validation. For nonidentical prefixes, retain the
                # existing shared-grid tolerance, never interpolate.
                if not np.array_equal(grid[:common], energy[:common]):
                    check_grid(energy)
                    if not np.allclose(grid[:common], energy[:common],
                                       rtol=GRID_RTOL, atol=GRID_ATOL):
                        raise ValueError("Accepted VDOS spectra do not share the reference energy grid.")
                if len(energy) > len(grid):
                    check_grid(energy)
                    grid = np.concatenate((grid, energy[common:]))
                    check_grid(grid)
            batch = np.zeros((m, len(grid)), dtype=np.float64)
            for i, (_, density) in enumerate(rows):
                batch[i, :len(density)] = density
            if (not np.isfinite(batch).all() or np.any(batch < 0)
                    or not np.all(np.any(batch > 0, axis=1))):
                raise ValueError("Invalid physical VDOS density.")
            with np.errstate(over="raise", invalid="raise"):
                lo, hi = batch.min(axis=0), batch.max(axis=0)
                anchor = batch[0].copy()
                batch -= anchor
                offset = batch.mean(axis=0)
                mean = anchor + offset
                batch -= offset
                m2 = np.einsum("ij,ij->j", batch, batch)
                if self._count:
                    extra = len(grid) - len(self._grid)
                    old_mean, old_m2, old_lo, old_hi = (
                        np.pad(a, (0, extra)) if extra else a for a in
                        (self._mean, self._m2, self._minimum, self._maximum))
                    delta = mean - old_mean
                    mean = old_mean + delta * (m / stop)
                    m2 = old_m2 + m2 + delta * delta * (self._count * m / stop)
                    lo, hi = np.minimum(old_lo, lo), np.maximum(old_hi, hi)
                # Constants (including zero padding) have exactly zero SD.
                # The centered merge is exact for equal values.
                if not np.isfinite(mean).all() or not np.isfinite(m2).all():
                    raise ValueError("Unrepresentable VDOS population moments.")
            self._grid, self._count = grid, stop
            self._mean, self._m2 = mean, m2
            self._minimum, self._maximum = lo, hi
        except BaseException:
            self._failed = True
            raise

    def summarize(self):
        """Return independent float64 arrays; population SD uses ddof=0."""
        self._require_valid()
        count = population_count(self._count)
        arrays = dict(energy_ev=self._grid.copy(), mean_per_ev=self._mean.copy(),
                      std_per_ev=np.sqrt(self._m2 / count),
                      min_per_ev=self._minimum.copy(), max_per_ev=self._maximum.copy())
        validate_arrays(arrays, self._reference_grid, count)
        return arrays
