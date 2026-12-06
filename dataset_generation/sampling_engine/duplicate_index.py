"""Streaming, within-material thermodynamic uniqueness index.

The index is temporary: only accepted property vectors are retained, and no
HDF5 or sampling changes are made here. A relative neighbourhood is located
with logarithmic coordinates and confirmed in the original float64 values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from dataset_generation.analysis.duplicate_descriptors import PROPERTY_NAMES, RELATIVE_TOLERANCE


_DIMENSIONS = len(PROPERTY_NAMES)
# For finite, nonzero float64, log(abs(x)) lies between -745 and 710.
# Separate signs and zero without overlapping their relative neighbourhoods.
_NEGATIVE_OFFSET = 2048.0
_ZERO_COORDINATE = 4096.0
# Conservative padding for float64 log/offset rounding; the final comparison
# uses the original values and the actual tolerance, not this padding.
_SEARCH_RADIUS = -np.log1p(-RELATIVE_TOLERANCE) + 1e-11
_BUFFER_ROWS = 128
_QUERY_ROWS = 512


def _vector(properties):
    vector = np.asarray(properties)
    if vector.shape != (_DIMENSIONS,) or np.iscomplexobj(vector):
        raise ValueError(f"Expected {_DIMENSIONS} real thermodynamic properties.")
    vector = np.asarray(vector, dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError("Thermodynamic properties must be finite.")
    return vector


def _coordinates(vector):
    result = np.full(vector.shape, _ZERO_COORDINATE, dtype=np.float64)
    nonzero = vector != 0.0
    result[nonzero] = np.log(np.abs(vector[nonzero]))
    result[vector < 0.0] += _NEGATIVE_OFFSET
    return result


def _matches(rows, vector):
    """Symmetric componentwise relative comparison; zero only matches zero.

    Compare (max(abs(a), abs(b)) - min(abs(a), abs(b))) / max(...)
    for equal signs, avoiding overflow and tolerance-product underflow.
    No absolute tolerance is imposed on properties with different units.
    """
    a, b = np.abs(rows), np.abs(vector)
    upper = np.maximum(a, b)
    lower = np.minimum(a, b)
    distance = np.zeros_like(upper)
    np.divide(upper - lower, upper, out=distance, where=upper != 0.0)
    same_sign = (np.signbit(rows) == np.signbit(vector)) | (upper == 0.0)
    return np.any(np.all(same_sign & (distance <= RELATIVE_TOLERANCE), axis=1))


@dataclass
class _Block:
    values: np.ndarray
    tree: cKDTree


class ThermodynamicDuplicateIndex:
    """Keep the first accepted vector; reject subsequent relative matches.

    Create one instance per material and insert the reference first. Insert
    candidates in deterministic sample order; rejected vectors are never
    indexed. The tolerance relation is symmetric but not transitive.

    A small mutable buffer plus immutable, exponentially sized k-d tree
    blocks avoids rebuilding a full tree on every insertion. Searches use
    all ten properties. Storage is linear in accepted samples; query cost
    is data-dependent (k-d trees have no worst-case sublinear guarantee).
    This index is not thread-safe: consume streaming batches in order.
    """

    def __init__(self):
        self._values = np.empty((_BUFFER_ROWS, _DIMENSIONS), dtype=np.float64)
        self._keys = np.empty_like(self._values)
        self._used = 0
        self._size = 0
        self._blocks: list[_Block | None] = []

    def __len__(self):
        return self._size

    def add_if_unique(self, properties) -> bool:
        """Insert a finite property vector if no accepted vector matches it."""
        vector = _vector(properties)
        key = _coordinates(vector)
        if self._used:
            nearby = np.all(np.abs(self._keys[:self._used] - key) <= _SEARCH_RADIUS, axis=1)
            if np.any(nearby) and _matches(self._values[:self._used][nearby], vector):
                return False
        for block in self._blocks:
            if block is None:
                continue
            candidates = block.tree.query_ball_point(key, _SEARCH_RADIUS, p=np.inf, eps=0.0)
            if candidates and _matches(block.values[candidates], vector):
                return False
        self._values[self._used] = vector
        self._keys[self._used] = key
        self._used += 1
        self._size += 1
        if self._used == _BUFFER_ROWS:
            self._flush()
        return True

    def add_batch_if_unique(self, properties) -> np.ndarray:
        """Return acceptance mask in input order with scalar semantics.

        Query immutable blocks in batches, then compare against the existing
        buffer and earlier accepted rows in each chunk. Rejected rows never
        reject other rows: relative equality is not transitive. Validate the
        entire input before changing the index.
        """
        rows = np.asarray(properties)
        if rows.ndim != 2 or rows.shape[1] != _DIMENSIONS or np.iscomplexobj(rows):
            raise ValueError(f"Expected a matrix of {_DIMENSIONS} real thermodynamic properties.")
        rows = np.asarray(rows, dtype=np.float64)
        if not np.isfinite(rows).all():
            raise ValueError("Thermodynamic properties must be finite.")
        accepted = np.empty(len(rows), dtype=bool)
        for start in range(0, len(rows), _QUERY_ROWS):
            stop = min(start + _QUERY_ROWS, len(rows))
            values = rows[start:stop]
            keys = _coordinates(values)
            mask = self._query_chunk(values, keys)
            accepted[start:stop] = mask
            self._append_rows(values[mask], keys[mask])
        return accepted

    def _query_chunk(self, values, keys):
        mask = np.ones(len(values), dtype=bool)
        for block in self._blocks:
            if block is None:
                continue
            active = np.flatnonzero(mask)
            if not len(active):
                return mask
            neighbours = block.tree.query_ball_point(
                keys[active], _SEARCH_RADIUS, p=np.inf, eps=0.0, return_sorted=False)
            for i, candidates in zip(active, neighbours):
                if candidates and _matches(block.values[candidates], values[i]):
                    mask[i] = False
        # Query the remaining rows together with the previously accepted
        # buffer. A local neighbour only counts if it was accepted earlier.
        active = np.flatnonzero(mask)
        if not len(active):
            return mask
        used = self._used
        local_values = np.concatenate((self._values[:used], values[active]), axis=0)
        local_keys = np.concatenate((self._keys[:used], keys[active]), axis=0)
        tree = cKDTree(local_keys)
        neighbours = tree.query_ball_point(local_keys[used:], _SEARCH_RADIUS,
                                          p=np.inf, eps=0.0, return_sorted=False)
        for j, (i, candidates) in enumerate(zip(active, neighbours)):
            if len(candidates) <= 1:  # only the row itself
                continue
            previous = [k for k in candidates if k < used or
                        (k < used + j and mask[active[k - used]])]
            if previous and _matches(local_values[previous], values[i]):
                mask[i] = False
        return mask

    def _append_rows(self, values, keys):
        start = 0
        while start < len(values):
            count = min(_BUFFER_ROWS - self._used, len(values) - start)
            stop = self._used + count
            self._values[self._used:stop] = values[start:start + count]
            self._keys[self._used:stop] = keys[start:start + count]
            self._used = stop
            self._size += count
            start += count
            if self._used == _BUFFER_ROWS:
                self._flush()

    def _flush(self):
        # Merge equal-sized blocks as in a binary counter. The tree owns
        # the contiguous coordinates; do not mutate them after construction.
        values = self._values.copy()
        keys = self._keys.copy()
        level = 0
        while level < len(self._blocks) and self._blocks[level] is not None:
            block = self._blocks[level]
            values = np.concatenate((block.values, values), axis=0)
            keys = np.concatenate((block.tree.data, keys), axis=0)
            self._blocks[level] = None
            level += 1
        block = _Block(values, cKDTree(keys))
        if level == len(self._blocks):
            self._blocks.append(block)
        else:
            self._blocks[level] = block
        self._used = 0
