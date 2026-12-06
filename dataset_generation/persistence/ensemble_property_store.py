"""Temporary column-major storage of accepted physical thermodynamic values.

Rows are appended in accepted sample-ID order by the caller. No selection,
thermodynamic calculation, statistical aggregation or HDF5 I/O occurs here.
"""
from __future__ import annotations

import errno
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np


def _positive_integer(value, name):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value < 1):
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _allocate_file(fd, size):
    """Reserve backing storage before mmap writes (avoid sparse-file SIGBUS).

    Linux/WSL normally supports fallocate. On filesystems that do not,
    explicitly write bounded chunks instead of creating a sparse file.
    """
    allocate = getattr(os, "posix_fallocate", None)
    if allocate is not None:
        try:
            allocate(fd, 0, size)
            return
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
    os.lseek(fd, 0, os.SEEK_SET)
    zeros = bytes(min(size, 1024 * 1024))
    remaining = size
    while remaining:
        written = os.write(fd, memoryview(zeros)[:min(remaining, len(zeros))])
        if written <= 0:
            raise OSError(errno.EIO, "Could not reserve temporary property storage.")
        remaining -= written
    os.fsync(fd)


class EnsemblePropertyStore:
    """Single-use context manager for a temporary float64 property matrix.

    The staging directory must already exist. Only populated rows are
    exposed, through read-only borrowed views. Consume and release views
    before leaving the context. On POSIX, outstanding views keep the
    unlinked file's storage alive until those views are released. We do
    not forcibly close NumPy's private mmap while views may still exist.
    This store is not a persistent dataset and is not crash-recoverable.
    """

    def __init__(self, max_samples, n_properties, directory):
        self.max_samples = _positive_integer(max_samples, "max_samples")
        self.n_properties = _positive_integer(n_properties, "n_properties")
        self.directory = Path(directory)
        self.capacity_bytes = math.prod((self.max_samples, self.n_properties, 8))
        if self.capacity_bytes > np.iinfo(np.intp).max:
            raise ValueError("Temporary property matrix exceeds addressable size.")
        self._matrix = None
        self._path = None
        self._count = 0
        self._entered = False

    @property
    def count(self):
        return self._count

    @property
    def values(self):
        """Read-only borrowed view of the populated rows, in sample order."""
        matrix = self._require_open()
        view = np.asarray(matrix[:self._count, :]).view()
        view.setflags(write=False)
        return view

    def _require_open(self):
        if self._matrix is None:
            raise RuntimeError("Temporary property store is not open.")
        return self._matrix

    def __enter__(self):
        if self._entered:
            raise RuntimeError("Temporary property store is single-use.")
        self._entered = True
        available = shutil.disk_usage(self.directory).free
        if self.capacity_bytes > available:
            raise OSError(errno.ENOSPC,
                          f"Temporary property store needs {self.capacity_bytes} bytes; "
                          f"only {available} bytes available.", str(self.directory))
        fd, name = tempfile.mkstemp(prefix="ensemble_properties_", suffix=".bin",
                                    dir=self.directory)
        self._path = Path(name)
        try:
            try:
                _allocate_file(fd, self.capacity_bytes)
            finally:
                os.close(fd)
            self._matrix = np.memmap(self._path, dtype=np.float64, mode="r+",
                                     shape=(self.max_samples, self.n_properties),
                                     order="F")
        except BaseException as exc:
            self.close()
            if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
                raise OSError(exc.errno,
                              f"Cannot reserve {self.capacity_bytes} bytes for temporary "
                              "ensemble property storage.", str(self.directory)) from exc
            raise
        return self

    def append(self, batch_properties):
        """Append a batch atomically with respect to the populated row count."""
        matrix = self._require_open()
        batch = np.asarray(batch_properties)
        if batch.ndim != 2 or batch.shape[1] != self.n_properties:
            raise ValueError("Batch properties must match the property matrix columns.")
        if batch.dtype.kind not in "fiu":
            raise ValueError("Batch properties must be real numeric values.")
        stop = self._count + batch.shape[0]
        if stop > self.max_samples:
            raise ValueError("Temporary property store capacity exceeded.")
        with np.errstate(over="ignore", invalid="ignore"):
            batch = np.asarray(batch, dtype=np.float64)
        if not np.isfinite(batch).all():
            raise ValueError("Batch properties must be finite float64 values.")
        matrix[self._count:stop, :] = batch
        self._count = stop

    def close(self):
        """Release the owned mapping and remove its temporary pathname."""
        self._matrix = None
        if self._path is not None:
            self._path.unlink(missing_ok=True)
            self._path = None

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
