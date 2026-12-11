"""Synthetic benchmark of the actual GEN-03a.2 incremental implementation.

Run from the repository root with ``python -m tests.generator_tests.benchmark_ensemble_vdos N``.
Each invocation handles one population, so peak RSS is process-local. No TARA
physics or real graphite data are used. No spectral scratch storage is used.
"""
import argparse
import json
from pathlib import Path
import resource
import tempfile
from time import perf_counter

import numpy as np
import tables

from dataset_generation.analysis.ensemble_vdos import EnsembleVDOSAccumulator
from dataset_generation.persistence.ensemble_vdos import write_ensemble_vdos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=int)
    args = parser.parse_args()
    n = args.samples
    if n < 1:
        parser.error("samples must be positive")
    p, batch = 2201, 256
    x = np.linspace(0., .2, p)
    base = x*x * (1.1 + np.cos(100*x)**2)
    rng = np.random.default_rng(20261211)
    append = preparation = 0.
    with tempfile.TemporaryDirectory(prefix="vdos_benchmark_", dir=Path.cwd()) as temp:
        root = Path(temp)
        accumulator = EnsembleVDOSAccumulator(n, x)
        for start in range(0, n, batch):
            t = perf_counter()
            m = min(batch, n - start)
            lengths = rng.integers(p*9//10, p+1, size=m)
            a = base * rng.uniform(.7, 1.3, size=(m, p))
            a[np.arange(p)[None, :] >= lengths[:, None] - 1] = 0.
            a /= np.trapezoid(a, x, axis=1)[:, None]
            rows = [(x[:k], y[:k]) for y, k in zip(a, lengths)]
            preparation += perf_counter() - t
            t = perf_counter()
            accumulator.append(rows)
            append += perf_counter() - t
        if list(root.iterdir()):
            raise RuntimeError("Unexpected temporary spectral storage")
        disk = 0
        t = perf_counter()
        stats = accumulator.summarize()
        aggregate = perf_counter() - t
        ref = base / np.trapezoid(base, x)
        t = perf_counter()
        with tables.open_file(root / "test.h5", "w") as h:
            h.root._v_attrs.dataset_id = "synthetic"
            g = h.create_group("/", "reference")
            g._v_attrs.sample_id = 0
            h.create_array(g, "energy_ev", x)
            h.create_array(g, "density_per_ev", ref)
            write_ensemble_vdos(h, stats, accepted_samples=n)
        write = perf_counter() - t
        # Linux/WSL convention (KiB). This diagnostic is not used by production.
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        if list(root.glob("ensemble_vdos_*")):
            raise RuntimeError("Temporary VDOS storage was not removed")
    print(json.dumps(dict(samples=n, points=p, batch=batch, append_s=append,
                          aggregation_s=aggregate, h5_write_s=write,
                          added_s=append+aggregate+write, scratch_bytes=disk,
                          peak_rss_mib=peak, stat_array_bytes=sum(a.nbytes for a in stats.values()),
                          input_preparation_s=preparation)), flush=True)


if __name__ == "__main__":
    main()
