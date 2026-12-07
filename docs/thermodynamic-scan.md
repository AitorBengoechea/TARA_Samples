# Qualify the on-demand thermodynamic scan

Run the headless scan from the repository root with the pinned TARA runtime
and the published graphite development dataset at `materials/graphite.h5`.
Use the managed Python interpreter locally or an equivalent active scientific
environment on an allocated compute node. A single scheduler task can
allocate multiple CPUs for the Python worker pool.

```bash
.tara-local/venv/bin/python -m tara_samples.selection.thermodynamic_scan graphite 293.6 10000 \
  --batch-size 512 --n-jobs -1 --profile output/scan-profile.json
```

Create the profile's parent directory before the run and use a new filename.
Omit `--profile` for unprofiled wall time. Use `--n-jobs 1` for the one-worker
reference. `--first-id` changes the first candidate; the positional count
specifies the number of consecutive candidates to evaluate. The default
qualification features are `cv`, `teff`, `entropy`, and `zero_point_energy`.
Native `cv` is a dimensionless VDOS-weighted integral. For unit-normalized
VDOS it expresses heat capacity per mode in units of Boltzmann's constant.
Use `--properties` to choose TARA columns and supply a physical atomic mass with
`--mass-amu` when requesting `msd`.

The CLI consumes all feature batches and reports throughput. Python callers
can use `with contextlib.closing(scan.batches()) as batches` to consume ordered
arrays of candidate IDs and features and release the pool on early exit. A
worker holds one active spectrum batch, and each submitted batch occupies a slot
until its ordered result is emitted. Only the feature rows and IDs reach the
consumer.

The opt-in native regression checks matching stored IDs across a graphite
topology boundary, with different batch sizes and worker counts at two
temperatures.

```bash
TARA_SAMPLES_NATIVE_THERMO=1 python -m unittest discover -s tests/samples_tests -t . \
  -p test_thermodynamic_scan.py -v
```

Benchmark progressively at 10,000, 100,000, and one million candidates. Compare
batch sizes and worker counts on a smaller scan before running the full ensemble.
Repeat with identical inputs and record whether the Numba compilation cache was
warm. The scan timings include process startup and teardown, and exclude command
startup and input planning. Worker stage measurements overlap. The profile's
sampled process-tree RSS can count shared pages more than once.
