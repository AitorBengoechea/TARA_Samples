# Ensemble selection and thermodynamic replay

[← Utilization](../utilization.md)

## Statistical selection

The headless selector calculates the four graphite qualification features with
TARA at the requested temperature. It uses a seeded calibration sample to
estimate the statistical core with a k-distance elbow and whitened PCA, then
fits a One-Class SVM on the core. It classifies the complete candidate
population in bounded batches. Individual properties have no user-specified
limits in this policy.

Calibration uses every candidate for ensembles of up to 20,000. Larger
ensembles use a seeded calibration sample of 20,000 and score every candidate.
The diagnostic command can use a smaller calibration for comparison. Neighbor
queries run in fixed-size row batches and retain only the kth-neighbor
distance for each query. The calibration size affects the inferred inlier
region on larger ensembles.

MiniBatch K-Means fits the inliers in standardized feature coordinates.
The selection seed controls the calibration and clustering for a fixed dataset and runtime.
Centroids are assigned to distinct samples. When centers compete for a sample,
later centers get the nearest unused sample. Equal distances favor the
smaller stored ID. The selector returns the IDs in ascending order for the
exporter. A population with identical feature rows has no statistical
distinction between its candidates and uses the smallest IDs for ties.
If fewer samples qualify than requested, the selector reports the shortage.

These are population-based representativeness criteria, not user-defined physical bounds or experimentally qualified uncertainties. The local GUI and export CLI use this policy. The hosted pilot uses seeded random selection instead.

## Run the selection diagnostic

The positional counts specify stored candidates and representative samples, respectively. Use a candidate count no greater than the actual manifest count. The current graphite development dataset contains 5,000 stochastic spectra.

```bash
.tara-local/venv/bin/python -m tara_samples.selection.statistical_selection \
  graphite 293.6 5000 10 --seed 42 --n-jobs -1 --batch-size 512
```

`--calibration-size` changes the calibration population and may change selected IDs. `--profile` writes a new diagnostic JSON file. Full million-candidate qualification requires the corresponding accepted dataset and separate native evidence. See [validation](validation.md).

## On-demand thermodynamic scan

Run the headless scan from the repository root with the verified TARA runtime
and the published graphite development dataset at `materials/graphite.h5`.
Use the managed Python interpreter locally or an equivalent active scientific
environment on an allocated compute node. A single scheduler task can
allocate multiple CPUs for the Python worker pool.

```bash
mkdir -p output
.tara-local/venv/bin/python -m tara_samples.selection.thermodynamic_scan graphite 293.6 5000 \
  --batch-size 512 --n-jobs -1 --profile output/scan-profile.json
```

Create the profile's parent directory before the run and use a new filename.
Omit `--profile` for unprofiled wall time. Use `--n-jobs 1` for the one-worker
reference. Explicit positive worker requests retain one Numba thread per process.
Automatic scanning (`--n-jobs -1`) uses TARA's reserved CPU allocation: up to
20 actual topology-aware batches use one process with at most five active
Numba threads; larger scans use up to four processes and two Numba threads
per process. With fewer allocated CPUs, the process count and thread limit
are reduced so their product does not exceed TARA's automatic CPU budget.
The planned Numba limit is reported by the scan diagnostic; an already
initialized Numba runtime with a smaller maximum can further reduce it.
BLAS remains limited to one thread during the scan, and the in-process Numba
limit is restored after each batch. This bounded policy is a portable starting
point, not a guarantee of optimal performance. It does not change the separate
ENDF export worker allocation.
See the [INT-11d worker-resource benchmark](worker_resources.md) for the
measurements, scientific equivalence evidence, and limitations.

`--first-id` changes the first candidate; the positional count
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

The scan uses TARA native qualification features, not the physical-unit marginal summaries in the generation HDF5.
