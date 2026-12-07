# Qualify ensemble-based statistical selection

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
For seeds in scikit-learn's 32-bit range it uses the same clustering seed as
the legacy filter.
Centroids are assigned to distinct samples. When centers compete for a sample,
later centers get the nearest unused sample. Equal distances favor the
smaller stored ID. The selector returns the IDs in ascending order for the
exporter. A population with identical feature rows has no statistical
distinction between its candidates and uses the smallest IDs for ties.
If fewer samples qualify than requested, the selector reports the shortage.

## Benchmark on graphite

From the repository root, use the managed interpreter or a compatible
scientific Python environment on the compute node. The two counts below are
the number of candidates to evaluate and the number of representative samples
to return. Use the complete million-candidate population for full qualification.

```bash
.tara-local/venv/bin/python -m tara_samples.selection.statistical_selection \
  graphite 293.6 1000000 300 --seed 42 --n-jobs -1 --batch-size 512
```

The diagnostic command prints the selected IDs and policy settings along with
separate elapsed times for the scan, calibration, scoring and selection.
The local application and export CLI use the selector in TH05. Full-ensemble
rollout requires separate qualification. Optional CLI property bounds are
future work.

Run the reproducibility test with the published graphite development fixture:

```bash
TARA_SAMPLES_NATIVE_THERMO=1 python -m unittest discover -s tests/samples_tests -t . \
  -p test_statistical_selection.py -v
```
