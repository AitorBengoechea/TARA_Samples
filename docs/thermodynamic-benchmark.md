# Benchmark thermodynamic selection on a personal computer

Run from the repository root with the managed Python interpreter or a
compatible active TARA runtime. Use the same dataset, runtime, seed and
temperature for comparisons. Close competing jobs and keep the computer
on the same power setting.

## Screen worker counts and batch sizes

```bash
.tara-local/venv/bin/python -m scripts.benchmark_thermodynamic_pipeline \
  graphite 293.6 --candidates 100000 --count 10 --seed 42 \
  --workers 1 2 -1 --batch-sizes 256 512 1024 --repeats 3 \
  --output output/th06-screen
```

The first configuration is the reference. Each configuration runs
unprofiled repetitions and one separate profiled trial. The first run
starts with a fresh Numba disk cache. Subsequent processes reuse that cache
and may still compile code. The run kinds describe the disk cache and
instrumentation. They do not control the operating system's file cache.

## Repeat the shortlist and check complete export

Choose the shortlisted worker counts and batch sizes using the screening
report. For example, the following compares one worker and automatic
allocation at batch size 512. The selection sweep uses the requested
candidate count. When `--base-endf` is supplied, the exporter uses the
complete published dataset and its normal batch-size policy. The command
retains a ZIP per export run.

```bash
.tara-local/venv/bin/python -m scripts.benchmark_thermodynamic_pipeline \
  graphite 293.6 --candidates 1000000 --count 10 --seed 42 \
  --workers 1 -1 --batch-sizes 512 --repeats 3 \
  --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff \
  --njoy .tara-local/njoy-build/njoy --output output/th06-full
```

In each new output directory, `summary.json` reports per-run logs, command
wall times, profiled stages, worker allocation, and medians for the repeated
unprofiled runs. Profiles include sampled process-tree RSS on Linux, which
can count shared pages more than once. Worker timings overlap and should
be read separately from command wall time.

Selection diagnostics include calibration timings for standardization, the
k-distance elbow, PCA, the density-neighbor search, core ranking, and SVM
fitting. These measurements are included in the calibration total. Use the
individual timings to find the slowest step. Runs with identical feature
rows skip fitting and only report the calibration total.

The density search uses exact probe queries to set an upper bound on the
minimum kth-neighbor distance. A radius count keeps every row that could
match or improve that bound. The original neighbor estimator evaluates
those candidates and resolves ties in stored row order. The calibration
population, feature scaling, classifier and representative selection use
the same settings as the exhaustive search.

All selection trials must preserve the inlier-mask checksum, selected IDs,
and policy for the same workload. Export trials compare the manifest,
individual ENDF checksums, and ACE provenance against the first validated
archive. The command exits with an error after writing the summary if
scientific outputs differ.
