# Parallel execution and performance measurement

[← Utilization](../utilization.md)

## Parallel NJOY processing

Local NJOY CLI exports and the local launcher default to `--n-jobs -1`,
TARA's automatic CPU allocation capped by the number of ENDF tapes (the
requested stochastic count plus the reference).
Use `--n-jobs 1` for the sequential reference or a positive integer to override
allocation. The optional NCrystal backend and the staged GitHub Actions workflow
remain sequential by default.

The local NJOY exporter uses TARA's `parallel_execution.resolve_n_jobs()` and
`create_executor()` APIs. Each worker opens an independent read-only HDF5
handle for a small batch of selected IDs. Reconstruction, LEAPR preparation,
NJOY execution and MF 7 / MT 4 and temperature validation all run inside the
same worker; no scientific objects or open HDF5 handles cross process boundaries.
Smaller batches reduce idle time at the end of the run: the prototype targets
at least eight batches per worker when the request is sufficiently large.
The parallel workers explicitly limit numerical library threads to one,
including inherited BLAS/OpenMP limits (using `threadpoolctl`, already a
scikit-learn dependency in TARA's runtime) and initialized Numba/NumExpr pools.
The parent and serial execution are not subject to this override.

For multiple workers, the first selected ID is submitted as a singleton batch.
After its ENDF validation, the same worker runs the mandatory ACE conversion
while other workers continue generating and validating files. No extra worker
or ACE process pool is allocated. The parent verifies the early ACE receipt
against the exact selected ENDF and base evaluation bytes, and retains
selection, manifest ordering, checksums and ZIP publication. The local
interface reports combined completed work, then checks the validation results;
the singleton batch is not reported as complete until ACE passes. For one
worker and the hosted workflow, ACE remains a separate final conversion.
No incomplete or failed ZIP is published, even if early ACE succeeded.

Automatic allocation is our prototype standard, not a memory-aware policy or
a guarantee of optimal performance on every computer. Measure the actual workload and runtime; hardware-specific historical timings are not current performance guarantees.
Use identical inputs, runtime, seed and thread settings, with no competing
benchmarks. Compare individual ENDF members and provenance rather than the
compressed archive itself. The local `Filter dataset` stage completes the
thermodynamic scan and releases its workers before the ENDF stage. The
separate GitHub Actions pilot retains its seeded random selection.

## Performance profiling and exact-output comparison

Use `--profile PATH` on the NJOY or NCrystal export CLI to record a JSON sidecar after
successful export. Both the profile and ZIP must be new paths. Profiling is
opt-in and is not included in the ZIP or the GUI. Compare worker counts with
identical seeds, inputs and runtime, without running benchmarks concurrently:

```bash
mkdir -p output/profile
for jobs in 1 2 4 -1; do
  .tara-local/venv/bin/python -m tara_samples.export.generate_sample_endf graphite 293.6 10 \
    "output/profile/jobs_${jobs}.zip" --seed 42 --n-jobs "$jobs" \
    --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff \
    --njoy "$PWD/.tara-local/njoy-build/njoy" \
    --profile "output/profile/jobs_${jobs}.json" || exit 1
done
```

Stage timings are inclusive; do not add them together. In the unified pool,
`parallel_sample_pipeline` measures the complete parallel wall time. Individual
reconstruction/deck, NJOY and validation timings are in `worker_tasks_by_pid`
and overlap across workers. For parallel local CLI exports, the single ACE
conversion also appears there as `ace_conversion_and_hash`; it is included
in `parallel_sample_pipeline`. `ace_receipt_verification` measures only the
final parent receipt check. With one worker `ace_conversion_and_hash` remains
a separate wall-clock stage. Worker task statistics are aggregated by PID and
include process CPU time and, where
supported, CPU time of waited-for children such as NJOY. Worker wall times
may overlap. The Linux/WSL process-tree RSS sampler includes parent and
observed descendants; shared pages may be counted multiple times and short
peaks may be missed. These are diagnostic measurements, not exact aggregate
physical-memory or CPU-utilization measurements. Timing excludes Python
startup and report serialization. Profiling introduces some overhead.

For NCrystal, the serial export can use the same profile option with
`--backend ncrystal`. To profile the experimental writer, add
`--sample-writer one_pass`. The parent records NCMAT preparation, reconstruction,
reference and stochastic conversion, full-tape validation, the first native
control, hashing and publication stages. The `ncrystal_child_*` stages aggregate
the isolated converter's imports, initialization, evaluation before the writer
hook, compiled serialization, directory refresh, assembly and file writing.
The persistent writer reports `ncrystal_persistent_startup` and
`ncrystal_persistent_shutdown` once per export. `ncrystal_isolated_subprocess`
aggregates elapsed request/response times, excluding those separate lifecycle
stages. The child initialization and import stages occur once; the request
receipt overhead and conversion stages occur once per sample. The standalone
single-request control retains `ncrystal_child_launch_exit_and_receipt`.
For one-pass requests with at least two samples and two allocated CPUs, the
first validated stochastic tape starts one auxiliary ACE check while the serial
writer continues. `ace_conversion_and_hash` records the full ACE duration,
including its overlap with `generation_and_validation`; `ncrystal_ace_wait`
records only the remaining blocking wait after generation. These inclusive
stages must not be summed. The default NCrystal writer remains serial. For an explicit one-pass `--n-jobs N` request, `ncrystal_parallel_sample_pipeline` measures the wall interval after the first native control, including additional worker startup/shutdown, preparation and validation. Individual request, conversion and child stage timings can overlap and must not be summed as wall time. Per-sample elapsed times include the interval from prepared request to parent acceptance, and are not an aggregate throughput metric.
Child process CPU and wall durations are collected under
`worker_tasks_by_pid.ncrystal_writer_child`. The parent samples the process tree;
child stages and parent subprocess timings overlap and must not be added.

Compare the existing benchmark archives without regenerating them:

```bash
python -m tests.samples_tests.compare_endf_bundles \
  output/profile/jobs_1.zip \
  output/profile/jobs_2.zip
```

This checks native NJOY sample IDs, order, manifest provenance (including the
ACE digest), encoded temperatures and SHA-256 of the decompressed ENDF
members, including the reference for sequentially numbered archives. Legacy
NJOY archives remain comparable to one another; a legacy archive without the
reference is not an exact match to the new format. The previous root-level sequential layout
is also readable. ZIP compression, timestamps, report HTML and the `samples/` path prefix
do not enter the scientific comparison. Missing provenance fields are still reported as differences.
Exit 0 means exact agreement, 1 means differences, and 2 means invalid input.
A difference requires investigation; it is not by itself proof of a numerical
physics discrepancy. The comparison does not replace native validation.

## Selection pipeline benchmark

Run from the repository root with the managed Python interpreter or a
compatible active TARA runtime. Use the same dataset, runtime, seed and
temperature for comparisons. Close competing jobs and keep the computer
on the same power setting.

### Screen worker counts and batch sizes

```bash
.tara-local/venv/bin/python -m tools.benchmark_thermodynamic_pipeline \
  graphite 293.6 --candidates 5000 --count 10 --seed 42 \
  --workers 1 2 -1 --batch-sizes 256 512 1024 --repeats 3 \
  --output output/selection-screen
```

The first configuration is the reference. Each configuration runs
unprofiled repetitions and one separate profiled trial. The first run
starts with a fresh Numba disk cache. Subsequent processes reuse that cache
and may still compile code. The run kinds describe the disk cache and
instrumentation. They do not control the operating system's file cache.

### Repeat the shortlist and check complete export

Choose the shortlisted worker counts and batch sizes using the screening
report. For example, the following compares one worker and automatic
allocation at batch size 512. The selection sweep uses the requested
candidate count. When `--base-endf` is supplied, the exporter uses the
complete published dataset and its normal batch-size policy. The command
retains a ZIP per export run.

```bash
.tara-local/venv/bin/python -m tools.benchmark_thermodynamic_pipeline \
  graphite 293.6 --candidates 5000 --count 10 --seed 42 \
  --workers 1 -1 --batch-sizes 512 --repeats 3 \
  --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff \
  --njoy .tara-local/njoy-build/njoy --output output/selection-full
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

Use the actual available candidate count for the selected dataset. Scale progressively only after larger datasets are available and accepted. For scientific qualification, see [validation](validation.md).
