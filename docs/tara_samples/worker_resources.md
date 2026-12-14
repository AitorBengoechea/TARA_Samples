# INT-11d — Portable thermodynamic scan worker allocation

[← Selection and thermodynamic replay](selection.md) · [Performance measurement](performance.md)

**Benchmark period:** 10–11 December 2026. **Decision:** 14 December 2026.

## Objective and decision

The aim is a simple, resource-efficient automatic default that performs well across a laptop and a large compute node, not the fastest possible layout for each machine. The previous scan used TARA's automatic worker count (allocated logical CPUs minus two, bounded by the actual number of batches), with one numerical thread per process. This can create excessive process initialization and shared-resource delays. The independent laptop confirmation established a useful portable compromise:

- Up to 20 actual topology-aware batches: one in-process worker, at most five active Numba threads.
- More than 20 batches: up to four workers, at most two active Numba threads each.
- Keep TARA's existing reserved CPU budget. Reduce workers and threads when the budget is smaller, and respect an initialized Numba runtime's maximum. Explicit positive worker requests retain the previous one-thread-per-process behavior; `n_jobs=1` remains the serial reference.

The 20-batch boundary is a conservative starting point based on the measured small workload, not a measured crossover. There is no installation-time calibration, hardware-specific tuning, memory-based allocation rule, or change to the scientific algorithms. The ENDF export worker pool is unchanged. The statistical classifier retains its existing scoring policy based on the resolved scan worker count.

## Experimental design and provenance

The two campaigns used the same historical graphite dataset, temperature 293.6 K, features `cv`, `teff`, `entropy`, `zero_point_energy`, up to 512 spectra per topology-aware batch, 11 selected representatives, seed 42, and calibration size 20,000. The numerical runtime and source identities were matched across hosts before measuring. Native `forkserver` was used on both systems.

| Resource | Primary compute node | Independent laptop |
| --- | --- | --- |
| CPU model | Intel Xeon Gold 6426Y | Intel Core i5-1335U |
| Logical CPUs exposed | 64 | 12 |
| Reported physical cores | 32 | 6 (WSL2-reported) |
| Total RAM | Approximately 503 GiB | Approximately 7.58 GiB |
| Runtime platform | Linux | WSL2 |
| Old automatic worker count | 62 (20 for smallest workload) | 10 |

The historical source revisions were TARA_Samples `0e9e8e0d0b68c1fdf2cd05f9ebd86065ada876291f9222c13b7250207a1eba21` and TARA v1.1.16 `9946f6561f85a04e302e58bf131493bfc47a1750`. Python 3.13.9, NumPy 2.3.1, Numba 0.62.1, llvmlite 0.45.1, SciPy 1.16.3, scikit-learn 1.7.2, PyTables 3.11.1, pandas 2.3.3, joblib 1.5.2, threadpoolctl 3.6.0 and numexpr 2.10.1 were used. The dataset SHA-256 was `b715696fcc2422932968f14fae72eba021bff02f70e156970f4474284673ec23`.

These are evidence identities, **not** version requirements for subsequent development. The public dataset at the implementation baseline is a different 5,000-candidate graphite fixture. The production policy is introduced against TARA_Samples `60c0f3d1f9e23fed7ef501115266edc1cc418d9cdd80ec849480dca2f7277c32`, targeting current TARA v1.1.17 (`d69fd260c010c20092e70913539fa0770c785974`). The TARA comparison between the historical and current revisions does not change the scan's native numerical or CPU-allocation source files. Historical timings are not measurements of the new production implementation.

The primary experiment tested one to eight Numba threads and all feasible process counts under the 64-logical-CPU allocation (capped by the actual number of batches). Five fresh timed trials and a separate profiling trial were executed per layout. Cache preparation preceded timed measurements; separate isolated-worker sessions distinguished the first pass from two warmed passes. The nominal worker-thread budget is a configured limit, not a reservation or pinning of individual physical cores.

| Candidates | Batches | Xeon layouts (including auto) | Timed trials | Profile trials |
| --- | --- | --- | --- | --- |
| 10,000 | 20 | 116 | 580 | 116 |
| 100,000 | 196 | 173 | 865 | 173 |
| 1,000,000 | 1957 | 173 | 865 | 173 |
| Total | — | 462 | 2310 | 462 |

The laptop campaign used two focused blocks (compact and alternatives), each containing three explicit candidates plus serial and automatic references at every population. It completed 150 timed trials, 30 profiles, six serial warmups and seven cache preparation trials. The selected configurations were all previously measured on the Xeon. The test driver enforced source and dataset identity, scientific hashes, and nominal resource eligibility.

## Isolated-worker resource requirements

The table reports session medians from 40 independent sessions, five per thread setting, with 24 representative production batches per session. MAD is median absolute deviation.

| Numba threads | Warmed spectra/s | MAD (spectra/s) | Time above best | Warmed worker CPU (s) | Sampled worker PSS (MiB) | First result (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 9,942 | 39 | 76.8% | 1.86 | 342.7 | 2.966 |
| 2 | 13,280 | 210 | 32.4% | 2.03 | 340.4 | 2.977 |
| 3 | 15,384 | 279 | 14.3% | 2.21 | 341.6 | 2.951 |
| 4 | 16,017 | 320 | 9.8% | 2.44 | 341.2 | 2.980 |
| 5 | 16,894 | 120 | 4.1% | 2.56 | 339.1 | 2.926 |
| 6 | 16,997 | 393 | 3.4% | 2.80 | 333.6 | 2.962 |
| 7 | 17,581 | 104 | 0.0% | 2.96 | 342.0 | 2.924 |
| 8 | 17,533 | 198 | 0.3% | 3.15 | 318.4 | 2.946 |

Seven threads were fastest in the median warmed measurements, but five threads were the smallest allocation within 5% of the fastest observed time. Extra threads have diminishing returns and increase CPU consumption; seven and eight threads are not cleanly distinguishable. First-result latency remains about three seconds. Stage timing after the first batch showed reconstruction falling from 31.11 to 15.07 ms per batch between one and five threads, thermodynamics from 2.35 to 0.61 ms, and HDF5 reading remaining around 9.2–9.5 ms. A single worker's sampled PSS was about 318–343 MiB. This is not a minimum RAM requirement or a guaranteed peak.

## Primary full-grid findings

Scan time measures thermodynamic candidate scanning; pipeline time includes statistical selection, not export or the complete CLI/GUI lifecycle. All timings below are medians of five trials. Layouts are workers × Numba threads per worker.

| Candidates | Old auto workers | Fastest scan layout | Auto scan (s) | Best scan (s) | Scan speedup | Auto pipeline (s) | Best pipeline (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10,000 | 20 | 1 × 7 | 10.749 | 3.121 | 3.44× | 12.308 | 4.259 |
| 100,000 | 62 | 6 × 1 | 51.250 | 5.191 | 9.87× | 54.887 | 8.873 |
| 1,000,000 | 62 | 7 × 1 | 75.978 | 21.219 | 3.58× | 85.241 | 30.201 |

The best Xeon resource allocation under the original 5% scan-time criterion was 1 × 3, 6 × 1 and 7 × 1 respectively. This is not necessarily the best portable default. Equal nominal thread budgets illustrate the workload dependence: at eight configured threads the small scan favored 1 × 8, the medium scan 4 × 2, and the large scan 8 × 1.

Two effects explain why using the entire machine can be counterproductive:

- **First-use overhead.** At 10,000 candidates the old automatic pool creates 20 processes for 20 batches, so no worker processes a second batch. At 100,000 candidates the first ordered result takes 46.55 s out of a 51.25 s scan. With 6 × 1 it arrives after 3.10 s. This latency is not a pure process-creation or compilation timer.
- **Contention after initialization.** In the million-candidate profile, the later-batch comparison was as follows (worker elapsed durations overlap across processes).

| Metric per later batch | 7 × 1 | Old auto (62 × 1) |
| --- | ---: | ---: |
| Worker elapsed | 63.0 ms | 741.1 ms |
| Worker CPU | 54.3 ms | 83.5 ms |
| HDF5 read | 10.5 ms | 110.8 ms |
| Reconstruction | 48.2 ms | 592.0 ms |
| Thermodynamics | 3.4 ms | 28.9 ms |

Elapsed time grows much faster than CPU consumption, indicating shared-resource delays. Scheduler waiting, I/O, SMT, NUMA placement and other contention are plausible contributors; the measurements do not identify their individual contributions or demonstrate exhaustion of system RAM. No changes to the native numerical algorithms are justified by this diagnosis.

## Independent laptop results

Each row below gives the median scan/pipeline time for the identical layout on the Xeon and laptop, including all 30 laptop layout/block combinations. The laptop MAD measures variability within that block. Memory is the sampled process-tree proportional set size (PSS) during the scan; CPU is accumulated profiled worker CPU time. Both resource columns are from one separate profiling trial per layout, not medians.

### 10,000 candidates

| Block | Layout | Xeon scan / pipeline (s) | Laptop scan / pipeline (s) | Laptop pipeline MAD (s) | Laptop PSS (MiB) | Laptop worker CPU (s) |
| --- | --- | --- | --- | --- | --- | --- |
| compact | 1 × 5 | 3.22 / 4.32 | 3.04 / 3.90 | 0.02 | 342 | 5.9 |
| compact | 1 × 7 | 3.12 / 4.26 | 3.17 / 4.04 | 0.09 | 342 | 7.1 |
| compact | 1 × 1 | 3.69 / 4.83 | 3.20 / 4.04 | 0.03 | 344 | 3.2 |
| compact | 1 × 3 | 3.25 / 4.35 | 3.21 / 4.10 | 0.20 | 342 | 4.7 |
| compact | Automatic | 10.75 / 12.31 | 7.93 / 9.16 | 0.58 | 2104 | 68.6 |
| alternatives | 1 × 2 | 3.45 / 4.59 | 3.29 / 4.22 | 0.09 | 338 | 4.7 |
| alternatives | 1 × 4 | 3.25 / 4.38 | 3.49 / 4.48 | 0.08 | 338 | 5.9 |
| alternatives | 1 × 1 | 3.69 / 4.83 | 3.61 / 4.53 | 0.10 | 338 | 3.7 |
| alternatives | 6 × 1 | 3.39 / 4.90 | 8.03 / 9.64 | 0.12 | 1314 | 51.5 |
| alternatives | Automatic | 10.75 / 12.31 | 11.54 / 12.96 | 0.33 | 2079 | 107.9 |

### 100,000 candidates

| Block | Layout | Xeon scan / pipeline (s) | Laptop scan / pipeline (s) | Laptop pipeline MAD (s) | Laptop PSS (MiB) | Laptop worker CPU (s) |
| --- | --- | --- | --- | --- | --- | --- |
| compact | 5 × 1 | 5.66 / 9.35 | 12.08 / 16.04 | 1.20 | 1240 | 61.0 |
| compact | 6 × 1 | 5.19 / 8.87 | 12.52 / 16.44 | 0.59 | 1391 | 77.6 |
| compact | 4 × 1 | 6.19 / 9.73 | 12.72 / 16.83 | 1.43 | 994 | 49.1 |
| compact | 1 × 1 | 13.03 / 17.73 | 14.11 / 18.44 | 0.36 | 357 | 14.1 |
| compact | Automatic | 51.25 / 54.89 | 15.91 / 20.02 | 0.46 | 2167 | 161.9 |
| alternatives | 4 × 2 | 5.35 / 9.02 | 11.55 / 15.50 | 0.49 | 993 | 60.7 |
| alternatives | 5 × 2 | 5.23 / 8.91 | 12.39 / 16.39 | 0.05 | 1171 | 80.6 |
| alternatives | 1 × 1 | 13.03 / 17.73 | 13.39 / 17.62 | 0.12 | 353 | 21.1 |
| alternatives | 7 × 1 | 5.48 / 9.21 | 13.77 / 18.08 | 0.20 | 1592 | 109.5 |
| alternatives | Automatic | 51.25 / 54.89 | 16.37 / 20.44 | 0.88 | 2103 | 143.8 |

### 1,000,000 candidates

| Block | Layout | Xeon scan / pipeline (s) | Laptop scan / pipeline (s) | Laptop pipeline MAD (s) | Laptop PSS (MiB) | Laptop worker CPU (s) |
| --- | --- | --- | --- | --- | --- | --- |
| compact | Automatic | 75.98 / 85.24 | 65.33 / 81.67 | 6.31 | 2267 | 592.8 |
| compact | 6 × 1 | 22.46 / 31.71 | 69.25 / 85.35 | 1.15 | 1483 | 362.9 |
| compact | 4 × 1 | 31.35 / 40.32 | 72.28 / 87.41 | 3.68 | 1061 | 254.0 |
| compact | 5 × 1 | 26.07 / 35.44 | 77.25 / 92.96 | 0.62 | 1251 | 316.4 |
| compact | 1 × 1 | 92.21 / 117.76 | 110.81 / 133.18 | 4.33 | 383 | 95.2 |
| alternatives | Automatic | 75.98 / 85.24 | 55.05 / 68.68 | 1.55 | 2230 | 511.8 |
| alternatives | 7 × 1 | 21.22 / 30.20 | 56.45 / 69.47 | 0.31 | 1651 | 370.5 |
| alternatives | 5 × 2 | 22.83 / 31.88 | 56.95 / 69.57 | 1.91 | 1246 | 414.2 |
| alternatives | 4 × 2 | 24.55 / 33.49 | 59.70 / 72.50 | 1.21 | 1047 | 353.9 |
| alternatives | 1 × 1 | 92.21 / 117.76 | 101.27 / 121.07 | 0.76 | 380 | 90.6 |

The two repeated laptop baselines differ: automatic pipeline time was 9.16 versus 12.96 s at 10,000, 20.02 versus 20.44 s at 100,000, and 81.67 versus 68.68 s at 1,000,000 candidates. Available-memory snapshots also changed (approximately 5.06 to 2.82 GiB). No unique cause was established. Comparisons with automatic allocation must use the same laptop block; small differences across blocks should not be treated as a definitive ranking.

## Selected portable default and measured trade-offs

The isolated-worker study and laptop results support 1 × 5 for small scans. For medium and large scans, 4 × 2 offers a compromise between elapsed time and the cost of independent processes. The table compares each chosen layout with the historical automatic baseline on its own host/block. A negative time reduction indicates a slowdown.

| Candidates | Host | Layout | Pipeline (s), auto → chosen | Time reduction | Sampled PSS reduction | Profile worker CPU reduction |
| --- | --- | --- | --- | --- | --- | --- |
| 10,000 | Xeon | 1 × 5 | 12.308 → 4.321 | 64.9% | 91.7% | 93.7% |
| 10,000 | Laptop | 1 × 5 | 9.161 → 3.896 | 57.5% | 83.7% | 91.4% |
| 100,000 | Xeon | 4 × 2 | 54.887 → 9.019 | 83.6% | 92.1% | 92.2% |
| 100,000 | Laptop | 4 × 2 | 20.436 → 15.505 | 24.1% | 52.8% | 57.8% |
| 1,000,000 | Xeon | 4 × 2 | 85.241 → 33.494 | 60.7% | 90.8% | 71.9% |
| 1,000,000 | Laptop | 4 × 2 | 68.683 → 72.497 | -5.6% | 53.0% | 30.8% |

For 10,000 candidates, 1 × 5 is 1.5% slower than the fastest Xeon pipeline and is the fastest measured laptop layout. At 100,000, 4 × 2 is 1.7% slower than the fastest Xeon pipeline and is fastest among the measured laptop layouts. At 1,000,000, 4 × 2 is 10.9% slower than the fastest Xeon pipeline (7 × 1), and 5.6% slower than the laptop's same-block automatic baseline. It nevertheless reduces the laptop's sampled scan PSS by 53% and worker CPU consumption by 31%. The performance-oriented alternative 5 × 2 consumes more nominal threads (10) and offers less memory saving. The selected policy deliberately does not meet a strict 5% near-optimal criterion on all workloads: portable resource efficiency is the approved objective. Sampled resource reductions are indications, not guaranteed maximum footprints. Some primary automatic profiles had incomplete process observations.

## Scientific qualification

All completed historical layouts preserved ordered candidate IDs, exact feature byte hashes, inlier mask, selected IDs and selection policy relative to their own host's serial reference. The Xeon archive contains summary/stage data, plan, retained scientific references and completion log, not raw receipts for each trial. The laptop archive contains the full individual trial receipts; its timing medians/MADs and scientific identities were independently checked.

The initial laptop serial reference at 100,000 candidates failed the cross-host exact feature hash gate, while all discrete outputs agreed. Full-precision feature arrays were captured on both machines at 100,000 and 1,000,000 candidates before the campaign was resumed. All 4.4 million values satisfy the existing native scan tolerance (`rtol=1e-12`, `atol=1e-20`); only 14 values differ bitwise, at most two ULPs. There were no nonfinite values. The maximum absolute deviations are 1.11e-16 for `cv` and 3.39e-21 for entropy, with effective temperature and zero-point energy bitwise identical. Maximum relative deviation was 3.313e-16.

| Candidates | Values compared | Different values | Inliers (both hosts) | Selected representatives | Discrete science |
| ---: | ---: | ---: | ---: | ---: | --- |
| 10,000 | Exact feature hash | 0 | 9,307 | 11 | Exact |
| 100,000 | 400,000 | 1 | 92,973 | 11 | Exact |
| 1,000,000 | 4,000,000 | 13 | 921,687 | 11 | Exact |

Only the explicitly qualified laptop feature hashes replaced the cross-host references for those workloads in the private verification wrapper. The original Xeon reference and plans were retained; exact within-host science checks were not relaxed. No production tolerance was changed. The evidence qualifies these inputs, revisions and environments, not arbitrary future materials or CPUs.

## Implementation and future qualification

The allocation is resolved from the actual topology-aware batch count at scan planning time, using TARA's existing CPU resolution (affinity, cgroups, Slurm limits and reserve). With an automatic budget B, the small layout is `(1, min(5, B))`; the larger layout has `w = min(4, B, batch_count)` and `t = min(2, B // w)`. In the parent the active Numba limit is restored after each batch, including failure. Dedicated workers use bounded numerical limits. Ordered batch delivery, native scientific kernels, data formats, and explicit worker requests remain unchanged. The diagnostic reports the planned thread count, not a guarantee of effective threads if an initialized runtime has a lower ceiling.

Current-code regression and native scientific tests are distinct from the completed historical performance experiment. The initial local validation was blocked before applying the patch by an inconsistent development environment. Native validation of the production patch under TARA v1.1.17 is required before accepting the change; the existing native CI reference is not changed by this task. There is no requirement to rerun the full historical resource grid for this publication. Further optimization should repeat comparable measurements when the code or workload materially evolves. The unmeasured crossover, small CPU allocations, additional materials, final laptop and real single-node Slurm qualification remain limits or open qualification items under the broader integration roadmap.

## Evidence retention

The following diagnostic archives were used to derive this report. Full data and host-specific metadata remain in the private benchmark area; only aggregate scientific/performance evidence and content hashes are included here.

| Evidence | SHA-256 |
| --- | --- |
| Primary Xeon summary archive | `1a743794d3c1379fdddf68f5f1a7ac9f03b804fb91830f8decc17e21fdfe4ca5` |
| Laptop confirmation archive | `c0dfa9dac833e40b66cd8553258129d909cf59c2efbf2428c54332ca9155f08f` |
| Xeon full-precision feature archive | `bdeddd600645e7c00d038760c6eba2737b598cc4ca0674f4339b5d73f6733b33` |
| Laptop full-precision feature archive | `56d50a49c3eb07e5b8b47e8bd184c36ddff3492fe037dea8a8af7babeabd74ae` |

Primary source files: `micro.csv`, `micro_sessions.csv`, `summary.csv`, `stages.csv`, `ranking.json`, `shortlist.json`, `plan.json`, metadata and execution log. Laptop source files: `compact/summary.csv`, `alternatives/summary.csv`, `comparison.csv`, trial receipts, original and qualified references/plans, qualification JSON, metadata and execution log. Diagnostic driver SHA-256: `3d1fac7a29d15d168ef1f5068c718a84623f62a542283d4ced51528d00274f43`.

## Optional local calibration (INT-11e)

The INT-11d defaults remain the portable fallback. Installation, setup, the
first scientific request, and explicit positive `n_jobs` never run a tuning
benchmark. To measure a short representative request explicitly, use the
existing scientific environment from the repository root:

```bash
python -m tara_samples.selection.optimize_workers graphite 293.6 \
  --candidates 5000 --batch-size 512
```

For the managed runtime use `.tara-local/venv/bin/python` instead of `python`.
The command is local, needs the accepted material dataset, and does not need
NJOY, a GUI, Slurm, network access, or a separate installation. Run it on an
idle computer or inside the compute allocation actually intended for production.
`--no-save` reports measurements without replacing a local receipt.

Calibration classifies the request using the actual number of topology-aware
batches, with the same 20-batch boundary as the default policy. For the small
class the shortlist contains single-process limits of 1, 3, 5 and 7 threads;
for the larger class it includes 1 × 1, 1 × 5, 2 × 2, 4 × 2, 5 × 2, 6 × 1,
6 × 2, 8 × 1, 4 × 3 and 8 × 2. The portable layout (bounded by the current
Numba ceiling for calibration) and serial reference are included, duplicates
removed, and infeasible pairs excluded using TARA's CPU budget, the Numba
ceiling and the actual batch count. These are nominal limits, not dedicated
physical-core reservations. Calibration is unnecessary if only one pair fits.

The command warms the serial reference, screens each eligible layout once,
then measures the two fastest and the portable comparator twice more. It
ranks the finalists by median total scan-and-selection wall time, including
fresh parallel-pool startup and teardown but excluding initial scan planning.
It chooses the smallest nominal CPU budget within 5% of the fastest median,
then fewer worker processes, then elapsed time. The serial process and disk
cache can be warm; parallel workers can still incur first-use compilation.
This is a short pragmatic measurement, not a fully controlled performance
experiment or a guaranteed global optimum. Its cost depends on the dataset,
CPU allocation, storage, cache state and runtime. It is not a fixed-time job.
The shortlist is CPU-bounded, not a memory-aware allocation rule; a failed
calibration (including insufficient memory) does not publish a new receipt.

All timed trials must agree exactly with the warmed serial reference in
ordered sample-ID and feature hashes, inlier-mask hash, selected IDs and
selection policy. The diagnostic uses the existing four qualification
properties, 11 representatives, seed 42 and up to 1,024 statistical calibration
rows; no production statistical policy is changed. The chosen pair and all
trial times, scientific reference and measurement context are printed as JSON.
A mismatch or failed run does not replace an existing receipt.

Receipts are stored atomically under
`$XDG_CACHE_HOME/tara_samples/worker-calibration/` (or
`~/.cache/tara_samples/worker-calibration/` by default), outside the repository
in the default configuration. Each is scoped to the current machine, Python
interpreter, numerical package versions, relevant source-file hashes (including
editable TARA sources), CPU allocation and affinity, Numba ceiling, relevant
thread environment and multiprocessing context. A different Slurm node or
allocation does not silently reuse the login-node receipt. Receipts are local
performance metadata and should not be committed or shared as scientific
results. Removing the applicable receipt returns to the portable default.

Only automatic (`n_jobs=-1`) requests for the standard four qualification
properties may use a valid receipt for the same maximum batch size and the same
small/large class. The existing headless scan diagnostic reports
`worker_layout_source` (`explicit`, `portable` or `calibrated`) and planned
workers/threads. Missing, invalid, stale or ineligible receipts fall back to the
portable defaults without running a benchmark. ENDF worker allocation remains
unchanged. The choice is a machine-local performance heuristic, not a new
scientific policy or a guarantee of acceleration for every material.

The public 5,000-candidate graphite fixture may not represent a larger scan
at batch size 512. A larger-class smoke calibration can be performed at batch
size 128 (at least 40 batches for 5,000 samples):

```bash
python -m tara_samples.selection.optimize_workers graphite 293.6 \
  --candidates 5000 --batch-size 128
```

That receipt applies only to batch size 128; it is not evidence for the
million-candidate workload at 512. For an accepted larger dataset, calibrate
with the desired production batch size and enough representative candidates.
Recalibrate after significant code, runtime or hardware changes. No automatic
recalibration is required or triggered by installation or a cache miss.
