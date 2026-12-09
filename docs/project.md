# Project documentation

TARA_Samples distributes existing stochastic thermal scattering law samples. [TARA](https://github.com/AitorBengoechea/TARA) provides scientific processing and reconstruction, and the independent `dataset_generation_with_tara` project generates the official source datasets.

## Standalone file filter

The standalone filter selects from a directory of existing files. It uses the Python standard library and runs on Python 3.10 or later. Prepare one input directory containing only eligible stochastic sample files for one material, temperature, and format. The filter uses visible regular files directly inside the directory and skips symbolic links. Keep templates, reference files, manifests, and metadata outside that directory.

```bash
mkdir -p output
python -m tara_samples.selection.filter_samples datasets/my-material/my-temperature/my-format 10 output/my-material-10.zip --seed 42
```

Omit `--seed` for a fresh random selection. Use the same seed, input filenames, and Python version to reproduce the selection. The destination directory must exist. The filter requires a new ZIP path and writes exactly the requested number of files.

## Catalogue maintenance and verification

The [material catalogue](materials.md) and individual material pages are generated from the public HDF5 datasets and [material manifest](../materials/manifest.json). Individual material pages are stored in `docs/materials/<material_id>.md`, with their figures in `docs/materials/figures/<material_id>/`. Do not edit the generated Markdown or figures directly. Install NumPy, SciPy and PyTables in the documentation environment; no TARA or native nuclear data engines are required. From the repository root:

```bash
python -m tools.check_material_publication --catalogue-only
python tools/update_material_documentation.py
python tools/update_materials_readme.py
python tools/update_material_documentation.py --check
python tools/update_materials_readme.py --check
python -m unittest discover -s tests/samples_tests -t . -v
```

Use `--material graphite` with the individual page generator to refresh one material. The generators do not calculate new spectra or thermodynamic properties; they display stored characterization and mark unavailable results as pending. `--check` is read-only.

### New or replaced public datasets

First complete the [generator's publication validation and native acceptance](generator.md#validate-a-new-public-dataset). Transfer the accepted HDF5 and its matching manifest entry together; preserve the entries for all other published materials. Do not copy restricted inputs or local validation evidence into the public collection. With `BASE_REVISION` set to the full, verified target `main` commit before the dataset changes, run:

```bash
python -m tools.check_material_publication --base "$BASE_REVISION"
```

The collection check compares actual HDF5 bytes and paths to the baseline Git tree. Added, replaced and renamed files must pass the complete current storage gate; byte-identical historical files use their supported legacy structure. Every public HDF5 file must have exactly one corresponding manifest entry matching its inspected metadata. Missing files, unlisted files, nested HDF5 files, symlinks, invalid schemas and inconsistent catalogue entries fail the check. Neither the check nor documentation generation rewrites the manifest or HDF5 files. `--catalogue-only` is explicitly for maintenance, not qualification of new publications.

### Automatic publication

Pull request CI (`Check sample filter` / `test`) validates the prospective merged tree against the pull request base commit, runs the storage gate for changed datasets, regenerates and checks the documentation, and reports stale generated files without committing them. Generated Markdown and figures need not be committed in the pull request: the [documentation workflow](../.github/workflows/update-material-documentation.yml) validates each push to `main` against its previous commit, then regenerates and commits only changed documentation. Missing or unavailable comparison commits fail rather than silently skipping the new-publication gate. Configure the `test` check as required and ensure publication branches are reviewed; a failed check alone cannot prevent an authorized bypass or direct push.

A manual workflow run on `main` can refresh the pages. Provide the full `base_revision` input to repeat strict checks against the pre-publication commit. Leaving it empty performs catalogue-only maintenance and is not new-publication acceptance. The publisher requires permission to push normal commits to `main`; if branch protection blocks the push, it fails rather than bypassing the rules. Bot commits using the built-in GitHub token do not recursively trigger this workflow. See the [runtime documentation](../.github/runtime/README.md) for the container build status.

## Public interface preview

The [web interface](https://aitorbengoechea.github.io/TARA_Samples/) currently simulates requests; it does not dispatch workflows, authenticate users, or generate ENDF files. Real calculations primarily use the local graphical interface or CLI. GitHub Actions remains an independent remote testing facility, not the backend of the local application or the public preview.

To build and serve the same static files used by GitHub Pages from the repository root:

```bash
python tools/build_public_site.py output/public-site
python -m http.server 8000 --bind 127.0.0.1 --directory output/public-site
```

Open <http://localhost:8000/>. Choose a new output directory for each build. The builder publishes only the preview HTML, its request adapter and the three original logo assets.

To enable deployment, a repository administrator selects **Settings → Pages → Build and deployment → Source → GitHub Actions**. The **Publish public interface** workflow builds the site on relevant pull requests and publishes only from `main`. Enable Pages before merging; if necessary, manually run the publishing workflow from `main` after merging. Restrict the `github-pages` deployment environment to `main`. The deployment reports the actual site URL. Forks can enable their own Pages site independently. The README link points to the upstream project's site.

### Request adapter contract (prototype)

The browser uses `docs/request-backend.mjs` as an asynchronous adapter. The
public Pages implementation is simulated and does not submit real requests.
The local launcher uses the same adapter contract for real execution on the
user’s computer. No GitHub credentials are required.

| Method | Result |
| --- | --- |
| `submit({material, temperature_k, count})` | `{id}` identifying the request |
| `getStatus(id)` | Request identity, input snapshot, `mode`, `state`, `stage`, `progress_percent`, `phase`, `error`, `download_available` |
| `getDownload(id)` | Authorized download URL when available; otherwise `null` |
| `getReport(id)` | Authorized report HTML and manifest blob from the validated ZIP; otherwise `null` |

States are `queued`, `running`, `succeeded` and `failed`. Stage identifiers,
in order, are `validate_request`, `filter_dataset`, `generate_endf`,
`validate_endf` and `publish_results`; `stage` is null when no stage is active.
Progress is a percentage of completed work for generation or per-file
validation, or null when unavailable. The `ace` phase is distinct from
per-file validation: 100% file validation does not indicate ACE success.
`mode` is `simulation` or `execution`. The simulation never advertises a
scientific download; its success means only that the demonstration finished.
Real adapters must validate inputs server-side, protect request status and
download access, and publish only after all required validation succeeds.
The public Pages frontend simulates graphite requests of 1–10 samples. The
local launcher checks sample availability through the shared selector.

For development only, run the adapter tests from the managed Python environment:

```bash
.tara-local/venv/bin/python -m tests.samples_tests.run_js_tests
```

The runner downloads the pinned official Node.js Linux binary on first use,
checks its SHA-256 and caches the archive under `.tara-local/test-runtime/`.
Subsequent runs reuse the verified archive without internet access. This does
not install Node.js globally or change the scientific Python environment.
Ordinary dataset generation and utilization do not require Node.js.

## Local installation

The automated installer currently targets Linux and Windows Subsystem for Linux
(WSL). The setup command and graphical application launcher can use Python
3.11 or newer. The scientific runtime requires an installed Python 3.13 or newer
(3.13 recommended), including `venv` and `ensurepip`. It need not be the
default `python` command. Install Git, CMake, GCC, G++, GFortran and Make
using your system's package manager. On Debian/Ubuntu, where a compatible
scientific Python is already available, the compiler tools can be installed with:

```bash
sudo apt install git cmake build-essential gfortran
```

A compatible scientific Python and its venv support must be obtained separately
if they are not available in your distribution. Depending on the platform and
package wheels, additional development libraries may be needed. The setup script itself does
not use administrator privileges or change system packages.

From the repository root, install or update with your existing Python (3.11 or newer):

```bash
python -m tara_samples.local.setup_local
```

Setup prefers the invoking interpreter if it supports the scientific runtime;
otherwise it looks on `PATH` for `python3.13`, newer versioned Python 3
executables, then `python3` and `python`. It checks the actual interpreter version
and availability of `venv` and `ensurepip` before creating the runtime. If the
compatible interpreter is not on `PATH`, run the same setup command using its
full executable path. Setup does not install Python itself or change the default
Python interpreter. An existing verified, current managed runtime is reused.

Setup resolves the latest official TARA `main` commit once per invocation and
installs that exact revision and its declared scientific dependencies in
`.tara-local/venv`. It builds NJOY 2016.78 from source in `.tara-local/njoy-build`,
matching the reference TARA CI build procedure. Network access is needed for
setup and updates, not during subsequent calculations. No sibling TARA checkout or
external Python environment is modified. The installed TARA revision and NJOY
source commit are recorded in `.tara-local/installed.json`, and the resolved
Python dependencies in `.tara-local/requirements-installed.txt`. The Python
dependencies are resolved at installation time rather than locked to the exact
hosted container versions; native compatibility and performance must be tested.

The installer checks imports, package consistency and the built NJOY executable
before marking the runtime installed. Setup also prepares reusable TARA/Numba
kernels on synthetic spectra and records the local cache in `.tara-local/numba-cache`
and `.tara-local/cache-receipt.json`. The managed Python selects a compatible
cache before imports for both command-line and graphical workflows. An explicit
Numba configuration takes precedence. TARA kernels outside its disk cache
still compile when first reached in each process.

Run the same setup command before starting new calculations to update TARA and
refresh the cache. Finish all existing calculations, close the application and
avoid concurrent setup calls before modifying a managed environment. Setup
reuses the Python environment and a verified NJOY build, and invalidates the
cache receipt before updating TARA. A missing or
incompatible cache falls back to normal Numba behavior. Keep the cache with its
original computer and runtime. Cache preparation uses synthetic inputs and adds
installation time. Scientific qualification uses separate production evidence.
Managed reuse checks the installed TARA commit and Python source hashes against
the distribution's installation records. New setups also record and check the
NJOY executable SHA-256. For older setups, compare the actual NJOY SHA-256
against the external validation receipt when qualifying the runtime. Compare
the current dependency freeze with `requirements-installed.txt` as part of the
same qualification. Runtime verification uses the recorded installed commit
without contacting GitHub. If a TARA update fails, its receipt remains incomplete;
rerun setup in place before using the managed Python for any calculation. A failed
initial installation or missing/changed NJOY requires moving `.tara-local` aside
before setup. An older installation without a recorded NJOY checksum may be reused
unchanged but must be rebuilt before an update. If cache preparation fails after
runtime verification, rerun setup in place. The script never deletes an existing
runtime. The directory is ignored by Git and should
not be shared or moved to another machine as an installed environment.

### Input lifetime

Keep the dataset and base ENDF immutable during each request. Export compares
the dataset digest at the start and end of dataset use. The staged route binds
generation to the selection plan and validation/publication to the generated
file hashes. ACE checks its first sample and the base ENDF during conversion and
again when accepting the receipt. Staged packaging uses that accepted receipt
and the generated tapes. Digest checks compare observed bytes at these
boundaries. They cannot detect a change that is fully reverted between checks.

### Local graphical execution

Obtain the published graphite development dataset at `materials/graphite.h5`
and a compatible C-12 base neutron ENDF file. Neither input is downloaded by
setup. The base file remains an explicit launch argument:

```bash
python -m tara_samples.local.launch --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff
```

The launcher automatically uses the managed Python interpreter and built NJOY
when available. No activation is needed. If you prefer your own compatible
TARA installation, activate it and use `--active-env` (and `--njoy /path/to/njoy`
if needed). Without a managed installation, the launcher uses the current
Python environment. These two alternatives require Python 3.13 or newer. The automated installation is not yet qualified on native
Windows or macOS; existing compatible environments can still use the launcher.

After selecting the scientific runtime, the launcher checks its Python version
(3.13 or newer),
NumPy, PyTables, the installed TARA distribution and the specific APIs required
by the NJOY export, the NJOY executable, the readable graphite HDF5 file and the
base neutron ENDF file before opening the browser. To check the environment
without starting the server or a calculation:

```bash
python -m tara_samples.local.launch --check --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff
```

Missing prerequisites produce actionable errors and a nonzero exit code. Prepare
or update TARA from official `main` before launching. The check does not install dependencies,
run NJOY, qualify the dataset, or establish native numerical compatibility.

The launcher binds to `127.0.0.1` on a free port, prints its URL and attempts
to open Chrome, Edge or Chromium in a dedicated application window with a
disposable profile (Windows Chrome or Edge under WSL). If no dedicated
window is available, the launcher attempts to open the default browser.
If browser opening is unavailable, the server remains running; paste its
printed URL into a browser. Use `--no-browser` on a headless machine,
`--port 8000` for a fixed port, or `--njoy /path/to/njoy` for a custom NJOY
executable. Top-level links to the local interface are accepted, but
cross-origin API access is rejected and requests require the local session token.
It accepts one active calculation at a time; it does not dispatch GitHub
workflows. The browser receives actual stage updates and percentages of
completed ENDF files. With multiple workers the ACE check can run during
generation; the validation stage verifies all results before publishing. A failed
request does not expose a downloadable archive. Only the latest request is
available through that launcher's API. Completed validated ZIPs remain under
`output/local-requests/<request-id>/endf-samples.zip`; the browser can also save
a copy. Generated intermediate files are cleaned up. The browser loads the
ZIP as a blob for download. The saved ZIP is also directly accessible on disk.
The interface displays elapsed time measured by the browser and the progress
reported by the execution backend; no completion-time estimate is calculated.
After successful publication, **Download evaluation ZIP** saves the validated
archive, and **Open scientific report** opens its existing `report.html` in a
new browser tab without extracting the ZIP. The browser view provides a download
link to the archived manifest while the local interface remains open. Allow
pop-ups if needed, or extract the ZIP and open `report.html` directly.
The interface is a prototype under development. Click **Close application**
when idle to stop the local server and close its dedicated application window.
Report tabs in its disposable browser session may close with that window.
Normal browser tabs opened as a fallback or manually must be closed manually.
Other browser sessions are not affected. The button does not cancel active
calculations. Press Ctrl+C in the terminal if needed; active work is allowed
to finish.
No external network access or GitHub authentication is needed for execution
once the required local inputs and dependencies are installed. The public
Pages website remains in simulation mode.

### Command-line export

Direct scientific Python usage and the export CLI require a compatible
scientific environment using Python 3.13 or newer.

The local interface and CLI both validate the requested count against the
available candidates and report a shortage if too few samples qualify. For
example, after managed installation on Linux/WSL, generate 100 stochastic
graphite samples from the repository root:

```bash
mkdir -p output
.tara-local/venv/bin/python -m tara_samples.export.generate_sample_endf graphite 293.6 100 output/graphite-100.zip \
  --seed 42 --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff \
  --njoy "$PWD/.tara-local/njoy-build/njoy"
```

Use a new ZIP filename and adjust the base file path to your own evaluation.
The local application and export CLI use [ensemble-based statistical selection](statistical-selection.md).
The seed reproduces calibration and clustering for the same dataset and runtime.
Each successful ENDF export contains N+1 tapes for N requested stochastic samples:
`samples/sample_0.endf` is the unperturbed reference (dataset sample ID 0), followed by
`samples/sample_1.endf` through `samples/sample_N.endf` in ascending selected dataset-ID order,
without zero padding. Extract the ZIP and open the root `report.html` in a browser
for a self-contained, printable scientific report, including actual selection and verification scope.
The root `manifest.json` preserves the
original `sample_id`, the sequential `export_index` and `file` for the separate
reference record and each stochastic sample, plus policy provenance and the
selection-plan checksum. All tapes pass backend-specific file and temperature
validation; the mandatory NJOY ACE spot check remains on the first stochastic
sample. With an existing compatible environment, use its Python and NJOY
executable instead.

### Parallel NJOY processing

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
a guarantee of optimal performance on every computer. On the prototype laptop,
six workers were fastest in the initial profiled runs; use `--n-jobs 6` for
an explicit comparison. Native equivalence and performance have been qualified for the graphite
configuration described below. Further changes require fresh qualification.
Use identical inputs, runtime, seed and thread settings, with no competing
benchmarks. Compare individual ENDF members and provenance rather than the
compressed archive itself. The local `Filter dataset` stage completes the
thermodynamic scan and releases its workers before the ENDF stage. The
separate GitHub Actions pilot retains its seeded random selection.

### Performance profiling and exact-output comparison

Use the [thermodynamic benchmark](thermodynamic-benchmark.md) to compare
worker counts and batch sizes on a personal computer and verify scientific
agreement across repeated runs.

Use `--profile PATH` on the NJOY export CLI to record a JSON sidecar after
successful export. Both the profile and ZIP must be new paths. Profiling is
opt-in and is not included in the ZIP or the GUI. Compare worker counts with
identical seeds, inputs and runtime, without running benchmarks concurrently:

```bash
mkdir -p output/profile
for jobs in 1 2 4 -1; do
  .tara-local/venv/bin/python -m tara_samples.export.generate_sample_endf graphite 293.6 100 \
    "output/profile/jobs_${jobs}.zip" --seed 42 --n-jobs "$jobs" \
    --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff \
    --njoy "$PWD/.tara-local/njoy-build/njoy" \
    --profile "output/profile/jobs_${jobs}.json" || break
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

Compare the existing benchmark archives without regenerating them:

```bash
python -m tests.samples_tests.compare_endf_bundles \
  output/benchmark_sequential/graphite_100.zip \
  output/benchmark_parallel/graphite_100.zip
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

### Prototype performance and reproducibility

Before statistical selection was integrated, the parallel ENDF stage was
qualified on an eight-core laptop using 100 graphite samples at 293.6 K with
seed 42. Automatic allocation selected ten workers. The timings below cover
that earlier workflow; the TH05 filter adds a separate computation stage.

| Implementation | Execution time | Speedup |
| --- | ---: | ---: |
| Original sequential | 140.19 s | 1.00× |
| Initial parallel | 64.79 s | 2.16× |
| Optimized parallel (automatic) | 59.98 s | 2.34× |

The optimized time is the mean of two unprofiled runs (58.96 and 60.99 s)
under controlled conditions. The observed reduction versus the original
sequential benchmark is 57.2%; versus initial parallel execution it is 7.4%.
These benchmarks were conducted at different times on the same laptop.
Earlier successive unprofiled automatic runs had a median of 95.95 s;
sustained workloads and other hardware may behave differently. Automatic
allocation is the standard, not a guarantee of optimal resource usage.

All four final qualification archives (two profiled and two unprofiled)
matched the sequential reference byte for byte for every ENDF member, with
identical sample IDs, ordering and checked scientific provenance. This
establishes equivalence for the tested configuration, not for every material
or temperature.

## Thermodynamic replay qualification

Run the opt-in test from the repository root with the current verified TARA runtime and
the published development dataset at `materials/graphite.h5`. Use
`.tara-local/venv/bin/python` for a managed runtime or the Python interpreter
from an active scientific environment on the compute node. The same test runs
on a laptop and within a scheduler allocation on one HPC compute node.

```bash
TARA_SAMPLES_NATIVE_THERMO=1 NUMBA_NUM_THREADS=2 python -m unittest \
  discover -s tests/samples_tests -t . -p test_thermodynamic_replay.py -v
```

Choose a thread count within the CPUs allocated to the test process. With one
thread the test compares scalar and batch thermodynamics. With two or more it
also requires identical batch results with one thread and the configured thread
count. It checks stored graphite IDs at 293.6 K and 600 K using heat capacity,
effective temperature, entropy, and zero-point energy in TARA's native units.
These are qualification features. The production selection policy is a separate
development task.

## Hosted testing and further development

The [GitHub Actions workflow](../.github/workflows/generate-endf.yml) remains
an independent remote testing facility for the graphite pilot (1–10 samples).
It is not the backend of the local application or public interface preview.

- [Materials and sampling](materials.md): material catalogue, HDF5 datasets and sampling basis.
- [MF 7 export](mf7-export.md): ENDF export, NCrystal and experimental writer.
- [Hosted runtime](../.github/runtime/README.md): GitHub Actions computational environment.

Current development priorities are official material datasets, thermodynamic
filtering and future architectural refactoring, including hardware-independent
CPU and memory management. Native Windows and macOS installation qualification
remains pending.

[Acknowledgments and funding](../README.md#acknowledgments-and-funding)
