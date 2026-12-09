# dataset_generation_with_tara — v0.6.1

Generate a compact, independent phonon spectrum dataset for each material.
The dataset contains the exact standardized reference, original stochastic
multipliers, mathematical configurations, domain boundaries and nuclear data
reconstruction parameters. New fixed-VDOS solid datasets also contain physical
reference thermodynamic properties and statistical summaries and histograms
of all accepted stochastic thermodynamic properties. They do not contain
individual perturbed spectra or per-sample thermodynamic properties.

Use a compatible TARA revision exposing the public `TaraSampler.stream_ensemble`,
`PhononSpectra.from_standardized`, `TaraSampler.reconstruct_sample` and
`TaraSampler.reconstruct_batch` interfaces. The workflow uses TARA's own numerical
operators and nuclear data engines; there is no duplicate sampler.
Reference and ensemble thermodynamic characterization follow TARA `main` and its
native batch and physical unit conventions. The coordinated upstream dependency
policy replaces the fixed version allowlist; native physical-identity and replay
qualification still check the scientific contract.
Local tests exercise real TARA spectrum replay and format reconstruction;
live NJOY and NCrystal acceptance checks remain mandatory on the target HPC.

## Layout and configuration

```text
hpc/
  dispatch_manual.sh
  launcher.sh
dataset_generation/
  __init__.py
  create_dataset.py
  dataset_parameters.py
  sampling_parameters.py
  workflow/             # configuration, material inputs, production, streaming
  sampling_engine/      # case construction, selection, duplicate index
  analysis/             # physical thermodynamics and ensemble statistics
  persistence/          # HDF5, replay, manifests, publication, temporary storage
  acceptance/           # integrity and scientific checks
  backends/             # TARA, LEAPR and NCMAT adapters
  reporting/            # performance, validation and provenance
  common/               # shared identifiers
docs/generator-architecture.md
source_materials/
  material.toml           # commented example, not a production input
  graphite/
    graphite.toml
    tsl_graphite.leapr
    tsl_graphite.ncmat
generated_materials/
  manifest.json
  graphite.h5
validation_report/
  graphite.txt
performance_report/
  graphite.txt
  summary.csv
tests/generator_tests/
  fixtures/
  integration/
  native/
  unit/
  verify_refactor.py
```

See [the architecture guide](generator-architecture.md) for responsibility boundaries.
The former flat `dataset_generation` module paths have been removed; Python
callers must use the corresponding responsibility-based implementation paths.
The entry point and both Python configuration files now live inside
`dataset_generation/`. Edit those files in place. From the repository root,
run the generator or its read-only preflight with:

```bash
python -m dataset_generation.create_dataset
python -m dataset_generation.create_dataset --check-inputs
```

All existing CLI options, configuration values, repository-relative data paths
and the HDF5 schema are unchanged. The former root-level script invocation
and flat Python configuration imports are no longer supported.

Move original LEAPR/NCMAT files from `materials/<material>/` to
`source_materials/<material>/` and add `<material>.toml`. Do not move or delete existing HDF5 files.
Production creates `generated_materials/` after successful preflight.
`--check-inputs` is read-only. `--manifest-only` creates an empty catalogue if
the generator output directory does not yet exist. Both write paths reject
destinations that resolve into the public `materials/` collection, including
aliases. Production publishes one `generated_materials/<material_id>.h5` per
selected material. Existing v0.3.x material directories and
HDF5 pairs are left untouched and ignored by the new catalog. Regenerate
from the original sources to create schema-6 datasets; there is no automatic
conversion of legacy physical perturbation records into original multipliers.
Archive or move legacy outputs manually after confirming the new run succeeds.

### Material-oriented input organization

Use Python 3.11 or newer with NumPy and PyTables for catalogue-only use.
Native generation uses a qualified Python 3.13+ TARA, NJOY and NCrystal
environment prepared from the latest official TARA `main` revision. Place authorized local source evaluations and material settings
under the ignored `source_materials/` tree. Each material lives at
`source_materials/<material>/`, with one `<material>.toml` alongside one LEAPR
and/or one NCMAT input. Copy the [commented configuration template](../source_materials/material.toml)
into the material directory and complete the required reference fields. The
root template is never a production input. Only the root template is published;
actual material configurations and source evaluations remain local. Existing
per-material `material.toml` files remain supported; rename them to
`<material>.toml` without changing their contents. Having both names in the
same directory is an error (except when the identifier itself is `material`).
The reference library is selected in the TOML file, independently of the
directory name and input format.

```toml
[material]
material_state = "solid"
atom_label = "C"
nuclear_data_library = "JEFF-4.0"
reference_format = "ncmat"

[material.source_libraries]
ncmat = "JEFF-4.0"
leapr = "ENDF/B-VIII"

# Optional; illustrative overrides, not graphite recommendations.
# [sampling]
# n_samples = 2_000_000
# max_energy_shift_mev = 3.0
# freeze_origin = true
# [sampling_provenance]
# basis = "experimental_information"
# scientific_justification = "Reference to supporting scientific evidence"
```

Set `SELECTED_MATERIALS` to `None` for all materials, a material name
(e.g. `"graphite"`), or a list/tuple of material names. Automatic discovery
sorts names; explicit selections preserve order. Duplicate names are rejected.
Only selected configurations are loaded. All selected materials must specify the
same active reference library, checked before sampling or engine initialization.
The auxiliary reconstruction source may come from another library, provided
its attribution is explicit. Both graphite inputs remain in their original
location; the NCMAT input is still the selected reference. The LEAPR input
identifies ENDF/B-VIII in its embedded evaluation label; no subrelease is inferred.
Outputs retain the material name (`graphite.h5` and `graphite.txt`). A later run
for another library replaces the selected material's existing dataset only after
validation, under the existing publication policy. Archive outputs separately
if retaining datasets from multiple libraries. Unselected outputs are not changed.

### Material configuration fields

No centralized `MATERIAL_PARAMETERS` dictionary is needed. Older external
flat-layout configurations remain supported as a migration compatibility path;
new evaluations should always use TOML.

`material_state`, `atom_label` and `nuclear_data_library` are mandatory.
`reference_format` defaults to None (automatic only if a single input is
available). Both formats require an explicit choice of `leapr` or `ncmat`.
Solid sampling has no `temperature_k`; it uses a fixed physical VDOS at all
finite positive calculation temperatures, subject to native engine limits.
If a LEAPR source contains distinct reference blocks, specify its source card
with `reference_temperature_k` (also when LEAPR is only a reconstruction source).
This label is not a sampling or calculation temperature. Liquids retain an
explicit positive `temperature_k` and `secondary_label` (defaults to None,
with the previous `secondary` label for LEAPR liquids), but production
rejects liquids until their temperature-dependent workflow is qualified. The former
`engine` configuration argument is replaced by `reference_format`; engine
availability follows from complete reconstruction parameters. If the source
inputs come from different libraries, use `[material.source_libraries]`, e.g.
`leapr = "actual-other-library"` in that table for a non-reference LEAPR input. The reference library must match `nuclear_data_library`.
For TOML configurations, every non-reference input must have an explicit
library declaration, even when it belongs to the selected library. The selected
reference defaults to `nuclear_data_library`. No library is inferred from filenames. Unset libraries, ambiguous
or missing sources, duplicate or unsafe directory names and unsafe output
paths are rejected before sampling.

The existing graphite sampling settings in `dataset_generation/sampling_parameters.py` are the
project's general exploration defaults, not measured physical uncertainties.
For routine generation, select materials and set `N_SAMPLES`; no material-specific
sampling settings are required. When scientific knowledge becomes available,
use the optional `[sampling]` and `[sampling_provenance]` tables. For example
(illustrative, not a recommended material constraint):

```toml
[sampling]
max_energy_shift_mev = 2.0
[sampling_provenance]
basis = "experimental_information"
scientific_justification = "Reference to supporting scientific evidence"
```

Supported override keys are `max_energy_shift_mev`, `max_amplitude_shift_pct`,
`grid_partition_method`, `manual_energy_ranges` (in eV),
`automatic_partition_prominence_pct` and `domain_splitting_strategy`.
For manual domains, supply both `grid_partition_method = "manual"` and the
`manual_energy_ranges` override when the general defaults use automatic domains.
Unspecified parameters inherit the general defaults. Operational settings and
random seeds remain global. Candidate counts (`n_samples`) and acoustic
anchoring (`freeze_origin`, a boolean or array of distinct booleans) may also
be overridden per evaluation. Material-specific bounds are uniform across active
domains for now; domain-dependent amplitudes/shifts are not implemented.
The manifest records `sampling_configuration` (type, basis, justification and
explicit overrides) from the HDF5 provenance, so refreshing the manifest never
relabels older datasets. Existing schema-6 files without this field retain
unknown configuration provenance (the field is omitted). The material-specific
metadata format is provisional and may evolve as knowledge becomes available.
Effective numerical sampling parameters are still stored in HDF5 case metadata.
The two obsolete output filename
settings are removed; filenames now follow the material identifier.

### Scientific environment preparation (laptop and HPC)

Before starting a new generation campaign, prepare or update TARA from official
`main` using [managed setup](project.md#local-installation), or activate your
isolated scientific Python environment and update it explicitly on the laptop or
HPC login node with network access. Finish running calculations and queued jobs
using that environment before changing it. For an active environment:

```bash
(
    set -euo pipefail
    revision="$(git ls-remote --exit-code https://github.com/AitorBengoechea/TARA.git refs/heads/main | cut -f1)"
    [[ "$revision" =~ ^[0-9a-f]{40}$ ]]
    python -m pip install --upgrade --force-reinstall "tara[plot] @ git+https://github.com/AitorBengoechea/TARA.git@$revision"
    python -m pip check
    python - "$revision" <<'PY'
import json
import sys
from importlib.metadata import distribution

installed = json.loads(distribution("tara").read_text("direct_url.json") or "{}")
if installed.get("vcs_info", {}).get("commit_id") != sys.argv[1]:
    raise SystemExit("Installed TARA does not match the resolved main revision")
print("Installed TARA commit:", sys.argv[1])
PY
)
```

This explicit refresh may reinstall dependencies. The managed setup instead reuses
a verified current environment. Keep the environment unchanged for the duration
of a calculation, including queued HPC jobs; neither the dispatcher nor the Slurm
launcher installs packages. Select the prepared interpreter with `TARA_PYTHON`
if needed. The generation provenance records the installed revision and source
fingerprints. Activate the prepared TARA installation (including NCrystal,
endf-parserpy and the native dependencies required by the selected engines).
For NJOY, make `njoy` available on PATH or set `TARA_NJOY_EXEC` to the actual
executable path. Liquid NCrystal export additionally requires the compatible
Liquids plugin and the capture-adapter build environment expected by TARA.
Submit as before:

```bash
bash hpc/dispatch_manual.sh
```

The dispatcher uses `--check-inputs` before submission. It checks effective
settings, input discovery, TARA sampling configuration and replay capability,
and validates the selected standardized reference VDOS for every material.
Before the first material is sampled, the Python production command also
checks the audited TARA thermodynamics capability, required native imports and
NJOY executable, then verifies each material's auxiliary inputs, reference
mass, sampling cases and batch allocation limit. These production checks use
the resolved per-material seeds and release the prepared reference before
moving to the next material. Both preflight and generation require finite, nonnegative
VDOS values on a strictly increasing zero-origin grid and unit trapezoidal
area (absolute tolerance 1e-12). Disabling automatic normalization does not
exempt a spectrum from this unit-area requirement. Generation revalidates the
loaded reference before sampling. No additional acoustic-shape constraint is imposed. `TARA_PYTHON` can
select an interpreter as before.
One Slurm job processes the selected materials sequentially. Existing
outputs are not replaced while sampling. The existing job time limit
applies to sampling plus acceptance checks for all selected materials.

## Reconstruction and acceptance checks

The adapter extracts the native reconstruction parameters for every supplied
input format. A single input supplies its native engine only; no missing
crystal structure, scattering parameters or calculation grid is invented.
For two inputs, the configured material state, target species and principal
species fractions are checked; this is not a claim that the two source
models are physically equivalent. Engine-specific parameters are retained.

- LEAPR parameters include run controls, material and scatterer cards,
  alpha/beta grids, the selected source block's grid spacing and size,
  translation and structure-factor settings, and original oscillator metadata.
  The selected source density is not retained. The stored spectra describe
  the full vibrational distribution: original discrete modes are represented
  in the sampled continuum (ND=0 on export), not added a second time. Their
  combined vibrational weight is retained, independently of translation.
  TARA's serializer resamples on the appropriate LEAPR grid and extends its
  upper support as required. The output deck uses tape24 for TARA's NJOY
  processor and a new description rather than copying the old evaluation's
  description. For fixed-VDOS solids the stored block is independent of the
  calculation temperature; its original temperature label is retained as provenance.
  Legacy and liquid LEAPR blocks retain their sampling-temperature restriction.
- NCMAT parameters contain the format version, species fractions, material
  configuration (including relevant `NCRYSTALMATCFG` directives) and structured
  section records for lattice, atomic positions, material properties, other
  species' unperturbed dynamics and custom sections. The target VDOS arrays
  are removed. A new complete input is rendered with TARA's prepared regular
  VDOS grid from the selected sample. TARA's existing NCrystal batch exporter
  handles solid and supported CUSTOM_LIQUIDS calculations. Global custom VDOS
  arrays with ambiguous species ownership and unsupported secondary LEAPR
  temperature loops are rejected rather than silently discarded.

The exact engine-specific contracts are implemented in
`dataset_generation/backends/` (with the main adapter in `tara.py`). No new public utilization API or
production ENDF collection is provided.

The workflow stages every selected material's compact HDF5 file on the
output filesystem. For each material and available engine, one random
stochastic sample ID is selected reproducibly before sampling, independently
of the sampling RNG. The reference (ID 0) is additionally checked by every
available engine, separately from the stochastic selection.
The original physical
spectra for those selected IDs and the first sample of every sampling case
are retained in memory as comparison targets (at most one per engine plus
one per case, without duplicate IDs). A copy of the standardized reference
arrays and original energy-origin flag is also retained. After all sampling
finishes, the acceptance stage reopens the staged HDF5 files and checks exact
agreement with that reference before stochastic replay or engine calculations.
It restores the reference with `PhononSpectra.from_standardized` and calls TARA's public
`reconstruct_sample` with the stored case configuration and multipliers.
The physical support lengths must match. Energy coordinates must agree with
rtol=1e-12 and atol=1e-14 eV, densities with rtol=1e-12 and atol=1e-12 eV^-1.
Every case is checked before the engine acceptance checks for that material.
A mismatch blocks publication. Each available engine calculates ENDF for
reference ID 0 (read from HDF5) and its selected stochastic ID. No original
source paths or in-memory comparison spectra are used as reconstruction or
calculation inputs. The adapter must
reconstruct a complete input from the stored parameters and replayed spectrum,
run the calculation at the independent `--validation-temperature-k` value
(default 293.6 K for fixed-VDOS solids; legacy/liquid datasets use their stored
sampling temperature), and return an ENDF-6 file
within a temporary work directory. Validation uses TARA's `EndfValidator` to parse
MF 7 MT 4 and its `read_tsl_temperatures` reader to verify the requested
calculation temperature is encoded at ENDF numerical precision. The terminated
section and basic record structure are also checked; this is not a full
nuclear-data or numerical validation. Temperature selection and interpolation
are unchanged. Acceptance results and selected sample IDs are written to the
console and to one text report per material in the project-root directory
`validation_report/` (outside `generated_materials/`), for example `validation_report/graphite.txt`.
Each selected material’s report is overwritten during acceptance; reports for
unselected materials are retained. The reports record the execution date, generator
provenance, integrity counts, numerical replay, engine results and individual
material acceptance status. They are ignored by Git and do not certify subsequent
publication, which requires all selected materials to pass. Preflight or sampling
failures before acceptance do not refresh the reports. Temporary calculation products are removed. No
validation results are written to HDF5 or the manifest. Reference physical
thermodynamic values (not validation results) are persisted as described below.
Acceptance checks their stored structure, units, provenance and presence for
new solid datasets, and includes the values in the validation report.
New solid production also requires the ensemble thermodynamics group and
its metadata flag. Acceptance checks the accepted population, property units,
statistics, percentile and temperature grids, relative consistency and
histogram coverage. The validation report records the ensemble acceptance
result; it does not independently recalculate every stochastic thermodynamic
value from replay.

Production performance reports are written separately to `performance_report/`:
one text file per selected material and `summary.csv` for the latest run.
They include reference characterization and write/readback timings, plus
`ensemble_thermodynamics`, `ensemble_property_store`, `ensemble_statistics`,
`ensemble_histograms` and `ensemble_characterization_write`. Stage
timings are inclusive; parent and child timings must not be added together.
Peak RSS is a cumulative Python process high-water mark, excluding child
processes. These reports are ignored by Git.

A failure prevents publication of every new dataset from the run. After
all checks succeed, each single HDF5 file is replaced atomically and the
manifest refreshed. Normal publication errors trigger rollback of all files
replaced by the run. Multiple material files and the catalog cannot be
atomically replaced together: do not run concurrent jobs writing the same
root. Process crashes or filesystem failures during rollback are outside this guarantee.
Unselected, previously published materials are not recalculated or tested
in a new run. Logs remain in `hpc/slurm_logs/`.

## Sampling and storage (schema 6)

`N_SAMPLES` is the total stochastic candidate count per material, across its sampling
cases; reference ID 0 is separate. Each material has its own dataset ID.
The shipped configuration requests 1,000,000 candidates, ±5 meV and ±5%.
For a pilot, explicitly reduce `N_SAMPLES` (for example to 1,000, provided
every case can receive at least one candidate). The systematic
sweep uses TARA's full automatic partition and native Top-K counts 2 through
P−1, where P is the number of reference domains. With independent domains,
case sample counts use a hybrid allocation: half of the total is divided
equally across cases, and half in proportion to the number of domains (and hence
the number of independent perturbation variables). Largest-remainder integer
allocation of the combined quotas preserves the total and assigns at least one
sample to each case. With 25 domains and one million samples, the two-domain
case receives 23,920 samples and the full partition receives 59,414 samples;
other strategies retain equal allocation across cases. Both acoustic-anchor
settings can be requested with `(True, False)`. This allocation is a coverage
heuristic, not a physical probability model. The candidate case configurations are retained in `candidate_cases_json`;
case configurations under `/samples` describe the accepted counts. Replaying a dataset generated with the previous
equal allocation requires the original software version or stored case configurations.
Before compressing a topology block, the generator compares each standardized candidate against the reference and all previously accepted candidates for the same material. All ten thermodynamic descriptors must match within a symmetric relative tolerance of 1e-8 for rejection (thermal calculations at 293.6 K). The first accepted member of each matching neighbourhood is kept. There are no replacement draws: `N_SAMPLES` and the hybrid allocation describe candidates, not retained counts. Empty cases are omitted; an entirely empty stochastic ensemble is not published. Stored IDs remain contiguous for compatibility with schema 6. The manifest records candidate, accepted and rejected counts and validation criteria; HDF5 additionally preserves original case configurations and retained ENDF acceptance IDs. For ENDF acceptance, a seeded candidate position is selected; if rejected, the next survivor is used, wrapping to the first survivor if needed. The index is temporary; descriptors are not stored.

For production, `RANDOM_SEED = None` draws a separate 32-bit seed from OS
entropy for each material. Its effective integer value is saved as `random_seed`
in HDF5 metadata and used for acceptance sample selection. For validation or
retrospective replay, set `RANDOM_SEED` to that integer (0 to 2**32−1) and use
the same reference, scientific settings and software versions. When replaying
multiple materials with different recorded seeds, run each material separately.
Monte Carlo now seeds TARA's legacy NumPy stream per case and restores its
previous state; Latin hypercube uses TARA's own seeded design. Matching
partition seeds are retained across anchor settings (identical design when
case sizes match). `BATCH_SIZE` controls the numerical work, not the design.

### Published HDF5 contract

Each file has root attributes `schema_version = 6`, `dataset_id` (an opaque
identifier for this generation, not a material version), and `metadata_json`
(a JSON string containing material and scientific provenance). The structure
is:

```text
generated_materials/graphite.h5
  /reference
    energy_ev                      float64, (n_points,)
    density_per_ev                 float64, (n_points,)
    @sample_id = 0
    @original_starts_at_zero       bool
    /thermodynamics                present in new fixed-VDOS solid datasets
      temperatures_k              float64, (4,)
      /temperature_independent     six scalar float64 datasets
      /temperature_dependent       six float64 datasets, each (4,)
  /ensemble/thermodynamics         present in new fixed-VDOS solid datasets
    temperatures_k                 float64, (4,)
    percentiles                    float64, (13,)
    /temperature_independent      six property groups
    /temperature_dependent        six property groups, each with t_0000..t_0003
  /reconstruction
    /njoy/parameters_json          uint8 UTF-8 JSON, if available
    /ncrystal/parameters_json      uint8 UTF-8 JSON, if available
  /case_index                      structured HDF5 table
  /samples/case_000001
    config_json                    uint8 UTF-8 JSON (TaraConfig)
    generation_json                uint8 UTF-8 JSON (EnsembleGeneration)
    @evaluation_mode = stochastic
    /block_000000
      sample_id                    int64, (n_rows,)
      boundaries_ev                float64, (n_domains, 2)
      spatial_multipliers          float64, (n_rows, n_columns)
      amplitude_multipliers        float64, same layout, if independent
      @n_domains
      @first_sample_id
      @stop_sample_id
    /block_000001 ...
  /samples/case_000002 ...
  /candidate_cases_json            uint8 UTF-8 JSON (candidate case metadata)
  /tara_source_manifest_json       uint8 UTF-8 JSON
```

The `@` notation denotes HDF5 attributes, not child arrays. Case numbering
starts at 1 (six digits); block numbering starts at 0 (six digits). Sample
IDs are positive, contiguous within the material and unique across cases.
The reference is ID 0, not included in the stochastic count. `/case_index`
contains `case_id`, `first_sample_id`, `stop_sample_id` (exclusive),
`n_samples`, `n_domains` (-1 for varying counts), `freeze_origin`,
`partition_role`, and `random_seed`. Blocks carry their half-open ID ranges
and domain counts as attributes. The local row for an ID is the ID minus
that block's first ID. Preserve IDs when selecting samples.

Multiplier values are dimensionless, normally in [-1, 1]. The physical
energy shift in meV equals the spatial multiplier times the case's
`max_energy_shift_mev`; the requested amplitude shift in percent equals the
amplitude multiplier times `max_amplitude_shift_pct`. Independent domains
use one column per domain. TARA's `random_group` representation can use one
column shared by all domains. A coupled state omits `amplitude_multipliers`;
reuse the spatial state by passing `None` to TARA. Independent cases must
contain the amplitude array. The arrays are stored losslessly (float64,
zlib level 4, shuffled, Fletcher32 checksum); no physical shift conversion
or expansion is performed. Domain boundaries are authoritative, including
any gaps. No per-sample energy grids, density arrays or support lengths are
stored, because TARA reconstructs them when required.

The reference arrays are the exact standardized data used during generation,
not the raw source spectrum. Restore them with
`PhononSpectra.from_standardized(energy, density, original_starts_at_zero=...,
normalized=metadata["auto_normalize_reference"])`; do not preprocess or
renormalize them again. To replay a case, pass the decoded `config_json` to
`TaraConfig(**config)` and initialize `TaraSampler` with this config, restored
reference, and `amplitude_method` and `spatial_method` from `generation_json`.
Pass the stored block boundaries and multiplier row to `reconstruct_sample`,
or multiple rows sharing a block to `reconstruct_batch`. The batch result's
`sample_lengths` identify each row's physical support. Use the public TARA
API and do not rerun stochastic generation. Numerical equivalence, not
cross-platform bitwise equality, is the supported target.

The engine-specific `/reconstruction` groups retain complete structured
input parameters and unchanged non-target dynamics. Source filenames,
SHA-256 fingerprints and nuclear data library identifiers are recorded in
`metadata_json`; original source file bytes and paths are not retained.
New solid metadata records `temperature_model="fixed_vdos"` and the reference
VDOS block label when applicable, without a sampling temperature. The ENDF
acceptance temperature is reported in the external validation report only.
Liquid metadata retains its sampling temperature and selected LEAPR temperature. TARA's installed version
and VCS revision (when available), Python, NumPy, SciPy, Numba, pandas and
PyTables versions are recorded. `/tara_source_manifest_json` fingerprints
Python files in the imported TARA `core` and `input_output` packages. The
standalone generator's SHA-256 covers all Python modules recursively under
`dataset_generation/`, including its entry point and both parameter files,
and the co-versioned shared implementation.
Software provenance is collected once per generation run and included in each
material dataset; material input hashes and settings are still recorded
individually. Do not edit the generator, its configuration or TARA during a
production run.
The generator software version (`dataset_generation.__version__`) is recorded
as `generator_version` in `metadata_json`, independently of the HDF5 schema
version and TARA version. Older schema-6 datasets without this field remain
readable.
Use a compatible TARA version for replay, and check its numerical behavior
when changing implementations or dependencies.

### Reference thermodynamics

New fixed-VDOS solid datasets contain 30 physical values under
`/reference/thermodynamics`, calculated once for reference sample ID 0.
`temperatures_k` is `[293.6, 600, 900, 1200]` in K. Each property and the
temperature array have a `unit` attribute. Temperature-independent values
are scalar float64 datasets; temperature-dependent arrays are float64 with
one entry per temperature in that order.

| Dataset name | Unit | Temperature dependence |
|---|---|---|
| `zero_point_energy` | `meV/atom` | Independent |
| `moment_minus_2` | `meV^-2` | Independent |
| `moment_minus_1` | `meV^-1` | Independent |
| `moment_1` | `meV` | Independent |
| `moment_2` | `meV^2` | Independent |
| `log_moment` | `meV` | Independent |
| `cv` | `J/(mol*K)` | Dependent |
| `entropy` | `J/(mol*K)` | Dependent |
| `internal_energy` | `kJ/mol` | Dependent |
| `msd` | `angstrom^2` | Dependent |
| `free_energy` | `kJ/mol` | Dependent |
| `teff` | `K` | Dependent |

The native TARA batch calculator is used with the unit-normalized,
direction-averaged atomic VDOS under the harmonic fixed-VDOS approximation.
Extensive vibrational quantities refer to three modes per sampled atom;
molar values refer to one mole of sampled atoms, not formula units. The
logarithmic moment is a geometric-mean energy; MSD is one-dimensional.
Heat capacity is at constant volume. The temperatures are calculation
conditions, not claims about material stability. The atomic mass comes
from the selected reference's NCrystal AtomData or LEAPR principal-scatterer
AWR multiplied by the neutron mass in amu, not an auxiliary library.
Positive-origin spectra use TARA's Debye continuation and normalization
for the calculation without altering the stored reference arrays.

The thermodynamics group attributes include `sample_id`, `atom_label`,
`mass_amu`, `mass_source`, `reference_format`, `tara_version`, `model`,
`vdos_basis`, `molar_basis`, `msd_convention`, `debye_continuation_applied`
and `integration_area_before_normalization`. Source file identity remains
in root `metadata_json`. New characterized files set
`has_reference_thermodynamics=true` in that metadata. Readers must allow
older schema-6 files without this group or flag. A file requiring the group
must pass characterization storage checks before publication. Schema 6,
reference arrays, stochastic multipliers and replay conventions are unchanged.
The manifest layout is unchanged. Individual stochastic thermodynamic
properties are not persisted; the existing duplicate-detection descriptors
and acceptance criteria remain unchanged.

### Ensemble thermodynamics (v0.6.1)

For fixed-VDOS solid production, the same 30 physical quantities and units
listed above are evaluated for all accepted stochastic samples. The population
excludes reference ID 0 and rejected duplicates, and each accepted row has
equal weight. Values are accumulated in accepted sample-ID order. For
zero-origin normalized rows, the existing ten duplicate-detection descriptors
are reused with the physical unit conversions and actual sampled species mass;
free energy and effective temperature at 293.6 K are derived from the
corresponding physical quantities. Remaining temperatures use TARA native
batch calculations. Positive-origin rows use the full native calculation after
the same Debye continuation and normalization as reference characterization.
The duplicate-detection tolerance and selection policy are unchanged.

For each property and temperature, the persisted population statistics are
mean, standard deviation, variance (ddof=0), skewness, excess kurtosis,
minimum, maximum, median and empirical percentiles. Percentiles use NumPy's
linear interpolation (Hyndman–Fan type 7), at levels
`0.1, 1, 2.5, 5, 16, 25, 50, 75, 84, 95, 97.5, 99, 99.9` percent.
Constant populations (including a singleton) have zero variance and standard
deviation and undefined skewness and excess kurtosis. The latter are stored
as NaN with a `defined=false` attribute, not as zero.

For finite, nonconstant populations with a positive standard deviation, its
square can correctly round to zero at float64 precision. Such populations
retain their defined moments and nondegenerate histogram. Overflow and
nonfinite results remain errors.

Relative percentage deviations use `100 * (sample - reference) / abs(reference)`.
When the reference is exactly zero, no relative distribution is defined;
no relative statistics or relative histogram edges are stored. No nonzero
reference is thresholded to zero. Nonfinite observations are rejected, not
silently dropped. Statistics and edges use float64; histogram counts use int64.

Each nonconstant population has 200 equally spaced physical bins spanning
its observed minimum to maximum. Bins are left-closed and right-open except
for the final bin, which includes the maximum. Relative edges are obtained
by transforming the physical edges; the counts are shared. Constant
populations are stored as a point mass (one count and two identical edges),
not as a finite-width density. Counts sum to the accepted sample count.

The group `/ensemble/thermodynamics` stores `accepted_samples` and the
population, weighting, statistical, histogram, relative-deviation and
precision conventions as attributes. The `temperatures_k` and `percentiles`
arrays define the temperature and percentile grids. Property names are the
same as in the reference table. Independent properties have a direct property
group; dependent properties have `t_0000` through `t_0003` child groups with
a `temperature_k` attribute matching the grid order. Each such property group
has `unit` and `relative_available` attributes and contains:

```text
physical/
  mean, std, variance, skewness, excess_kurtosis
  minimum, maximum, median
  percentile_values
relative/                         # same statistics, only if reference != 0
histogram/
  counts                          # int64
  physical_bin_edges              # float64
  relative_bin_edges              # float64, only if reference != 0
  @degenerate
  @n_bins
```

All statistic arrays except `percentile_values` are scalars. Each array has a
`unit` attribute: variance uses the square of the corresponding unit,
standardized moments and counts are dimensionless (`1`), and relative
statistics use percent (or squared percent for variance). The reference value
is read from `/reference/thermodynamics`, rather than duplicated in every
ensemble group. New solid datasets set `has_ensemble_thermodynamics=true`
in root `metadata_json`. Older schema-6 files may omit the group and flag;
new solid production requires both. Individual property rows are temporary
and are not published. Bivariate visualization and nonlinear dependence
characterization are outside v0.6.1.

### Memory during generation

TARA streams numerical batches after drawing each complete topology-level
stochastic design, preserving Latin hypercube stratification. The generator
writes each compact multiplier block once and retains copies of only the
acceptance spectra. No full case density matrix is assembled.
`MAX_BATCH_MATRIX_MIB` (default 1024; `None` disables the limit) guards the
estimated float64 density allocation for one numerical batch, not total
process memory. It replaces `MAX_CASE_MATRIX_MIB`; older schema-6 datasets
retain their original provenance. Allow additional memory for complete
stochastic multiplier matrices, numerical operators and I/O buffers. Reduce
`BATCH_SIZE` if necessary; this does not change the stochastic design.

For ensemble thermodynamics, a temporary column-major memory-mapped
float64 matrix reserves `8 * N_SAMPLES * 30` bytes on the staging filesystem
per material (using the effective material candidate count). Only accepted
rows are populated. For 10,000, 100,000, 1,000,000 and 10,000,000 candidates,
this is respectively 2.4 MB, 24 MB, 240 MB and 2.4 GB in decimal units.
Reservation is checked before use; insufficient storage fails generation.
Allow additional disk space for staged HDF5 files and existing published
outputs. Aggregation processes one property column at a time; the mapping,
operating-system page cache, column work arrays and duplicate index still
require memory. The temporary file is removed on normal exit or handled
failure; it is not a persistent or crash-recovery dataset.

## Material catalog

`generated_materials/manifest.json` is derived exclusively from direct, non-hidden,
non-symlink schema-6 `*.h5` material files. The filename stem is the material
identifier. It does not
read `source_materials/`, source file hashes on disk, or current material
configuration and does not import TARA. Refresh it without sampling:

```bash
python -m dataset_generation.create_dataset --manifest-only
```

Each entry contains `material_id`, `n_samples`, `has_reference`,
`reference_format`, `available_engines`, `material_state`, `atom_label`,
and `nuclear_data_library`. New fixed-VDOS solids include `temperature_model`
and omit `sampling_temperature_k`; legacy schema-6 and liquid entries retain
their sampling temperature. Schema 6 retains its existing stochastic array
layout; reference and ensemble thermodynamics groups are additive extensions. Consumers
must support the optional temperature field. There is no manifest
schema version or per-material version. `available_engines` is a sorted list
of engine names with reconstruction parameter groups. `n_samples` counts accepted stochastic samples and excludes
the reference. Malformed or legacy-schema files are logged and excluded;
old material subdirectories are ignored. Catalog checks cover HDF5 identity,
schema, reference, case index, topology and multiplier dimensions, sample-ID
endpoints and reconstruction group presence. They do not reconstruct every
spectrum or scan every multiplier or sample-ID value.
The original inputs may be removed after successful generation without
invalidating the catalog. The manifest is atomically replaced.

## Validate a new public dataset

Historical schema-6 files remain readable, but new or replaced public materials
must satisfy the complete current fixed-VDOS solid production contract. Before
transferring an accepted file to `materials/`, run (in a NumPy, SciPy and PyTables
environment):

```bash
python -m dataset_generation.persistence.publication_validation generated_materials/graphite.h5
```

This read-only gate checks the current schema, all stored sample IDs and
multipliers, required reference and ensemble characterization (including
histograms and population counts), and recorded provenance. It fails on an
incompatible or incomplete candidate without modifying the HDF5 or catalogue.
It does not run TARA, replay spectra, or replace native generation acceptance.
Do not relabel or add synthetic characterization to a historical file to pass it.

## Development and local Git

Run `python -m unittest discover -s tests/generator_tests -t . -v` in the updated TARA environment.
The suite is organized into `tests/generator_tests/unit/`, `tests/generator_tests/native/` and
`tests/generator_tests/integration/`, with shared fixtures in `tests/generator_tests/fixtures/`.
The refactoring equivalence utility `tests/generator_tests/verify_refactor.py` compares a
baseline and current checkout using controlled graphite generation; consult
its `--help` for the supported options. It is separate from the regression
suite.
The tests use real PyTables files, actual TARA spectrum generation and
single/batch replay, and synthetic ENDF calculation fixtures. The existing
input reconstruction tests use real TARA readers. Live ENDF calculations
are not part of this unit suite; the final HPC acceptance is mandatory.
No external repository or utilization package is introduced. TARA itself,
Slurm initialization and resource configuration are unchanged.
The original input files are not ignored; track them only if appropriate.
Generated HDF5 files, the catalog, logs, caches and patches are ignored.
Review `git diff` before committing and keep your existing `.git` directory.
