# Generator validation and acceptance

[← Dataset generation](../generator.md)

## Native generation acceptance

The workflow stages every selected material's compact HDF5 file on the
output filesystem. For each material and available engine, one random
stochastic candidate position is selected reproducibly before sampling, independently
of the sampling RNG. If the chosen candidate is rejected as a duplicate, use the next survivor,
wrapping to the first survivor if needed. The reference (ID 0) is additionally checked by every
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
publication, which requires all selected materials to pass. Successful native
ENDF checks report the identity of the engine actually executed (NJOY executable
SHA-256 and verified build receipt fields when available, or the imported
NCrystal version). These are acceptance-report records, not HDF5 generation
provenance. Input library releases and formats do not identify processing software.
Preflight or sampling
failures before acceptance do not refresh the reports. Temporary calculation products are removed. Native engine acceptance results remain in the external reports; the HDF5 and manifest
retain numerical duplicate-verification metadata; HDF5 also retains acceptance sample identities. Reference physical
thermodynamic values (not validation results) are persisted as described in [physical thermodynamics](thermodynamics.md).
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

## Regression and equivalence

Use the prepared scientific Python environment and run from the repository root:

```bash
python -m unittest discover -s tests/generator_tests -t . -v
```

Unit, integration and native tests are distinct. Inspect skips and qualify the actual runtime on a laptop and HPC; a passing fast suite does not replace native acceptance. The controlled cross-checkout tool `tests/generator_tests/verify_refactor.py` compares generation using explicit baseline, sample count, seed and batch size. Consult its `--help` and use identical authorized inputs and TARA revision. Store evidence locally outside public source paths. See the [common validation guide](../validation.md) for publication and documentation checks.
