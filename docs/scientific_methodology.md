# Scientific methodology and acceptance

## Reconstruction and acceptance checks

The adapter extracts the native reconstruction parameters for every supplied
input format. A single input supplies its native engine only; no missing
crystal structure, scattering parameters or calculation grid is invented.
For two inputs, the configured material state, target species and principal
species fractions are checked; this is not a claim that the two source
models are physically equivalent. Engine-specific parameters are retained.

- LEAPR parameters include run controls, material and scatterer cards,
  alpha/beta grids, the sampling-temperature block's grid spacing and size,
  translation and structure-factor settings, and original oscillator metadata.
  The selected source density is not retained. The stored spectra describe
  the full vibrational distribution: original discrete modes are represented
  in the sampled continuum (ND=0 on export), not added a second time. Their
  combined vibrational weight is retained, independently of translation.
  TARA's serializer resamples on the appropriate LEAPR grid and extends its
  upper support as required. The output deck uses tape24 for TARA's NJOY
  processor and a new description rather than copying the old evaluation's
  description. The stored block applies to the sampling temperature only.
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
`dataset_generation/tara_backend.py`. No new public utilization API or
production ENDF collection is provided.

The workflow stages every selected material's compact HDF5 file on the
output filesystem. For each material and available engine, one random
stochastic sample ID is selected reproducibly before sampling, independently
of the sampling RNG. The reference (ID 0) is excluded. Only the original
physical spectra corresponding to those selected IDs are retained in memory
as comparison targets (at most one per engine). After all sampling finishes,
the acceptance stage reopens the staged HDF5 files, restores the exact
reference with `PhononSpectra.from_standardized`, and calls TARA's public
`reconstruct_sample` with the stored case configuration and multipliers.
The physical support lengths must match. Energy coordinates must agree with
rtol=1e-12 and atol=1e-14 eV, densities with rtol=1e-12 and atol=1e-12 eV^-1.
A mismatch blocks publication. No original source paths or original spectra
are used as reconstruction or calculation inputs. The adapter must
reconstruct a complete input from the stored parameters and replayed spectrum,
run the calculation at the sampling temperature, and return an ENDF-6 file
within a temporary work directory. Validation uses TARA's `EndfValidator` to parse MF 7 MT 4, then checks the
terminated section and basic record structure; this is a smoke
check, not a full nuclear-data or numerical validation. Only logs contain
acceptance results and selected sample IDs. Temporary calculation products
are removed. No validation results are written to HDF5 or the manifest.

A failure prevents publication of every new dataset from the run. After
all checks succeed, each single HDF5 file is replaced atomically and the
manifest refreshed. Normal publication errors trigger rollback of all files
replaced by the run. Multiple material files and the catalog cannot be
atomically replaced together: do not run concurrent jobs writing the same
root. Process crashes or filesystem failures during rollback are outside this guarantee.
Unselected, previously published materials are not recalculated or tested
in a new run. Logs remain in `cluster_sampling/slurm_logs/`.

## Sampling and storage (schema 6)

`N_SAMPLES` is the total stochastic count per material, across its sampling
cases; reference ID 0 is separate. Each material has its own dataset ID.
The default pilot remains 1,000 spectra, ±5 meV and ±5%. The systematic
sweep uses TARA's full automatic partition and native Top-K counts 2 through
P−1, where P is the number of reference domains. Case counts differ by at
most one. Both acoustic-anchor settings can be requested with `(True, False)`.
Monte Carlo now seeds TARA's legacy NumPy stream per case and restores its
previous state; Latin hypercube uses TARA's own seeded design. Matching
partition seeds are retained across anchor settings (identical design when
case sizes match). `BATCH_SIZE` controls the numerical work, not the design.

### Memory during generation

TARA still generates one complete in-memory case: arbitrarily splitting a
case would change Latin hypercube stratification. The generator writes only
its compact multiplier blocks and releases the ensemble before the next case.
`MAX_CASE_MATRIX_MIB` (default 1024; `None` disables the limit) guards the
estimated full density allocation only, not total process memory. Allow
additional memory for operators, stochastic state and I/O buffers. Use a
smaller `BATCH_SIZE` for transient working memory, not to change the design.
The reduction in persistent storage does not yet remove the in-memory case
matrix. Parameter-only generation would require a separate TARA feature.
