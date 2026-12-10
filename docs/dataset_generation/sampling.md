# Sampling and spectrum reconstruction

[← Dataset generation](../generator.md)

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
case configurations under `/samples` describe the accepted counts. Replay always uses the stored case configurations.
See [numerical uniqueness](thermodynamics.md#numerical-uniqueness) for the rejection policy.

For production, `RANDOM_SEED = None` draws a separate 32-bit seed from OS
entropy for each material. Its effective integer value is saved as `random_seed`
in HDF5 metadata and used for acceptance sample selection. For validation or
retrospective replay, set `RANDOM_SEED` to that integer (0 to 2**32−1) and use
the same reference, scientific settings and software versions. When replaying
multiple materials with different recorded seeds, run each material separately.
Monte Carlo seeds TARA's legacy NumPy stream per case and restores its
previous state; Latin hypercube uses TARA's own seeded design. Matching
partition seeds are retained across anchor settings (identical design when
case sizes match). `BATCH_SIZE` controls the numerical work, not the design.

## Reconstruction parameters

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
`dataset_generation/backends/` (with the main adapter in `tara.py`). The generator stores reconstruction parameters, not a production ENDF collection.
