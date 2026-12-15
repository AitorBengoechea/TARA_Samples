# Dataset format and provenance

[← Dataset generation](../generator.md)

## HDF5 structure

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
For flat-definition production, the additive `external_sources` extension has
`version: 1` and a `sources` object keyed by `ncmat`, `leapr` (whichever are
supplied), and `neutron_endf`. Each record contains `filename`,
`nuclear_data_library`, the observed `sha256` and `acquisition` (`remote` or
`local`); remote records also contain the declared public `url`. Registered
records retain `registry_library`, `registry_version`, and the resolved public
locator even if generation uses a local copy. An archive locator
additionally contains `archive_member` (exact member name) and
`archive_sha256` (distribution archive identity); `sha256` continues to identify
the extracted evaluation bytes. Both archive fields are present together or absent.
The full archive digest is checked on complete archive downloads. Optional
`zip_ranges: true` identifies an enabled selective ZIP acquisition policy, not
an assertion that the full archive was verified in this run. Selective access
and offline copies verify the evaluation digest. When a byte-identical individual
mirror is used, optional `distribution_url`, `distribution_member` and
`distribution_sha256` preserve the independently qualified official distribution
identity; these fields are descriptive and retained together, including in the
neutron ACE source receipt. The actual remote acquisition URL is `url`.
Local and temporary paths are excluded. The existing extension-keyed `sources` field
remains unchanged and must agree with the corresponding thermal source records.
Historical datasets and legacy generation may omit the extension. Publication
storage validation checks a present extension offline; it does not validate
remote availability or neutron/thermal physics compatibility. Utilization resolves
the declared neutron ENDF, including archive members, or verifies an explicit local
copy against its recorded member checksum. No current library registry lookup is
needed to utilize a previously generated dataset.
New solid metadata records `temperature_model="fixed_vdos"` and the reference
VDOS block label when applicable, without a sampling temperature. The ENDF
acceptance temperature is reported in the external validation report only.
Liquid metadata retains its sampling temperature and selected LEAPR temperature. TARA's installed version
and VCS revision (when available), Python, NumPy, SciPy, Numba, pandas and
PyTables versions are recorded. `/tara_source_manifest_json` fingerprints
Python files in the imported TARA `core` and `input_output` packages. The
generator's SHA-256 covers all Python modules recursively under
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

## Generated catalogue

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

See [physical thermodynamics](thermodynamics.md) for all statistical, histogram and unit conventions. The documentation renderer reads stored data; presentation percentages never change the dataset.

## Approximate ensemble cross-section coverage

New current fixed-VDOS solid production files store an additive
`/ensemble/cross_sections` group and the root metadata flag
`has_ensemble_cross_sections=true`. Unchanged historical schema-6 files may
omit both; the current publication storage gate requires both for newly
published or replaced material files. No material schema version is changed.

The data describe only the Kennard–Stone coverage subset of the accepted
stochastic population. At each of 293.6, 600, 900 and 1200 K, the generator
selects up to the configured count (production default 1000) independently
from the complete temporary thermodynamic matrix. It computes the separate
reference and selected stochastic XS on the existing 1000-point logarithmic
incident-energy grid from 1e-5 to 1 eV. Total and inelastic thermal scattering
are expressed in barns, excluding absorption.

```text
/ensemble/cross_sections
  temperatures_k           float64 (4,), K
  energy_ev                float64 (1000,), eV
  selected_sample_ids      int64 (4, selected_count), original positive IDs
  total/
    reference, mean, std, min, max    float64 (4, 1000), barn
  inelastic/
    reference, mean, std, min, max    float64 (4, 1000), barn
  @accepted_samples
  @requested_samples
  @source_dataset_id
  @provenance_json
  @selection and population conventions
```

The reference (sample 0) is excluded from the equal-weighted stochastic
moments. The standard deviation uses ddof=0. Selected IDs are sorted,
unique and bound to the original dataset. The recorded engine provenance
for each temperature includes the TARA and backend runtime, ordered
selected-input-set SHA-256 (including reference), principal atom count,
and, for NJOY, the verified neutron evaluation checksum and full 5 eV
THERMR configuration (nbin=16, tolerance=0.001). Direct NCrystal model
cross sections are per atom; NJOY uses its native principal-scatterer
convention. These are different numerical models, not asserted equivalent.

Individual stochastic cross-section curves, temporary property rows,
prepared NCMAT and MF7 tapes are not published. The stored mean and
standard deviation describe the selected coverage subset, not an unbiased
estimate of the complete ensemble distribution; the observed range is
not a guaranteed bound on all accepted samples.
