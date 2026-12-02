# Dataset format — HDF5 schema 6

### Published HDF5 contract

Each file has root attributes `schema_version = 6`, `dataset_id` (an opaque
identifier for this generation, not a material version), and `metadata_json`
(a JSON string containing material and scientific provenance). The structure
is:

```text
materials/graphite.h5
  /reference
    energy_ev                      float64, (n_points,)
    density_per_ev                 float64, (n_points,)
    @sample_id = 0
    @original_starts_at_zero       bool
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
The metadata distinguishes requested sampling temperature, selected LEAPR
temperature and reference VDOS block temperature. TARA's installed version
and VCS revision (when available), Python, NumPy, SciPy, Numba, pandas and
PyTables versions are recorded. `/tara_source_manifest_json` fingerprints
Python files in the imported TARA `core` and `input_output` packages. The
standalone generator’s SHA-256 covers its Python files and configuration.
New v0.5.0 files also record `generator_version` in `metadata_json`.
Use a compatible TARA version for replay, and check its numerical behavior
when changing implementations or dependencies.

## Material catalog

`materials/manifest.json` is derived exclusively from direct, non-hidden,
non-symlink schema-6 `*.h5` material files. The filename stem is the material
identifier. It does not
read `source_materials/`, source file hashes on disk, or current material
configuration and does not import TARA. Refresh it without sampling:

```bash
python create_dataset.py --manifest-only
```

Each entry contains `material_id`, `n_samples`, `has_reference`,
`reference_format`, `available_engines`, `material_state`, `atom_label`,
`sampling_temperature_k`, and `nuclear_data_library`. There is no manifest
schema version or per-material version. `available_engines` is a sorted list
of engine names with reconstruction parameter groups. `n_samples` excludes
the reference. Malformed or legacy-schema files are logged and excluded;
old material subdirectories are ignored. Catalog checks cover HDF5 identity,
schema, reference, case index, topology and multiplier dimensions, sample-ID
endpoints and reconstruction group presence. They do not reconstruct every
spectrum or scan every multiplier or sample-ID value.
The original inputs may be removed after successful generation without
invalidating the catalog. The manifest is atomically replaced.
