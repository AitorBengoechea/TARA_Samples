# Material inputs and generation configuration

[← Dataset generation](../generator.md)

Edit [dataset_parameters.py](../../dataset_generation/dataset_parameters.py) for material selection and [sampling_parameters.py](../../dataset_generation/sampling_parameters.py) for global scientific and execution defaults. Paths are relative to the repository root. The eight allowed TOML overrides are documented below and in the commented template; other settings remain global. Keep local inputs and unreviewed material configurations private.

## Material inputs

Use Python 3.11 or newer with NumPy and PyTables for catalogue-only use.
Native generation requires the qualified scientific runtime described in
[execution](execution.md).

Copy the [configuration template](../../source_materials/material.toml) to
`source_materials/<material_id>.toml`. The identifier comes from the filename
stem. The root `material.toml` is reserved for documentation. Supply at least
one NCMAT/LEAPR source and a separate neutron ENDF source.

### Registered libraries (preferred for public evaluations)

The common [library registry](../../tara_samples/_shared/nuclear_data_libraries.toml)
separates provider websites from explicitly selected releases and verified file
records. It is shared by all material definitions and is not a hardcoded list of
supported scientific models. A registered file is selected by library ID, exact
version, source role and file name. For example:

```toml
[sources.ncmat]
library = "ncrystal"
version = "4.2.10"
file = "C_sg194_pyrolytic_graphite.ncmat"
# local_path = "/path/to/C_sg194_pyrolytic_graphite.ncmat"  # Optional
```

The registry supplies the exact acquisition URL and expected SHA-256; a release
page is not itself a download URL. `local_path` is resolved relative to the
material definition directory (or may be absolute). A supplied local copy takes
priority, is verified against the registered member digest, and never triggers
network fallback on failure. Its original path is not stored in the HDF5. The
resolved public locator and explicit release identity remain available for future
utilization, regardless of the generation acquisition mode.

To add a release, add its own release table with a version-specific `label` and
provider reference, then one `files.<role>.<filename>` record for each verified
file. Example of the registry schema for an archive (illustrative only):

```toml
[libraries.endf.releases."VIII.0".files.leapr."tsl_graphite.leapr"]
url = "https://example.invalid/thermal.zip"
archive_member = "exact/member/name.leapr"
archive_sha256 = "REPLACE_WITH_VERIFIED_ARCHIVE_SHA256"
sha256 = "REPLACE_WITH_VERIFIED_MEMBER_SHA256"
```

The `file` key identifies the registry record; `archive_member` gives its exact
path in the distribution, which may have a different basename. Do not select
`latest`, infer member names, guess checksums, or replace a registered release
with a different release. Unknown files/releases fail before acquisition.
The registry contains verified graphite records for NCrystal 4.2.10,
ENDF/B-VIII.0 crystalline graphite LEAPR and JEFF-4.0 C-12 neutron ENDF.
The active [graphite definition](../../source_materials/graphite.toml) selects these records.
Native laptop equivalence has been accepted; real Slurm qualification is deferred.
The definition is ready for acquisition without a local graphite input directory. The neutron evaluation
uses a version-pinned public TARA copy, independently verified byte-for-byte
against the official OECD-NEA ZIP member. Its registry record separately retains
`distribution_url`, `distribution_member` and `distribution_sha256` for the
authoritative distribution. Those fields are descriptive, not download targets.
Programmatic OECD-NEA access returned HTTP 403; the mirror is the preferred
individual acquisition location. The registry does not bypass access controls.

### Explicit declarations for unregistered files

The declarations can mix registered, remote and local inputs, for example:

```toml
[material]
material_state = "solid"
atom_label = "C"
reference_format = "ncmat"

[sources.ncmat]
library = "Actual reference library and release"
url = "https://example.invalid/reference.ncmat"
sha256 = "REPLACE_WITH_VERIFIED_SHA256"

[sources.leapr]
library = "Actual auxiliary library and release"
path = "/path/to/reference.leapr"

[sources.neutron_endf]
library = "Actual neutron library and release"
path = "/path/to/carbon.endf"
```

This is an illustrative declaration, not a verified graphite configuration.
For an explicit declaration, use exactly one `url` or `path` per source. A remote source must identify a
public HTTPS file or archive with expected SHA-256 values. A local file may have an expected
SHA-256; relative paths resolve against the material TOML directory. An optional
`filename` overrides the URL, archive member or path basename (LEAPR and NCMAT require matching
suffixes). Original local files are never modified or erased. Acquired snapshots
are verified and temporary; ordinary failures also release them. Remote sources
are not inferred from material names or downloaded from unspecified providers.
Keep local files outside the flat definition directory; configurations remain
ignored by Git by default. Publish reviewed URL-only definitions only after
explicit authorization, not private paths or source files.

### Sources distributed inside archives

For an official ZIP or TAR distribution (including gzip, bzip2 or xz compressed
TAR), use the exact member name and independently verified archive and member
SHA-256 values. For example, replace the direct or local LEAPR source with:

```toml
[sources.leapr]
library = "Actual library and release"
url = "https://example.invalid/thermal.zip"
archive_member = "library/graphite.leapr"
archive_sha256 = "REPLACE_WITH_VERIFIED_ARCHIVE_SHA256"
sha256 = "REPLACE_WITH_VERIFIED_MEMBER_SHA256"
```

These are illustrative declarations, not production URLs or checksums. By default, the
complete archive is downloaded into temporary storage and verified before
opening it. Only the exactly named regular file is copied and verified; missing,
duplicate or non-regular members are rejected. The archive is removed immediately
after acquisition, leaving only the member snapshot for scientific processing.
The default acquisition byte limit (1 GiB) applies independently to the archive
and extracted member; TAR scans also reject declared expanded payloads exceeding
eight times that limit. Archive mode does not support local archive paths; for
offline operation provide the extracted file as registered `local_path` or
explicit `path` with its member checksum.
HPC stages only verified members and preserves their original acquisition
provenance. Prefer direct file URLs where available, especially for routine
neutron ENDF acquisition, to avoid repeated full-library downloads. For a verified
ZIP provider supporting HTTP byte ranges, opt in with
`zip_ranges = true` on the archive record. The standard-library ZIP reader uses
bounded range requests for archive metadata and the selected member. It verifies
the member SHA-256, not the digest of the complete archive. If the initial probe
cannot establish range support, the full verified archive route remains available;
inconsistent responses after the probe fail closed. The NNDC graphite LEAPR
record enables this policy based on an observed HTTP 206 response. TAR acquisition
remains unchanged. The full archive identity is retained even for selective access.

Use one flat TOML definition per material. The qualified graphite definition is
shipped as `source_materials/graphite.toml`; do not recreate the former
`source_materials/graphite/` directory. No local source archive or permanent
copy is required for this workflow. For locally owned evaluations, declare
verified `local_path` or explicit `path` in the same TOML format. Existing
published HDF5 datasets remain readable without their original input files.

Set `SELECTED_MATERIALS` to `None` for all materials, a material name
(e.g. `"graphite"`), or a list/tuple of material names. Automatic discovery
sorts names; explicit selections preserve order. Duplicate names are rejected.
Only selected configurations are loaded. All selected materials must specify the
same active reference library, checked before sampling or engine initialization.
The auxiliary reconstruction source may come from another library, provided
its attribution is explicit. Outputs retain the material name (`graphite.h5` and `graphite.txt`). A later run
for another library replaces the selected material's existing dataset only after
validation, under the existing publication policy. Archive outputs separately
if retaining datasets from multiple libraries. Unselected outputs are not changed.

## Material configuration fields

For new definitions, `material_state` and `atom_label` are mandatory.
`reference_format` may be omitted only when exactly one thermal source exists.
With both formats, select `leapr` or `ncmat` explicitly. The selected thermal
source's `library` determines the reference nuclear data library; the other
source records have independent library attribution. `neutron_endf` describes
an independent neutron evaluation, not a thermal reconstruction backend.
Solid sampling has no `temperature_k`; it uses a fixed physical VDOS at all
finite positive calculation temperatures, subject to native engine limits.
If a LEAPR source contains distinct reference blocks, specify its source card
with `reference_temperature_k` (also when LEAPR is only a reconstruction source).
This label is not a sampling or calculation temperature. Liquids retain an
explicit positive `temperature_k` and optional `secondary_label`, but production
rejects liquids until their temperature-dependent workflow is qualified. Engine
availability follows from complete reconstruction parameters. No library is
inferred from filenames. Legacy configurations retain the old
`nuclear_data_library` and `[material.source_libraries]` contract.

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
Filenames follow the material identifier.

### Ensemble XS coverage

`dataset_generation.dataset_parameters.XS_CHARACTERIZATION_SAMPLES` defines
the target stochastic selection count per characterization temperature for
current flat-source fixed-VDOS solid production (default 1000, valid range
1–1000). If fewer samples were accepted, all accepted samples are used.
Production always uses the existing four characterization temperatures.
Legacy low-level writers and legacy material configuration paths retain
their pre-existing optional characterization behavior.

The generator prefers direct NCrystal model XS for compatible monoatomic
solid NCMAT reconstruction and an installed compatible runtime. Otherwise
it requires NJOY reconstruction parameters and the verified acquired
neutron evaluation. Native or validation failures do not cause a silent
engine change. Existing reference preparation and native generation
acceptance engine requirements remain unchanged. Generation retains only
per-temperature compact summaries; NJOY fallback uses temporary selected
MF7 tapes for one temperature at a time.
