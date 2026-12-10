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
one NCMAT/LEAPR source and a separate neutron ENDF source. The declarations can
mix remote and local inputs, for example:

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
Use exactly one `url` or `path` per source. A remote source must be a direct,
public HTTPS file with an expected SHA-256. A local file may have an expected
SHA-256; relative paths resolve against the material TOML directory. An optional
`filename` overrides the URL or path basename (LEAPR and NCMAT require matching
suffixes). Original local files are never modified or erased. Acquired snapshots
are verified and temporary; ordinary failures also release them. Remote sources
are not inferred from material names or downloaded from unspecified providers.
Keep local files outside the flat definition directory; configurations remain
ignored by Git by default. Publish reviewed URL-only definitions only after
explicit authorization, not private paths or source files.

During migration, the existing `source_materials/<material>/<material>.toml`
(or `material.toml` inside the directory), local LEAPR/NCMAT files, and explicit
older Python configurations remain supported without new provenance. A flat
and legacy definition with the same identifier is an error. Move the legacy
folder out of `source_materials/` before activating the corresponding flat
TOML; retain originals for equivalence testing. Do not copy their contents
into Git.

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
