# Material inputs and generation configuration

[← Dataset generation](../generator.md)

Edit [dataset_parameters.py](../../dataset_generation/dataset_parameters.py) for material selection and [sampling_parameters.py](../../dataset_generation/sampling_parameters.py) for global scientific and execution defaults. Paths are relative to the repository root. The eight allowed TOML overrides are documented below and in the commented template; other settings remain global. Keep actual source evaluations and material settings private.

## Material inputs

Use Python 3.11 or newer with NumPy and PyTables for catalogue-only use.
Native generation uses a qualified Python 3.13+ TARA, NJOY and NCrystal
environment prepared from the latest official TARA `main` revision. Place authorized local source evaluations and material settings
under the ignored `source_materials/` tree. Each material lives at
`source_materials/<material>/`, with one `<material>.toml` alongside one LEAPR
and/or one NCMAT input. Copy the [commented configuration template](../../source_materials/material.toml)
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
its attribution is explicit. Outputs retain the material name (`graphite.h5` and `graphite.txt`). A later run
for another library replaces the selected material's existing dataset only after
validation, under the existing publication policy. Archive outputs separately
if retaining datasets from multiple libraries. Unselected outputs are not changed.

## Material configuration fields

Use TOML for new evaluations. Legacy external flat-layout configurations remain readable.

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
rejects liquids until their temperature-dependent workflow is qualified. Engine availability follows from complete reconstruction parameters. If the source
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
Filenames follow the material identifier.
