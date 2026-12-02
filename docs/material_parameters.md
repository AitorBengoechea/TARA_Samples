# Material configuration

## Layout and configuration

```text
source_materials/
  graphite/
    graphite.leapr  # optional if NCMAT exists
    graphite.ncmat  # optional if LEAPR exists
materials/
  manifest.json
  graphite.h5
```

If migrating from pre-v0.3.0 storage, move original LEAPR/NCMAT files from `materials/<material>/` to
`source_materials/<material>/`. Do not move or delete existing HDF5 files.
The output directory must exist. One new file, `materials/<material_id>.h5`,
is published per selected material. Existing v0.3.x material directories and
HDF5 pairs are left untouched and ignored by the new catalog. Regenerate
from the original sources to create schema-6 datasets; there is no automatic
conversion of legacy physical perturbation records into original multipliers.
Archive or move legacy outputs manually after confirming the new run succeeds.

In `dataset_parameters.py`, `SELECTED_MATERIALS = None` discovers all direct
source material directories, a string selects one and a list or tuple selects
several. Explicit names preserve order; automatic discovery sorts names.
At preflight and generation startup, configurations whose source directory
is missing (or is a regular file instead of a directory) are removed from
`MATERIAL_PARAMETERS` in memory with a warning. Explicit selections of those
removed entries are skipped; an empty selection remains an error. The Python
configuration file and published datasets are never edited by this check.
Invalid names, symbolic links and inaccessible source directories remain
errors. Manifest-only mode does not perform this check.
Each selected material needs a definition with the keyword-only
`material_parameters()` constructor. For example:

```python
MATERIAL_PARAMETERS = {
    "graphite": material_parameters(
        material_state="solid",
        atom_label="C",
        nuclear_data_library=None,  # Fill in the actual evaluation library.
        reference_format="ncmat",  # Required when both sources exist.
    ),
}
```

`material_state`, `atom_label` and `nuclear_data_library` are mandatory.
`reference_format` defaults to None (automatic only if a single input is
available). Both formats require an explicit choice of `leapr` or `ncmat`.
`temperature_k` defaults to 293.6 K; `secondary_label` defaults to None
(the previous `secondary` label is retained for LEAPR liquids). The former
`engine` configuration argument is replaced by `reference_format`; engine
availability follows from complete reconstruction parameters. If the source
inputs come from different libraries, use `source_libraries`, e.g.
`source_libraries={"leapr": "actual-other-library"}` for a non-reference
LEAPR input. The reference library must match `nuclear_data_library`.
By default every supplied source is declared to come from the specified
library. No library is inferred from filenames. Unset libraries, ambiguous
or missing sources, duplicate or unsafe directory names and unsafe output
paths are rejected before sampling.
