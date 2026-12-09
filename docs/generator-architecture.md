# Generator architecture

The command `python -m dataset_generation.create_dataset`, the two parameter files
in `dataset_generation/`, material TOML files, HPC scripts and schema-6 HDF5 layout
are the user-facing contract. Run the module from the repository root.
TARA remains an external scientific dependency.

The implementation is grouped by responsibility:

- `workflow`: run configuration, material inputs, production and streaming.
- `sampling_engine`: sampling cases and the duplicate index.
- `analysis`: physical thermodynamics, duplicate descriptors and statistics.
- `persistence`: portable HDF5 data, replay, manifests and publication.
- `acceptance`: dataset integrity and scientific acceptance.
- `backends`: the TARA adapter, reference loading and format-specific helpers.
- `reporting`: performance, validation reports and software provenance.
- `common`: shared data-format and identifier definitions.

The workflow calls these components; numerical analysis does not import the
workflow. Persistence owns serialization; acceptance owns publication criteria.
The former flat module paths have been removed. Import the responsibility-based
implementation paths directly; external Python callers must migrate old imports. Native
scientific imports retain their existing lazy/eager behavior. Module moves may
change source fingerprints and Git provenance; these are expected differences,
not changes to scientific data. The source fingerprint covers nested Python files.

Structural changes must preserve CLI options, numerical operation order,
normalization, tolerances, sample identity, HDF5 data, and failure semantics.
Tests keep their original behavioral assertions; native checks require installed TARA.

## Ensemble characterization data flow

`workflow/production.py` prepares the selected reference, reconstruction
parameters and physical reference thermodynamics. `workflow/streaming.py`
coordinates generation in accepted sample order. `sampling_engine/duplicate_index.py`
selects unique candidates using the existing descriptors from
`analysis/duplicate_descriptors.py`. The accepted rows are evaluated by
`analysis/ensemble_thermodynamics.py`; the physical definitions are shared
with reference calculations through `analysis/thermodynamic_definitions.py`.

`persistence/ensemble_property_store.py` owns temporary column-major
float64 storage. `analysis/ensemble_statistics.py` computes marginal
statistics and histograms from accepted rows, without HDF5 or sampling
responsibilities. `persistence/ensemble_thermodynamics.py` writes and checks
the schema-6 ensemble summaries. The reference and ensemble storage modules
share property names. `acceptance/scientific.py` verifies the stored results
before publication. `reporting/` owns external reports and software provenance.
The temporary property matrix is not a published dataset.

The software version (v0.6.1), storage schema (6) and actual installed TARA
main revision are independent. Legacy schema-6 files may omit thermodynamic
extensions; new fixed-VDOS solid production requires them. See the
[Generator guide](generator.md) for the numerical and storage conventions.

## Test organization

- `tests/generator_tests/unit/`: isolated numerical and component contracts.
- `tests/generator_tests/native/`: installed TARA calculations and replay.
- `tests/generator_tests/integration/`: workflows, persistence and acceptance.
- `tests/generator_tests/fixtures/`: shared test data and helpers.
- `tests/generator_tests/verify_refactor.py`: controlled cross-checkout equivalence utility.
