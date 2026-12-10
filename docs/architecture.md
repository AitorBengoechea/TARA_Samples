# Integrated architecture

TARA_Samples contains two independently usable Python packages in one repository. TARA remains an external scientific dependency; neither package duplicates its sampling, thermodynamic or neutron-processing algorithms.

| Component | Responsibility |
| --- | --- |
| `dataset_generation` | Expert inputs, stochastic sampling, uniqueness, characterization, compact persistence, native acceptance |
| `tara_samples` | Published dataset reading, sample replay and selection, ENDF processing, validation, packaging and local interface |
| `tara_samples/_shared` | Co-versioned shared numerical conventions, replay, format records and physical-unit contracts |
| `materials/` | Public HDF5 collection and matching manifest |
| `source_materials/` | Authorized private material inputs; only the commented template is published |
| `generated_materials/` | Accepted local generator output, separate from the public collection |
| `tools/` | Repository maintenance, publication, documentation and diagnostic utilities |
| `hpc/` | Slurm wrapper for generation, not a second scientific implementation |

## Generator components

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

## Utilization components

- `dataset.py` and `ensemble.py`: published dataset identity, reading and reconstruction.
- `selection/`: thermodynamic scans, statistical selection, selection plans and the independent file filter.
- `export/`: local and hosted workflows, native backends, portable ensemble and scientific report construction.
- `execution/`: worker orchestration and diagnostic performance collection.
- `local/`: runtime preparation, loopback launcher, application window and cache management.

The public preview is intentionally a simulation. The executable assets `docs/preview/public-interface-preview.html` and `docs/preview/request-backend.mjs` are stored with the public-only HTML under `docs/preview/` and are shared by the interface tooling. Native execution and the hosted test workflow retain distinct entry points.

## Scientific and publication contracts

The schema-6 HDF5 is the producer-to-consumer boundary. Sample 0 is the reference; accepted stochastic IDs are positive and contiguous. Stored original multipliers and case configurations are authoritative. Reconstruct via TARA rather than regenerating draws or re-normalizing standardized arrays. Historical schema-6 files can omit characterization extensions; new public fixed-VDOS solid datasets must meet the current full contract. See [dataset format](dataset_generation/dataset_format.md).

The generator software version, HDF5 schema and exact TARA revision are independent. Prepare a compatible runtime from official TARA `main` before a new campaign, record the installed revision and source fingerprints, and hold the environment fixed during execution. Qualification, not matching a version label, establishes compatibility.

Scientific results, sample identity, numerical conventions and failure semantics must survive structural changes. See [validation](validation.md) and the separate [generation](generator.md) and [utilization](utilization.md) guides.
