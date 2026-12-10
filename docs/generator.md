# Expert dataset generation

`dataset_generation` constructs compact material-specific stochastic vibrational spectra using the external TARA scientific engine. It generates schema-6 HDF5 files with an exact standardized reference, original stochastic multipliers, configurations, reconstruction parameters and physical characterization. The fixed-VDOS solid production workflow is separate from routine [utilization](utilization.md). Liquid production remains unqualified and is rejected.

## Workflow

1. Prepare a compatible scientific environment using the official TARA `main` revision and required native backends.
2. Define authorized local material inputs and the sampling settings in the package configuration files and per-material TOML.
3. Run read-only preflight, then generate and accept the datasets on the laptop or an allocated HPC node.
4. Review the validation and performance evidence. Only accepted files and matching catalogue entries may be transferred to the public collection.

Run from the repository root with the prepared scientific Python interpreter:

```bash
python -m dataset_generation.create_dataset --check-inputs
python -m dataset_generation.create_dataset
```

Do not run generation just to refresh documentation; the catalogue and material pages are derived from accepted published files.

## Detailed guides

| Guide | Scope |
| --- | --- |
| [Configuration](dataset_generation/configuration.md) | Material definitions, global settings, overrides and provenance |
| [Sampling](dataset_generation/sampling.md) | Cases, topology, seeds, reconstruction parameters |
| [Thermodynamics](dataset_generation/thermodynamics.md) | Physical units, uniqueness, statistics and histograms |
| [Dataset format](dataset_generation/dataset_format.md) | Schema 6, identity, replay and provenance |
| [Execution](dataset_generation/execution.md) | Laptop, HPC, preflight and memory |
| [Validation](dataset_generation/validation.md) | Native acceptance and publication prerequisites |

See the [integrated architecture](architecture.md), [common validation guide](validation.md) and [material catalogue](materials.md).
