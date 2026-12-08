# Material datasets

The catalogue below is generated from [`materials/manifest.json`](../materials/manifest.json). Sample counts cover stochastic samples. The unperturbed reference is stored separately as sample ID 0. The reference library identifies the source evaluation for the sampled spectrum.

> **Development data.** The graphite ensemble is available for testing while official datasets are prepared separately. Solid graphite uses a fixed vibrational density of states (VDOS); the requested temperature is the ENDF calculation temperature. No liquid export is currently supported.

## Default sampling

- **Energy domains.** Automatic valley detection with a **1% prominence threshold**. The ensemble covers the full partition and, where available, coarser Top-K partitions.
- **Stochastic perturbations.** Latin hypercube sampling draws independent energy shifts and amplitude changes for each domain. The input bounds are **±5 meV** and **±5%**, respectively.
- **Spectrum operators.** TARA applies diffeomorphic energy shifts and the fast amplitude operator, with the low-energy origin held fixed.

## Available solids

<!-- BEGIN GENERATED SOLIDS -->
| Material | Stochastic samples | Reference library | Sampling basis |
| --- | ---: | --- | --- |
| [Graphite](../materials/graphite.h5) | 1,000,000 | JEFF-4.0 | [Default](#default-sampling) |
<!-- END GENERATED SOLIDS -->

### Graphite

[Graphite HDF5 dataset](../materials/graphite.h5) · Material ID `graphite`

The graphite ensemble is a development fixture for testing the distribution workflow while official datasets are generated separately. The current manifest declares a fixed VDOS. The requested temperature is used for the ENDF calculation, subject to engine restrictions, and the reconstructed spectrum and sample ID are preserved.

- **Command line.** The [command-line export guide](project.md#command-line-export) shows a request for 100 stochastic samples at **293.6 K** and uses TARA’s C-12 neutron ENDF fixture for the ACE check.
- **GitHub Actions.** The [hosted graphite pilot](project.md#hosted-testing-and-further-development) accepts **1–10 samples** at a requested calculation temperature. Use **293.6 K** for the example request.

## Available liquids

<!-- BEGIN GENERATED LIQUIDS -->
| Material | Temperature (K) | Stochastic samples | Reference library | Sampling basis |
| --- | ---: | ---: | --- | --- |

No liquid datasets are currently listed.
<!-- END GENERATED LIQUIDS -->

The catalogue will list the supported temperature in kelvin for each available liquid material and temperature combination. The current catalogue has no liquid datasets.
