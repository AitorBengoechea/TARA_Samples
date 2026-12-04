# Material datasets

The [catalogue](../README.md#material-datasets) is generated from [`materials/manifest.json`](../materials/manifest.json). Sample counts cover stochastic samples. The unperturbed reference is stored separately as sample ID 0. The reference library identifies the source evaluation for the sampled spectrum.

## Default sampling

- **Energy domains.** Automatic valley detection with a **1% prominence threshold**. The ensemble covers the full partition and, where available, coarser Top-K partitions.
- **Stochastic perturbations.** Latin hypercube sampling draws independent energy shifts and amplitude changes for each domain. The input bounds are **±5 meV** and **±5%**, respectively.
- **Spectrum operators.** TARA applies diffeomorphic energy shifts and the fast amplitude operator, with the low-energy origin held fixed.

## Available solids

### Graphite

[Graphite HDF5 dataset](../materials/graphite.h5) · Material ID `graphite`

The graphite ensemble is a development fixture for testing the distribution workflow while official datasets are generated separately. The current manifest declares a fixed VDOS. The requested temperature is used for the ENDF calculation, subject to engine restrictions, and the reconstructed spectrum and sample ID are preserved.

- **Command line.** The [local guide](../README.md#option-1--on-your-computer) shows a ten-file request at **293.6 K** and uses TARA’s C-12 neutron ENDF fixture for the ACE check.
- **GitHub Actions.** The [hosted graphite pilot](../README.md#option-2--github-actions) accepts **1–10 samples** at a requested calculation temperature. Use **293.6 K** for the example request.

## Available liquids

The catalogue will list the supported temperature in kelvin for each available liquid material and temperature combination. The current catalogue has no liquid datasets.
