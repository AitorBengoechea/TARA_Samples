# Dataset utilization

`tara_samples` consumes published compact HDF5 datasets to select existing stochastic spectra, reconstruct them with TARA and produce validated thermal scattering law evaluations in ENDF-6 MF 7 / MT 4. It does not generate a new stochastic population. The production calculation temperature changes the thermal evaluation of a fixed-VDOS solid, not the underlying spectrum.

## Quick start

The [root README](../README.md#quick-start--local-graphical-application) gives the managed local setup and graphical launch commands. Use the [material catalogue](materials.md) to obtain the published dataset and inspect its scientific characterization. The mandatory NJOY ACE check uses the dataset's declared neutron evaluation, acquired temporarily with checksum verification. Historical datasets and local-only declarations require an explicit local file; matching local copies also support offline use. See [base neutron evaluation](tara_samples/command_line.md#base-neutron-evaluation).

The local GUI and CLI perform real calculations. The [public interface preview](https://aitorbengoechea.github.io/TARA_Samples/) is simulation only. The hosted workflow is a separate testing facility. Local and HPC command-line utilization do not depend on Slurm or GitHub Actions.

For an export of N stochastic samples the ZIP includes the reference, N validated stochastic ENDF tapes, the scientific report, the identity/provenance manifest and the portable selected ensemble (`ensemble.h5` and `export_ensemble`). Local requests are limited to 1–1,000 stochastic samples and by the actual eligible ensemble. [On-demand XS export](tara_samples/command_line.md#on-demand-xs-export) calculates individual total and inelastic thermal scattering cross sections using the selected engine: NCrystal for compatible reconstructed models or NJOY for the delivered tapes. The report prefers NCrystal when compatible; its variability indicators identify their actual calculation basis. Current public datasets are exploratory; native and full-scale qualification remain separate.

## Detailed guides

| Guide | Scope |
| --- | --- |
| [Installation](tara_samples/installation.md) | Managed and active scientific environments |
| [Interface](tara_samples/interface.md) | Graphical operation and preview contract |
| [Command line](tara_samples/command_line.md) | Export and standalone file filter |
| [Selection](tara_samples/selection.md) | Statistical selection and native thermodynamic scan |
| [ENDF export](tara_samples/endf_export.md) | NJOY, NCrystal and experimental writer |
| [Performance](tara_samples/performance.md) | Workers, profiling and scientific comparisons |
| [Validation](tara_samples/validation.md) | Native tests and platform qualification |

See also the [architecture](architecture.md) and [common validation guide](validation.md).
