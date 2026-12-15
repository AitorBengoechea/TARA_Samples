<div align="center">
  <img src="logo/logo_mod.png" alt="TARA Samples — Precomputed vibrational spectra" width="460">
</div>

# TARA_Samples

TARA_Samples provides stochastic thermal scattering law evaluations in ENDF-6 format (MF 7 / MT 4) at a requested temperature. It reconstructs previously generated stochastic vibrational spectra from compact HDF5 datasets using [TARA](https://github.com/AitorBengoechea/TARA), processes them with NJOY, validates the results and packages them in a downloadable ZIP.

The integrated repository contains two packages: [`tara_samples`](docs/utilization.md) for utilization and [`dataset_generation`](docs/generator.md) for expert dataset generation. Both use the external TARA scientific engine.

> **Prototype under development.** The local application and command-line exporter use statistical selection at the requested temperature. The graphite dataset is for development. Full-ensemble statistical selection is pending qualification.

[**Explore the graphical interface (simulation only)**](https://aitorbengoechea.github.io/TARA_Samples/)

## Quick start — local graphical application

### 1. Prepare the inputs and runtime

The automated installation currently supports Linux and Windows Subsystem for Linux (WSL). Use Python 3.11 or newer to set up and launch the graphical application. Install Python 3.13 or newer with `venv` support for the isolated scientific runtime; it does not need to be your default Python. Git, CMake and the required compiler tools are also needed for installation. See the [installation prerequisites](docs/tara_samples/installation.md).

Clone the repository and enter its root directory:

```bash
git clone https://github.com/AitorBengoechea/TARA_Samples.git
cd TARA_Samples
```

Ensure the graphite HDF5 dataset is available at `materials/graphite.h5`. For datasets with a public neutron source declaration, the exporter acquires the exact base evaluation at request time and verifies its SHA-256. Historical datasets (including the current development graphite until replacement) and local-only declarations require an explicit compatible local neutron ENDF file. Setup does not acquire scientific inputs.

Install or update the isolated scientific runtime:

```bash
python -m tara_samples.local.setup_local
```

Setup selects a compatible installed scientific Python, resolves the latest official TARA `main` commit, installs its declared dependencies and builds NJOY 2016.78 in `.tara-local/`. Rerun setup to update TARA before a new calculation or job; a verified NJOY build is reused. Close the application and finish all calculations before updating. Setup records the actual installed commit and verifies the runtime. No manual virtual environment activation is required. Direct scientific Python usage and command-line export still require Python 3.13 or newer. Internet access is needed for setup and updates, and for automatic source acquisition. Explicit local inputs permit offline calculations after setup.

### 2. Launch the application

For a dataset declaring a public neutron evaluation:

```bash
python -m tara_samples.local.launch
```

For the historical graphite dataset, or for offline use, supply a local file:

```bash
python -m tara_samples.local.launch --base-endf /path/to/compatible-neutron.endf
```

A local override must match the recorded SHA-256 when a source declaration exists. See [source resolution](docs/tara_samples/command_line.md#base-neutron-evaluation). The launcher automatically uses the managed scientific environment, regardless of your default Python (3.11 or newer). To verify the runtime and inputs without opening the interface, add `--check` to the launch command.

The launcher automatically opens a dedicated application window using a supported browser, or falls back to a normal browser tab. Select the material, enter the temperature in kelvin and choose the number of stochastic samples. Click **Generate ENDF evaluations**.

The local interface supports graphite and 1–1,000 stochastic samples plus the automatic reference, using the same sample availability checks as the export CLI. It displays actual stage progress and elapsed time. After successful publication, click **Download evaluation ZIP** to save the validated archive or **Open scientific report** to view its report directly in a new browser tab. Click **Close application** when idle to stop the server and close the dedicated window; ordinary fallback tabs must be closed manually.

Each successful ENDF export includes the unperturbed reference (`samples/sample_0.endf`) and the requested N stochastic samples (`samples/sample_1.endf` through `samples/sample_N.endf`). Extract the ZIP and open `report.html` for the offline scientific evaluation report, including VDOS and total/inelastic thermal scattering variability. The root `manifest.json` maps these sequential paths to their original dataset sample IDs and records reproducibility information. The archive also contains a portable selected `ensemble.h5` and `export_ensemble` for subsequent VDOS, thermodynamic and backend-input export without the full source dataset; see [portable ensemble utilization](docs/tara_samples/command_line.md#portable-selected-ensemble). The report prefers compatible NCrystal reconstructed models and otherwise uses NJOY. [On-demand XS export](docs/tara_samples/command_line.md#on-demand-xs-export) lets users choose NCrystal model cross sections or NJOY processing of the delivered ENDF tapes with the exact base neutron evaluation. The two results are not assumed identical.

No GitHub authentication is needed for local execution. The public GitHub Pages interface is a simulation, not a remote computation service.

## Documentation

- [Utilization](docs/utilization.md) — installation, interface, CLI, selection and ENDF processing.
- [Expert generation](docs/generator.md) — inputs, sampling, characterization and production.
- [Architecture](docs/architecture.md) — package responsibilities and shared scientific contracts.
- [Validation](docs/validation.md) — regression, native qualification and publication.

## Material datasets

[Browse the material catalogue and sampling notes](docs/materials.md) or open the [interactive material catalogue](https://aitorbengoechea.github.io/TARA_Samples/catalogue.html).

## Acknowledgments and funding

The European Union’s Horizon Europe programme supported TARA through the **APRENDE** project (Grant Agreement No. 101061262). The **Autorité de Sûreté Nucléaire et de Radioprotection (ASNR)** develops TARA within APRENDE’s Task 4.2 (Thermal Neutron Scattering).

<div align="center">
  <img src="logo/aprende_logo.png" alt="APRENDE project logo" width="200">
</div>
