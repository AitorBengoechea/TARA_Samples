<div align="center">
  <img src="logo/logo_mod.png" alt="TARA Samples — Precomputed vibrational spectra" width="460">
</div>

# TARA_Samples

TARA_Samples provides stochastic thermal scattering law evaluations in ENDF-6 format (MF 7 / MT 4) at a requested temperature. It reconstructs previously generated stochastic vibrational spectra from compact HDF5 datasets using [TARA](https://github.com/AitorBengoechea/TARA), processes them with NJOY, validates the results and packages them in a downloadable ZIP.

Expert dataset generation has a separate [generator guide](docs/generator.md).

> **Prototype under development.** The local application and command-line exporter use statistical selection at the requested temperature. The graphite dataset is for development. Full-ensemble statistical selection is pending qualification.

[**Explore the graphical interface (simulation only)**](https://aitorbengoechea.github.io/TARA_Samples/)

## Quick start — local graphical application

### 1. Prepare the inputs and runtime

The automated installation currently supports Linux and Windows Subsystem for Linux (WSL). Use Python 3.11 or newer to set up and launch the graphical application. Install Python 3.13 or newer with `venv` support for the isolated scientific runtime; it does not need to be your default Python. Git, CMake and the required compiler tools are also needed for installation. See the [installation prerequisites](docs/project.md#local-installation).

Clone the repository and enter its root directory:

```bash
git clone https://github.com/AitorBengoechea/TARA_Samples.git
cd TARA_Samples
```

Ensure the graphite HDF5 dataset is available at `materials/graphite.h5` and obtain a compatible C-12 base neutron ENDF evaluation. The installer does not download these scientific inputs.

Install the isolated scientific runtime once:

```bash
python -m tara_samples.local.setup_local
```

Setup automatically selects a compatible installed scientific Python. This creates `.tara-local/`, installs the pinned TARA revision (1.1.10 for the current prototype), and builds NJOY 2016.78. No manual virtual environment activation is required. Direct scientific Python usage and command-line export still require Python 3.13 or newer. Internet access is required for installation, not for subsequent local calculations once all inputs are available.

### 2. Launch the application

```bash
python -m tara_samples.local.launch --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff
```

Replace the example base ENDF path with your own file. The launcher automatically uses the managed scientific environment, regardless of your default Python (3.11 or newer). To verify the runtime and inputs without opening the interface, add `--check` to the launch command.

The launcher automatically opens a dedicated application window using a supported browser, or falls back to a normal browser tab. Select the material, enter the temperature in kelvin and choose the number of stochastic samples. Click **Generate ENDF evaluations**.

The local interface supports graphite and uses the same sample availability checks as the export CLI. It displays actual stage progress and elapsed time. After successful publication, click **Download evaluation ZIP** to save the validated archive or **Open scientific report** to view its report directly in a new browser tab. Click **Close application** when idle to stop the server and close the dedicated window; ordinary fallback tabs must be closed manually.

Each successful ENDF export includes the unperturbed reference (`samples/sample_0.endf`) and the requested N stochastic samples (`samples/sample_1.endf` through `samples/sample_N.endf`). Extract the ZIP and open `report.html` for the offline scientific evaluation report. The root `manifest.json` maps these sequential paths to their original dataset sample IDs and records reproducibility information.

No GitHub authentication is needed for local execution. The public GitHub Pages interface is a simulation, not a remote computation service.

[Full project documentation](docs/project.md) — command-line export, computational workflow, performance and maintenance.

## Material datasets

> **Development data.** The graphite ensemble is available for testing while official datasets are prepared separately. Solid graphite uses a fixed vibrational density of states (VDOS); the requested temperature is the ENDF calculation temperature. No liquid export is currently supported.

### Solids

<!-- BEGIN GENERATED SOLIDS -->
| Material | Stochastic samples | Reference library | Sampling basis |
| --- | ---: | --- | --- |
| [Graphite](materials/graphite.h5) | 1,000,000 | JEFF-4.0 | [Default](docs/materials.md#default-sampling) |
<!-- END GENERATED SOLIDS -->

### Liquids

<!-- BEGIN GENERATED LIQUIDS -->
| Material | Temperature (K) | Stochastic samples | Reference library | Sampling basis |
| --- | ---: | ---: | --- | --- |

No liquid datasets are currently listed.
<!-- END GENERATED LIQUIDS -->

[Dataset and sampling notes](docs/materials.md)

## Acknowledgments and funding

The European Union’s Horizon Europe programme supported TARA through the **APRENDE** project (Grant Agreement No. 101061262). The **Autorité de Sûreté Nucléaire et de Radioprotection (ASNR)** develops TARA within APRENDE’s Task 4.2 (Thermal Neutron Scattering).

<div align="center">
  <img src="logo/aprende_logo.png" alt="APRENDE project logo" width="200">
</div>
