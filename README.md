<div align="center">
  <img src="logo/logo_mod.png" alt="TARA Samples — Precomputed vibrational spectra" width="460">
</div>

# TARA_Samples

TARA_Samples lets you generate ENDF thermal scattering files (MF 7) at a chosen temperature from published stochastic vibrational spectra. It uses [TARA](https://github.com/AitorBengoechea/TARA) to reconstruct the selected spectra and run the nuclear data calculations.

## Material datasets

> **Development data.** The graphite ensemble is available for testing while official datasets are prepared separately.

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

## Get an ENDF ZIP

Choose a material from the catalogue, a calculation temperature in kelvin, and the number of stochastic samples to include.

[**Open the TARA_Samples web interface (preview)**](https://aitorbengoechea.github.io/TARA_Samples/) — simulation only; use the two routes below for real ENDF files.

### Option 1 — On your computer

For Linux and WSL, clone this repository and make sure the published graphite HDF5 dataset is present at `materials/graphite.h5`. With Python 3.13 and the [system prerequisites](docs/project.md#local-installation) available, install the isolated computational environment once:

```bash
python scripts/setup_local.py
```

Launch the graphical interface (adjust the path to your C-12 base neutron ENDF file):

```bash
python scripts/launch.py --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff
```

The browser opens automatically and the calculation runs on your computer. No GitHub account or environment activation is required. The base neutron ENDF file is required for the mandatory ACE check. The local interface currently supports the graphite pilot and 1–10 samples.

[Installation, existing environments and command-line export](docs/project.md#local-installation)

### Option 2 — GitHub Actions

The hosted pilot uses the **graphite development dataset** and accepts **1–10 stochastic samples**.

1. Sign in to GitHub and [open the Actions page](https://github.com/AitorBengoechea/TARA_Samples/actions) if you have write access. Otherwise, fork the repository and open the **Actions** tab in your fork. Enable workflows if GitHub prompts you.
2. Choose **⚛️ Generate ENDF ZIP** in the sidebar and click **Run workflow**.
3. Select the default branch and choose **graphite**. Enter a calculation temperature in kelvin and the sample count. To try the example, use **293.6 K** and **10** samples. Click **Run workflow** to submit.
4. Open the new run, identified by its material, temperature and sample count. Click the **Generate thermal scattering data** job to follow the request validation, dataset selection (random selection for now), ENDF generation, ENDF validation, and publication steps. Expand the generation or validation step to see live percentages. When the run succeeds, review the validation results and use **Download ENDF samples** in the run summary (or **`endf-samples.zip`** under **Artifacts**). The final ZIP is retained for seven days.

Both routes return a ZIP with one ENDF file per selected sample and a provenance manifest. TARA checks MF 7 / MT 4 and the encoded temperature on every file. NJOY converts one of the files to ACE as a final check before the ZIP is made available.

[NCrystal command-line export and experimental writer](docs/mf7-export.md)

[Project documentation and maintenance](docs/project.md)

## Acknowledgments and funding

The European Union’s Horizon Europe programme supported TARA through the **APRENDE** project (Grant Agreement No. 101061262). The **Autorité de Sûreté Nucléaire et de Radioprotection (ASNR)** develops TARA within APRENDE’s Task 4.2 (Thermal Neutron Scattering).

<div align="center">
  <img src="logo/aprende_logo.png" alt="APRENDE project logo" width="200">
</div>
