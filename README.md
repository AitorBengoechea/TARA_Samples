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

1. Clone this repository so the manifest and material HDF5 file are available together.
2. Set up Python 3.13 or later with [TARA and its dependencies](https://github.com/AitorBengoechea/TARA), including PyTables. Install [NJOY2016](https://github.com/njoy/NJOY2016) and put the executable on your PATH, or pass its path with `--njoy`.
3. Use a matching base neutron ENDF evaluation for the ACE check. The example uses the C-12 evaluation in TARA’s fixtures. Adjust the path if your TARA checkout is elsewhere.
4. From the TARA_Samples checkout, run this example for **10 graphite samples at 293.6 K**.

```bash
mkdir -p output
python scripts/generate_sample_endf.py graphite 293.6 10 output/graphite-10.zip \
  --seed 42 --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff
```

Use a new ZIP filename. Keep `--seed 42` to repeat the example selection or omit it to draw a new subset.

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
