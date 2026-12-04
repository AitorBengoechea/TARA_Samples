<div align="center">
  <img src="logo/logo_mod.png" alt="TARA Samples — Precomputed vibrational spectra" width="600">
</div>

# TARA_Samples

TARA_Samples is being developed to distribute existing stochastic thermal scattering law samples. [TARA](https://github.com/AitorBengoechea/TARA) provides the scientific processing and reconstruction. The independent `dataset_generation_with_tara` project generates the official source datasets.

## Material datasets

No official material datasets have been published through TARA_Samples yet.

The graphite samples listed here are development fixtures for testing the distribution workflow while the official datasets are generated separately.

### Solids

<!-- BEGIN GENERATED SOLIDS -->
| Material | Stochastic samples | Reference library | Sampling basis |
| --- | ---: | --- | --- |
| Graphite | 1,000,000 | JEFF-4.0 | Default |
<!-- END GENERATED SOLIDS -->

**Default sampling.** The reference vibrational spectrum is split into energy domains using automatic valley detection with a **1% prominence threshold**. The ensemble covers the full partition and, where available, coarser Top-K partitions. Within each partition, **Latin hypercube sampling** draws independent energy shifts and amplitude changes for each domain, bounded by **±5 meV** and **±5%**, respectively. TARA applies diffeomorphic energy shifts and the fast amplitude operator, with the low-energy origin held fixed.

The two bounds describe the input perturbations applied to each domain.

### Liquids

<!-- BEGIN GENERATED LIQUIDS -->
| Material | Temperature (K) | Stochastic samples | Reference library | Sampling basis |
| --- | ---: | ---: | --- | --- |

No liquid datasets are currently listed.
<!-- END GENERATED LIQUIDS -->

The planned workflow will let users choose a published material, an available calculation temperature, and a sample count, then download a ZIP of ENDF files containing MF 7 data. Selection from compact HDF5 datasets, reconstruction with TARA, and online ENDF requests are still in development.

## Current CLI (v0.2.0)

This command works on directories of individual sample files. Support for reading and filtering the compact HDF5 datasets is planned.

Use Python 3.10 or later. The filter uses the Python standard library.

Prepare one input directory containing only eligible stochastic sample files for one material, temperature, and format. The filter uses visible regular files directly inside that directory and skips symbolic links. Keep templates, reference files, manifests, and metadata outside the input directory.

```bash
mkdir -p output
python scripts/filter_samples.py datasets/my-material/my-temperature/my-format 10 output/my-material-10.zip --seed 42
```

Omit `--seed` for a fresh random selection. Use the same seed, input filenames, and Python version to reproduce the selection. The destination directory must exist. The filter requires a new ZIP path and writes exactly the requested number of files.

## Local graphite ENDF pilot

Use Python 3.13 or later with TARA and its dependencies installed, including PyTables, and make NJOY available on your PATH. The example uses TARA's C-12 neutron ENDF fixture as the base evaluation for the ACE check. Adjust the path to your TARA checkout and use `--njoy` if NJOY is installed outside your PATH.

```bash
mkdir -p output
python scripts/generate_sample_endf.py graphite 293.6 10 output/graphite-10.zip \
  --seed 42 --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff
```

The graphite development fixture supports its recorded 293.6 K temperature in this pilot. The command selects ten existing stochastic sample IDs without replacement, reconstructs their spectra, and validates every generated ENDF file for MF 7 / MT 4 and its encoded temperature. TARA then converts one of those same files to ACE through NJOY. The ZIP is published after that check passes. It contains the ten ENDF files and a manifest recording selection, temperatures, provenance, and the ACE validation result. The ACE file is a temporary validation output.

## Verification

```bash
python -m unittest discover -s tests -v
```

After updating [the material manifest](materials/manifest.json), regenerate the tables with `python scripts/update_materials_readme.py` and include the README in the same pull request. GitHub Actions runs the tests and checks that the tables match the manifest on pull requests and pushes to `main`.

## Acknowledgments and funding

The European Union’s Horizon Europe programme supported TARA through the **APRENDE** project (Grant Agreement No. 101061262). The **Autorité de Sûreté Nucléaire et de Radioprotection (ASNR)** develops TARA within APRENDE’s Task 4.2 (Thermal Neutron Scattering).

<div align="center">
  <img src="logo/aprende_logo.png" alt="APRENDE project logo" width="200">
</div>
