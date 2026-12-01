<div align="center">
  <img src="logo/logo_mod.png" alt="TARA Samples — Precomputed vibrational spectra" width="600">
</div>

# TARA_Samples

TARA_Samples prepares subsets of precomputed material files for [TARA](https://github.com/AitorBengoechea/TARA). Version 0.2.0 selects a requested number of existing files at random, without replacement, and copies them into a ZIP. The selected files retain their names and contents.

## Filter a material dataset

Use Python 3.10 or later. The filter uses the Python standard library.

Prepare one input directory containing only eligible stochastic sample files for one material, temperature, and format. The filter uses visible regular files directly inside that directory and skips symbolic links. Keep templates, reference files, manifests, and metadata outside the input directory.

```bash
mkdir -p output
python scripts/filter_samples.py datasets/my-material/my-temperature/my-format 10 output/my-material-10.zip --seed 42
```

Omit `--seed` for a fresh random selection. Use the same seed, input filenames, and Python version to reproduce the selection. The destination directory must exist. The filter requires a new ZIP path and writes exactly the requested number of files.

## Verification

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs the tests on pull requests and pushes to `main`. Bundle publication and selector catalog updates are separate from this filter.

## Acknowledgments and funding

The European Union’s Horizon Europe programme supported TARA through the **APRENDE** project (Grant Agreement No. 101061262). The **Autorité de Sûreté Nucléaire et de Radioprotection (ASNR)** develops TARA within APRENDE’s Task 4.2 (Thermal Neutron Scattering).

<div align="center">
  <img src="logo/aprende_logo.png" alt="APRENDE project logo" width="200">
</div>
