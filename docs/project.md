# Project documentation

TARA_Samples distributes existing stochastic thermal scattering law samples. [TARA](https://github.com/AitorBengoechea/TARA) provides scientific processing and reconstruction, and the independent `dataset_generation_with_tara` project generates the official source datasets.

## Standalone file filter

The standalone filter selects from a directory of existing files. It uses the Python standard library and runs on Python 3.10 or later. Prepare one input directory containing only eligible stochastic sample files for one material, temperature, and format. The filter uses visible regular files directly inside the directory and skips symbolic links. Keep templates, reference files, manifests, and metadata outside that directory.

```bash
mkdir -p output
python scripts/filter_samples.py datasets/my-material/my-temperature/my-format 10 output/my-material-10.zip --seed 42
```

Omit `--seed` for a fresh random selection. Use the same seed, input filenames, and Python version to reproduce the selection. The destination directory must exist. The filter requires a new ZIP path and writes exactly the requested number of files.

## Catalogue maintenance and verification

After updating [the material manifest](../materials/manifest.json), regenerate the tables and test from the repository root.

```bash
python scripts/update_materials_readme.py
python scripts/update_materials_readme.py --check
python -m unittest discover -s tests -v
```

Include the regenerated README and updated manifest in the same pull request. GitHub Actions runs the tests and checks that the tables match the manifest on pull requests and pushes to `main`. See the [runtime documentation](../.github/runtime/README.md) for the container build status.

## Acknowledgments and funding

The European Union’s Horizon Europe programme supported TARA through the **APRENDE** project (Grant Agreement No. 101061262). The **Autorité de Sûreté Nucléaire et de Radioprotection (ASNR)** develops TARA within APRENDE’s Task 4.2 (Thermal Neutron Scattering).

<div align="center">
  <img src="../logo/aprende_logo.png" alt="APRENDE project logo" width="200">
</div>
