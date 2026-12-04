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

## Public interface preview

The [web interface](https://aitorbengoechea.github.io/TARA_Samples/) currently simulates requests; it does not dispatch workflows, authenticate users, or generate ENDF files. The existing CLI and GitHub Actions pilot remain the real export routes.

To build and serve the same static files used by GitHub Pages from the repository root:

```bash
python scripts/build_public_site.py output/public-site
python -m http.server 8000 --bind 127.0.0.1 --directory output/public-site
```

Open <http://localhost:8000/>. Choose a new output directory for each build. The builder publishes only the preview HTML and its two original logo assets.

To enable deployment, a repository administrator selects **Settings → Pages → Build and deployment → Source → GitHub Actions**. The **Publish public interface** workflow builds the site on relevant pull requests and publishes only from `main`. Enable Pages before merging; if necessary, manually run the publishing workflow from `main` after merging. Restrict the `github-pages` deployment environment to `main`. The deployment reports the actual site URL. Forks can enable their own Pages site independently. The README link points to the upstream project's site.

[Acknowledgments and funding](../README.md#acknowledgments-and-funding)
