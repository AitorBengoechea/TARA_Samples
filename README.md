<div align="center">
  <img src="logo/logo_mod.png" alt="TARA Samples — Precomputed vibrational spectra" width="600">
</div>

# TARA_Samples

Compact, reproducible phonon-spectrum datasets for thermal neutron scattering research, using the [TARA](https://github.com/AitorBengoechea/TARA) scientific engine.

**Development status:** v0.5.0 — integration of dataset generation into the existing public sample-filtering project. Schema 6 is implemented; the existing file-based filter is preserved. Direct filtering of compact HDF5 datasets and a stable utilization interface are planned for v0.6.0. Development material inputs and generated datasets are test resources, not an official scientific dataset collection.

TARA provides the scientific sampling, deterministic spectrum reconstruction and nuclear data algorithms. TARA_Samples manages sampling runs, stores compact material datasets, validates reconstruction, and selects and packages existing individual sample files. The two repositories are developed together: changes to the sampling and reconstruction contract must preserve compatibility with supported compact datasets.

## Choose your workflow

| Goal | Entry point |
|---|---|
| Generate compact datasets | `create_dataset.py` |
| Configure a sampling experiment | `dataset_parameters.py` and `sampling_parameters.py` |
| Inspect material metadata | `examples/inspect_dataset.py` |
| Reconstruct a phonon spectrum | `examples/reconstruct_spectrum.py` |
| Select existing individual sample files into a ZIP | `scripts/filter_samples.py` |

## Dataset generation

Clone the repository (existing local users can keep their checkout). Use Python 3.13 and an isolated environment. The supported installation is an **editable installation from a working checkout**; the two parameter files and input/output directories belong to that checkout. Do not edit installed copies in site-packages or use a wheel as a dataset workspace.

```bash
git clone https://github.com/AitorBengoechea/TARA_Samples.git
cd TARA_Samples
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

This installs metadata/catalog dependencies only. For generation or spectrum replay, install TARA from its `main` branch or a compatible local checkout using [installation instructions](docs/installation.md). Never install an unrelated package named `tara` from an index. Record the actual TARA revision and environment when generating or reproducing scientific datasets.

1. Place authorized LEAPR and/or NCMAT input files in `source_materials/<material>/`.
2. Define each material in `dataset_parameters.py` using its actual source library, target atom, state and reference format.
3. Set the sample count, perturbation limits and sampling strategy in `sampling_parameters.py`. Comments explain choices and units; editing internal modules is unnecessary.
4. Check inputs and generate locally (or submit with Slurm):

```bash
python create_dataset.py --check-inputs
python create_dataset.py
```

For an HPC cluster, see [Slurm instructions](cluster_sampling/README.md). NJOY is required for LEAPR-based output acceptance; make the executable discoverable with `TARA_NJOY_EXEC` or `PATH`. NCrystal and the Liquids plugin are currently installed by TARA's own dependency specification, even when not needed by a particular operation. No institution-specific paths are required.

## Dataset layout

```text
materials/
  manifest.json
  graphite.h5
  water.h5
```

The material inputs and generated datasets currently used for development are test data, not an official scientific dataset release. They will be reviewed and updated separately before scientific publication.

Discover materials through `materials/manifest.json` and resolve each ID to `materials/<material_id>.h5`. The manifest lists the stochastic sample count, reference availability and format, supported calculation engines, material state, atomic species, sampling temperature and nuclear data library. The HDF5 file is authoritative for detailed scientific metadata. Supported engines describe reconstruction capabilities; supported calculation temperatures depend on the material model.

Each HDF5 file contains the standardized reference, original dimensionless multipliers, realized energy-domain boundaries, sampling configuration, engine-specific reconstruction parameters and provenance. Reference ID 0 is separate from positive stochastic sample IDs. Full perturbed arrays are not stored; reconstruct them with the compatible TARA public API. The manifest is regenerated without the original source files or TARA:

```bash
python create_dataset.py --manifest-only
```

All selected materials are sampled and validated before publication. One random spectrum per available engine/material is replayed from staged storage and compared with its original spectrum, then used for live ENDF MF7/MT4 acceptance. These checks are smoke tests, not a physical validation of every sample. No permanent ENDF outputs or validation records are stored. Old v0.3.x files are not migrated automatically.

## Inspect and reconstruct

```bash
python examples/inspect_dataset.py materials/graphite.h5
python examples/reconstruct_spectrum.py materials/graphite.h5 1
```

Metadata inspection does not need TARA. Spectrum reconstruction requires the compatible TARA public API but does not execute NJOY or NCrystal. Both examples are read-only. Use sample ID `0` to retrieve the reference.

## Existing file-based sample filter

This command works on directories of individual sample files. It does not read schema-6 HDF5 files; that integration is planned for v0.6.0.

The standalone filter uses Python 3.10 or later and the Python standard library. The generation project uses Python 3.13.

Prepare one input directory containing only eligible stochastic sample files for one material, temperature, and format. The filter uses visible regular files directly inside that directory and skips symbolic links. Keep templates, reference files, manifests, and metadata outside the input directory.

```bash
mkdir -p output
python scripts/filter_samples.py datasets/my-material/my-temperature/my-format 10 output/my-material-10.zip --seed 42
```

Omit `--seed` for a fresh random selection. Use the same seed, input filenames, and Python version to reproduce the selection. The destination directory must exist. The filter requires a new ZIP path and writes exactly the requested number of files.

## Planned compact-dataset filtering and publication

The following describes the intended future HDF5 integration, not the current file-based CLI:

1. **Discover and validate.** Use the input manifest to narrow the material list. Check the selected file’s schema, identity, sample counts, and reconstruction metadata.
2. **Select by sample ID.** Apply criteria to stored metadata and perturbation parameters first. Preserve the original IDs and treat the source datasets as read-only.
3. **Reconstruct when needed.** For criteria that depend on the numerical spectrum, use TARA’s public reconstruction API with the stored reference, configuration, and perturbations. Reconstruction evaluates an existing realization without rerunning stochastic sampling.
4. **Package offline.** Record the source dataset and selected sample IDs in the bundle manifest. Any LEAPR, ENDF (MF7), or ACE downloads require offline preparation and validation. Once a ZIP is published, register its versioned URL, size, and SHA-256 checksum in the selector’s `catalog.json`. The selector links to existing bundles.

## Documentation

| Guide | Purpose |
|---|---|
| [Installation](docs/installation.md) | Python, TARA source, native engines and provenance |
| [Material configuration](docs/material_parameters.md) | Source inputs and evaluation settings |
| [Sampling configuration](docs/sampling_parameters.md) | Scientific settings and practical advice |
| [Scientific methodology](docs/scientific_methodology.md) | Numerical reproduction and acceptance criteria |
| [Dataset format](docs/dataset_format.md) | Exact HDF5 and manifest contract |
| [HPC execution](cluster_sampling/README.md) | Local Slurm setup |
| [Examples](examples/README.md) | Read metadata and reconstruct one sample |
| [Development and migration](docs/public_release.md) | CI, Git migration, release and data rights checklist |
| [Roadmap](docs/roadmap.md) | Planned releases and scope |

## Verification

Run the existing standalone filter tests without installing scientific dependencies:

```bash
python -m unittest discover -s tests -p test_filter_samples.py -v
```

In the compatible TARA environment, run the combined suite:

```bash
python -m unittest discover -s tests -v
```

GitHub Actions separates file-based filtering, dataset metadata and scientific replay tests. The scientific replay job installs TARA from `main` and logs the resolved commit to verify coordinated development. No repository variable is required. Dataset provenance retains the actual TARA installation identity; reproducing a historical dataset may require its original revision. Full replay CI rejects skipped tests. The tests use numerical replay and synthetic engine fixtures, not live NJOY or NCrystal calculations; real engine acceptance is a separate release check.

Runtime image publication is separate from the filter and dataset generation. Its workflow is manual-only until the runtime build files and smoke test are restored and verified.

## Citation

If you use TARA_Samples in scientific work, please cite the software and the TARA scientific engine. For the current development version, use the following provisional software reference:

> *TARA_Samples*. Compact, reproducible phonon-spectrum datasets for thermal neutron scattering research. Version 0.5.0 (development version). https://github.com/AitorBengoechea/TARA_Samples

```bibtex
@misc{TARA_Samples_v050,
  title        = {{TARA\_Samples}: Compact, reproducible phonon-spectrum datasets for thermal neutron scattering research},
  howpublished = {Software, version 0.5.0 (development version)},
  url          = {https://github.com/AitorBengoechea/TARA_Samples}
}
```

Also cite [TARA](https://github.com/AitorBengoechea/TARA) using the version or revision actually used, the original nuclear data evaluations and reference spectra, and the nuclear data processing software used in your work, where applicable. When citing generated results, record the TARA_Samples version or commit, TARA revision and dataset identifier. Author attribution and any publication or DOI will be added when confirmed; no DOI is currently assigned to this software reference.

## License

The software is licensed under [Apache-2.0](LICENSE). Dataset and original source input redistribution rights are separate. Generated HDF5 files and original source inputs are excluded from Git by default; review any already tracked files before publication. Scientific dataset collections will be reviewed and released separately. See [public release preparation](docs/public_release.md).

## Acknowledgments and funding

The European Union’s Horizon Europe programme supported TARA through the **APRENDE** project (Grant Agreement No. 101061262). The **Autorité de Sûreté Nucléaire et de Radioprotection (ASNR)** develops TARA within APRENDE’s Task 4.2 (Thermal Neutron Scattering).

<div align="center">
  <img src="logo/aprende_logo.png" alt="APRENDE project logo" width="200">
</div>
