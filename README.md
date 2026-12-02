<div align="center">
  <img src="logo/logo_mod.png" alt="TARA Samples — Precomputed vibrational spectra" width="600">
</div>

# TARA_Samples

TARA_Samples selects and packages existing samples for [TARA](https://github.com/AitorBengoechea/TARA). The independent `dataset_generation_with_tara` project generates the source ensembles. TARA provides the scientific operators and deterministic reconstruction API.

## Material datasets

The planned input contract for `dataset_generation_with_tara` v0.4.0 uses one self-contained HDF5 file per material. The complete `materials/` directory can be used with a compatible TARA environment and any engines needed for the requested processing.

```text
materials/
  manifest.json
  graphite.h5
```

The example shows one material. Discover materials through `materials/manifest.json` and resolve each ID to `materials/<material_id>.h5`. The manifest lists the stochastic sample count, reference availability and format, supported calculation engines, material state, atomic species, sampling temperature, and nuclear data library. The HDF5 file is authoritative for detailed scientific metadata. Supported engines describe reconstruction capabilities. The sampling temperature describes the source reference. Supported calculation temperatures depend on the material model. Downloadable formats are listed separately in the selector catalog.

Each HDF5 file stores the reference phonon spectrum, sampling-case configurations, topology boundaries, realized perturbation multipliers, engine reconstruction parameters, and provenance. Sample ID `0` is reserved for the reference. Stochastic samples use positive IDs that are unique within each material dataset.

The compact layout supersedes the older per-material HDF5 pair. Schema ID `6` is proposed. The final schema and TARA API signatures must be confirmed before implementing a production reader.

## Filtering and publication

1. **Discover and validate.** Use the input manifest to narrow the material list. Check the selected file’s schema, identity, sample counts, and reconstruction metadata.
2. **Select by sample ID.** Apply criteria to stored metadata and perturbation parameters first. Preserve the original IDs and treat the source datasets as read-only.
3. **Reconstruct when needed.** For criteria that depend on the numerical spectrum, use TARA’s public reconstruction API with the stored reference, configuration, and perturbations. Reconstruction evaluates an existing realization without rerunning stochastic sampling.
4. **Package offline.** Record the source dataset and selected sample IDs in the bundle manifest. Any LEAPR, ENDF (MF7), or ACE downloads require offline preparation and validation. Once a ZIP is published, register its versioned URL, size, and SHA-256 checksum in the selector’s `catalog.json`. The selector links to existing bundles.

## Current CLI (v0.2.0)

This command works on directories of individual sample files. Support for reading and filtering the compact HDF5 datasets is planned.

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
