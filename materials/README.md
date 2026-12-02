# Local material datasets

Generated or downloaded schema-6 files are named `<material_id>.h5`, directly in this directory. `manifest.json` catalogs them. Run `python create_dataset.py --manifest-only` from the repository root to regenerate the manifest without the original inputs or TARA. The HDF5 files and generated manifest are ignored by Git; distribute reviewed collections through separate versioned release assets or a scientific archive. See [dataset format](../docs/dataset_format.md).
