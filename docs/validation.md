# Validation and scientific qualification

Separate regression tests, native scientific acceptance, publication validation, reproducibility and real platform qualification. Success at one level does not establish success at another. Exploratory ensemble statistics are not experimentally validated uncertainty bounds.

## Regression tests

From the repository root with compatible dependencies:

```bash
python -m unittest discover -s tests/samples_tests -t . -v
python -m unittest discover -s tests/generator_tests -t . -v
python -m unittest discover -s tests/shared_tests -t . -v
```

Generator tests are grouped into unit, integration and native suites, with shared fixtures. Utilization tests cover selection, replay, native export, interface and reports. Shared tests protect co-versioned contracts. Record actual passed, failed and skipped results. See [generator acceptance](dataset_generation/validation.md) and [utilization qualification](tara_samples/validation.md) for native procedures. The controlled refactoring and performance comparisons are separate from routine regression tests.

## Documentation and publication

The [material catalogue](materials.md) and individual pages derive from the public HDF5 and [manifest](../materials/manifest.json). Fixed-VDOS solids use one interactive HTML page and the reference PDOS figure. Historical other-model datasets retain the existing fallback presentation until their scientific model is qualified. Do not edit generated pages or figures directly. The renderer does not replay spectra, run TARA or calculate new scientific properties. It preserves recorded absolute statistics and marks unavailable characterization as pending.

Install NumPy, SciPy and PyTables in the documentation environment. From the repository root:

```bash
python -m tools.check_material_publication --catalogue-only
python tools/update_material_documentation.py
python tools/update_materials_readme.py
python tools/update_material_documentation.py --check
python tools/update_materials_readme.py --check
```

`--material graphite` regenerates one material; `--check` is read-only. The cleanup removes only generated obsolete files. For a local preview of the complete Pages site (use a new output directory):

```bash
mkdir -p output
python -m tools.build_publication_site --output output/publication-site --revision "$(git rev-parse HEAD)"
python -m http.server 8000 --bind 127.0.0.1 --directory output/publication-site
```

The revision must identify the exact public dataset snapshot. The root preview remains a simulation; `catalogue.html` and `materials/<material_id>.html` contain the scientific documentation. The site includes no HDF5 or restricted source inputs; downloads refer to exact public repository revisions.

### New or replaced public datasets

First complete the [generator's publication validation and native acceptance](dataset_generation/validation.md#validate-a-new-public-dataset). Transfer the accepted HDF5 and its matching manifest entry together; preserve the entries for all other published materials. Do not copy restricted inputs or local validation evidence into the public collection. With `BASE_REVISION` set to the full, verified target `main` commit before the dataset changes, run:

```bash
python -m tools.check_material_publication --base "$BASE_REVISION"
```

The collection check compares actual HDF5 bytes and paths to the baseline Git tree. Added, replaced and renamed files must pass the complete current storage gate; byte-identical historical files use their supported legacy structure. Every public HDF5 file must have exactly one corresponding manifest entry matching its inspected metadata. Missing files, unlisted files, nested HDF5 files, symlinks, invalid schemas and inconsistent catalogue entries fail the check. Neither the check nor documentation generation rewrites the manifest or HDF5 files. `--catalogue-only` is explicitly for maintenance, not qualification of new publications.

## Automatic publication

Pull request CI (`Check sample filter` / `test`) validates the prospective merged tree against the PR base, performs strict storage validation for changed datasets, regenerates and checks the documentation, and verifies the complete site. Generated documentation may be regenerated automatically on `main`.

The [documentation workflow](../.github/workflows/update-material-documentation.yml) validates every push to `main` against its previous commit and commits only generated documentation changes. It deploys one combined Pages artifact containing the simulation preview and material documentation. The [interface workflow](../.github/workflows/publish-public-interface.yml) independently tests the preview but does not deploy. A repository administrator selects **Settings → Pages → Build and deployment → Source → GitHub Actions** and restricts deployment to `main`.

A manual documentation workflow run on `main` with full `base_revision` repeats the strict publication comparison. Leaving it empty is catalogue-only maintenance, not qualification of new data. Missing or unavailable comparison commits fail. The publisher requires normal push permission; it never bypasses branch protection. Bot commits do not recursively trigger the workflow. Review the required checks and actual deployment after merge. Protect restricted inputs and validation logs from publication.
