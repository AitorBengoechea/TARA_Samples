# Command-line utilization

[← Utilization](../utilization.md)

Direct scientific Python usage and the export CLI require a compatible
scientific environment using Python 3.13 or newer.

The local interface, Python ENDF request API and CLI accept 1–1,000 stochastic
samples plus the automatic unperturbed reference. The candidate population
is not limited by this request bound. Counts are also checked against the
available candidates and a shortage is reported if too few samples qualify. For
example, after managed installation on Linux/WSL, generate 10 stochastic
graphite samples from the repository root (dataset with a public source declaration):

```bash
mkdir -p output
.tara-local/venv/bin/python -m tara_samples.export.generate_sample_endf graphite 293.6 10 output/graphite-10.zip \
  --seed 42 \
  --njoy "$PWD/.tara-local/njoy-build/njoy"
```

Use a new ZIP filename. For the historical graphite dataset, add `--base-endf /path/to/compatible-neutron.endf`.
The local application and export CLI use [ensemble-based statistical selection](selection.md).
The seed reproduces calibration and clustering for the same dataset and runtime.
Each successful ENDF export contains N+1 tapes for N requested stochastic samples:
`samples/sample_0.endf` is the unperturbed reference (dataset sample ID 0), followed by
`samples/sample_1.endf` through `samples/sample_N.endf` in ascending selected dataset-ID order,
without zero padding. Extract the ZIP and open the root `report.html` in a browser
for a self-contained, printable scientific report, including actual selection and verification scope.
The root `manifest.json` preserves the
original `sample_id`, the sequential `export_index` and `file` for the separate
reference record and each stochastic sample, plus policy provenance and the
selection-plan checksum. All tapes pass backend-specific file and temperature
validation; the mandatory NJOY ACE spot check remains on the first stochastic
sample. With an existing compatible environment, use its Python and NJOY
executable instead.

## Portable selected ensemble

The current validated export also contains `ensemble.h5` (portable schema 1 over the compact schema-6 representation) and `export_ensemble`. The portable file contains the selected reference and stochastic reconstruction records, selected thermodynamic values at the request temperature, original sample-ID mapping and provenance. It does not contain the full source population. Export indices 0 through N match the ENDF filenames; the manifest binds those indices to the original dataset IDs.

Extract the ZIP into a new directory. Keep `ensemble.h5`, `manifest.json` and `export_ensemble` together. With an already installed compatible Python 3.13+ environment, set `TARA_SAMPLES_ROOT` to a checkout supporting portable schema 1 (if not already importable) and optionally `TARA_SAMPLES_PYTHON` to its scientific interpreter. From the extracted directory:

```bash
bash export_ensemble --help
bash export_ensemble info
bash export_ensemble thermodynamics
bash export_ensemble vdos
# Alternatively, on a fresh output directory:
mkdir all-exports
bash export_ensemble all --output-dir all-exports
```

The commands above are alternatives: run `all` in a fresh output directory instead of after individual exports (existing output paths are never overwritten). Use `--output-dir EXISTING_DIRECTORY` to choose another destination. `leapr` and `ncmat` export engine-specific input decks when the relevant reconstruction records exist; `all` skips absent formats. VDOS CSV uses eV and inverse eV, with blank cells outside a sample's support. Thermodynamics CSV carries the stored physical units when available, otherwise explicitly native TARA units. `info` and `thermodynamics` require NumPy and PyTables but not TARA. For VDOS and deck reconstruction, use the TARA runtime recorded in the archive. No original dataset, NJOY executable, GUI or reselection is needed; the wrapper never installs software.

The equivalent Python module is `python -m tara_samples.ensemble /path/to/ensemble.h5 info`. Python callers can use `from tara_samples import Ensemble` to access the extracted portable file; its methods operate on export indices, not original dataset IDs. An adjacent manifest is checked when available. `Ensemble(path).vdos_statistics()` reads the stored selected-only energy grid (eV), mean, population SD and extrema (inverse eV) and selected count without TARA or replay. It returns `None` for historical portable files without these optional statistics. See [native portable ensemble tests](validation.md#portable-ensemble).

## On-demand XS export

Choose the XS backend independently of the MF7 generation and report engines.
Both options require the original adjacent `ensemble.h5` and `manifest.json`
from an XS checksum-enabled archive. The default remains NJOY for existing
callers. NJOY processes the delivered ENDF files: keep `samples/`, provide the
exact base neutron evaluation, and use the recorded TARA/NJOY/parser runtime.
NCrystal evaluates compatible monoatomic solid reconstructed NCMAT models
using the recorded TARA revision and, when recorded, NCrystal version. It
requires neither the ENDF files nor NJOY/base-neutron inputs. The NCrystal
result describes the model, not the numerical XS of the delivered ENDF.
Historical bundles without the ordered checksum retain other portable exports.

```bash
mkdir njoy-xs ncrystal-xs
bash export_ensemble xs --backend njoy --base-endf /path/to/neutron.endf \
  --njoy-exec /path/to/njoy --output-dir njoy-xs
bash export_ensemble xs --backend ncrystal --energy-file energies.txt \
  --n-jobs 4 --output-dir ncrystal-xs
```

Keep outputs from different engines in separate directories. The command
prints the chosen engine; the Python result records its runtime and input
hashes. The original neutron digest is in `ace_validation.base_endf_sha256`.
No automatic download occurs for either explicit XS engine.

The default array is 1,000 log-spaced incident energies from 10^-5 to 1 eV.
The optional energy file contains one energy in eV per line, without a header.
Custom order and repeated values are preserved. Positive energies must be
within the supported request domain, at most 5 eV. Unsupported
coordinates fail explicitly. The two CSVs, `xs_total.csv` and `xs_inelastic.csv`,
contain `energy_ev,sample_0,...,sample_N` with cross sections in barns.
Both are published together, without overwriting existing files.
The `all` command deliberately excludes XS. For repeated NJOY usage set
`TARA_SAMPLES_BASE_ENDF` and `TARA_NJOY_EXEC` to the verified local paths.

```python
import numpy as np
from tara_samples import Ensemble

ensemble = Ensemble("ensemble.h5")
energy = np.geomspace(1e-5, 5.0, 2000)
result = ensemble.cross_sections(energy, backend="ncrystal", n_jobs=-1)
# Or choose backend="njoy" and supply base_endf and njoy_exec.
# result.total_barn and result.inelastic_barn: rows are export indices,
# columns follow result.energy_ev exactly.
```

Use `ensemble.export_xs(directory, energy, backend="ncrystal")` or
`ensemble.export_xs(directory, energy, backend="njoy", base_endf=..., njoy_exec=...)`
to write the CSV pair directly. The original source dataset and MF7
regeneration are not needed. See [scientific XS conventions](endf_export.md#thermal-scattering-cross-sections).

## Base neutron evaluation

New schema-6 datasets with `external_sources` version 1 identify the exact
neutron evaluation used for the mandatory NJOY ACE processing check. The
original thermal reconstruction inputs are not needed during utilization.
Both NJOY and NCrystal export use the same neutron input policy:

- A declared public URL is acquired temporarily and must match its recorded SHA-256.
- `--base-endf` provides an offline copy; its SHA-256 must match a declared source.
- Local-only declarations and historical datasets require `--base-endf`.
- A historical dataset has no expected base digest; its existing explicit-file
  and ACE digest checks remain in force. A different declared evaluation is
  never substituted silently.

The Python `generate_bundle` API likewise accepts `base_endf=None`. For new
sources, the archive manifest records `ace_validation.base_endf_source` with the
observed acquisition mode, library, filename, SHA-256 and public URL (when
actually downloaded). No local or temporary path is recorded. The report names
the base evaluation. `ace_validation.base_endf_sha256` remains the digest of the
actual ACE input in both historical and new exports. Remote and matching local
acquisition may legitimately differ in manifest provenance; the exact-bundle
comparator reports this difference rather than silently ignoring it.

## Input lifetime

Keep the dataset and base ENDF immutable during each request. New declared
inputs are snapshotted in a private temporary directory and removed after
success or ordinary failure. Direct and local execution retain the snapshot
through packaging. Hosted validation removes the snapshot after calculating the report XS
and creating the accepted receipt; the separate packaging stage uses the
validated files and checksum-bound temporary summary and performs no
additional ACE or XS processing. Export compares
the dataset digest at the start and end of dataset use. The staged route binds
generation to the selection plan and validation/publication to the generated
file hashes. ACE checks its first sample and the base ENDF during conversion and
again when accepting the receipt. Staged packaging uses that accepted receipt
and the generated tapes. Digest checks compare observed bytes at these
boundaries. They cannot detect a change that is fully reverted between checks.

## Standalone file filter

The standalone filter selects from a directory of existing files. It uses the Python standard library and runs on Python 3.10 or later. Prepare one input directory containing only eligible stochastic sample files for one material, temperature, and format. The filter uses visible regular files directly inside the directory and skips symbolic links. Keep templates, reference files, manifests, and metadata outside that directory.

```bash
mkdir -p output
python -m tara_samples.selection.filter_samples datasets/my-material/my-temperature/my-format 10 output/my-material-10.zip --seed 42
```

Omit `--seed` for a fresh random selection. Use the same seed, input filenames, and Python version to reproduce the selection. The destination directory must exist. The filter requires a new ZIP path and writes exactly the requested number of files.

The file filter is separate from ensemble-based selection of compact HDF5 samples. See [ENDF processing](endf_export.md) for the backends and [performance](performance.md) for worker and profiling options.
