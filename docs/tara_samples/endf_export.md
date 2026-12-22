# Thermal scattering law and ENDF export

[← Utilization](../utilization.md)

NJOY is the default backend for local and hosted export. The [command-line guide](command_line.md) gives the NJOY command, input immutability and ZIP contract. Both routes require successful file validation and the mandatory first-stochastic-sample NJOY ACE check; the check is not a full physics validation of every tape.

For local and hosted NJOY exports, full-tape validation and the requested-temperature check remain mandatory. The encoded temperature is obtained from the tuple returned by TARA's validation interface (rather than rereading the file); exactly one encoded temperature is still required.

## Execution provenance

The ZIP manifest identifies the engines that actually ran in `engine_roles`:
`endf_generation` selects the executed NJOY or NCrystal backend, while
`ace_validation` identifies NJOY in both routes. The existing `runtime` records
TARA and the observed NJOY executable SHA-256. A matching managed installation
receipt additionally supplies `njoy_release` and `njoy_commit`; an external or
hosted binary without a verified build receipt has no inferred release or
source revision. NCrystal generation records NCrystal and endf-parserpy versions;
XS provenance identifies the actual report engine and the required NJOY export runtime.
Native runtime identity is checked before and after
processing. Nuclear data library releases remain separate from software versions.
The portable selected HDF5 dataset records TARA replay provenance without the
ENDF/ACE engine identity. Historical datasets and bundles remain readable.

## Reading the evaluation report

The evaluation summary remains visible. Subsequent sections can be expanded
independently using their headings. Printing or saving as PDF includes the
content of all sections; without JavaScript all section content is visible.
The vibrational spectra and thermal scattering cross-section sections provide
static variability indicators for seeded and statistical selections: reference,
pointwise mean, mean ± population standard deviation (ddof=0), and observed
minimum–maximum. All selected stochastic evaluations are weighted equally,
excluding the reference. For VDOS statistics only, density outside physical
support is zero. The lower SD display bound is clipped at zero. These bands
are descriptive, not percentile intervals or experimentally qualified
uncertainty bounds. Individual curves are not embedded. Extract the archive
and use the numerical exports to produce your own plots.

## Thermal scattering cross sections

After ENDF validation and the mandatory NJOY ACE spot check, the report
prefers direct NCrystal scattering from the selected reconstructed NCMAT
models whenever an installed compatible engine and monoatomic solid records
are available, regardless of the MF7 generation backend. Without compatible
records or an installed NCrystal package, it retains the NJOY THERMR route
from the exact delivered ENDF files. A calculation failure does not silently
switch engines. The report is a descriptive variability indicator; NCrystal
model XS are not claimed to be numerically identical to delivered ENDF XS.
Both channels use barns, excluding absorption; native NCrystal is per atom,
whereas NJOY follows its native THERMR principal-scatterer convention.

The report uses 1,000 logarithmically spaced incident energies from 10^-5 to
1 eV. For the NJOY fallback, the existing controls (nbin=16, tolerance=0.001)
and 5 eV limit remain unchanged, except for the previously qualified 1.5 eV
fingerprint at graphite 293.6 K. The explicit NJOY numerical path retains
full 5 eV processing. Explicit NCrystal numerical export uses the native
model. Both accept caller-supplied positive energies up to 5 eV and preserve
order and repeats. Bragg-edge detail can be under-resolved by the report grid.

The manifest records the actual engine in `xs_report`, and the ordered
`xs_endf_set_sha256` binding still identifies the delivered ENDF population.
For NCrystal reports, `ncmat_set_sha256` separately binds the prepared model
inputs; `njoy_export_runtime` identifies the recorded runtime required by
explicit NJOY export, not another executed XS stage. Both set hashes use the
compact JSON array of [original sample ID, input SHA-256] pairs in export order.
No individual XS matrices or transient summary JSON are added to the archive
or HDF5. No scientific equivalence between model and ENDF is asserted.

Both XS paths use the existing bounded TARA worker resolver, with explicit
positive worker requests preserved subject to CPU/task limits. When the
NCrystal ENDF writer uses its default one-worker setting, an unspecified
XS worker request uses the existing automatic allocation instead. No new
calibration or worker heuristics are introduced.
See the [on-demand XS export instructions](command_line.md#on-demand-xs-export).

## Thermodynamic report statistics

For statistical selections with qualified physical characterization, the
report table uses the same reference-relative percentage convention as the
material pages: median and P5/P95 are signed deviations from the reference,
and population standard deviation is divided by the reference magnitude.
Reference values and histogram axes remain absolute in physical units. The
report statistics describe the selected stochastic ensemble, not the complete
published dataset. Zero reference values are displayed as N/A. Earlier
transient characterization plans without a median display N/A rather than
substituting the mean. This presentation does not alter selection, the
portable ensemble, or the evaluated ENDF files.

## NCrystal MF7 export

The command-line workflow accepts `--backend ncrystal` for solid monoatomic datasets with stored NCrystal reconstruction parameters. Explicitly selected H/C components of NCMAT-only solid datasets are supported by the native development route described below. It uses TARA to reconstruct the published sample IDs and prepare their VDOS for NCrystal. The command continues to use native NJOY by default. The hosted pilot uses NJOY.

### Selected polyatomic component (development route)

For the private polyethylene H/C cases, reconstruct the complete NCMAT model
and perturb only its explicitly selected dynamical element. TARA selects and
validates that element's native MF7 tape and its pairing with the compatible
neutron evaluation; companion component output is not delivered as part of
the selected-element bundle. Each selected ID, including reference ID 0,
produces one tape with its actual encoded temperature and SHA-256. The
first stochastic tape must pass the native NJOY ACE spot check before
publication.

Use `--backend ncrystal --sample-writer native --elastic-mode mixed --n-jobs 1`
in the candidate runtime. The manifest identifies `selected_component` and
`xs_basis: selected_principal_atom`. Report and on-demand NJOY XS use the
delivered ENDF and matching base neutron evaluation, with NATOM=1 and the
full 5 eV THERMR processing domain. They are in barns per selected principal
atom, not compound averages. The existing monoatomic direct-model and
optimized graphite routes are unchanged. The portable ensemble retains the
intact NCMAT reconstruction and does not require the original material
source. No one-pass writer, alternate elastic mode, direct NCrystal model
XS, LEAPR generation for NCMAT-only records, or hosted polyethylene route
is supported here.

See the [private fixture and qualification procedure](../dataset_generation/test_fixture.md#export-and-local-interface).
This development capability does not publish an evaluated polyethylene
dataset or change the project's managed TARA dependency.

## Export graphite

```bash
mkdir -p output
.tara-local/venv/bin/python -m tara_samples.export.generate_sample_endf graphite 293.6 10 output/graphite-ncrystal.zip \
  --backend ncrystal --seed 42 --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff \
  --njoy "$PWD/.tara-local/njoy-build/njoy"
```

By default NCrystal writes the ENDF files with its native writer. The archive contains eleven ENDF files under `samples/`: the native reference `sample_0.endf` and ten stochastic files `sample_1.endf` through `sample_10.endf`. At the archive root, `report.html` provides the offline evaluation report and `manifest.json` maps export indices to original dataset sample IDs. As in the NJOY route, one stochastic file must pass TARA’s NJOY ACE conversion before the ZIP is published.

## Experimental one-pass writer

The optional one-pass writer requires **NCrystal 4.4.6** and **endf-parserpy 0.19.0** with its compiled C++ serializer available. Use a separate qualified environment and a new ZIP filename; add `--sample-writer one_pass` to the NCrystal command. This writer is qualified for the graphite development fixture. The default elastic mode is `mixed`. Use `--elastic-mode` to request `greater` or `scaled`.

The first stochastic sample goes through both writers using the same prepared NCMAT path and converter options. The files must match byte for byte before the remaining samples are written. One batch-scoped isolated process installs the private writer hook and initializes the reference serializer once. Each stochastic spectrum still receives a fresh independent evaluation; no sample-dependent scientific data is reused. On the first mismatch, malformed reply, child error, timeout or parent-side failure, the worker is closed and publication stops. NCrystal still calculates the evaluation for each sample. Writer version 2 extracts the native reference's section identities and empty control records once, then transfers a compact template once to the isolated worker. The compiled serializer calculates the complete sample-specific records in one pass and updates the MF1 directory. It accepts variable section lengths and preserves the native reference's control formatting. The native writer remains the default. The common serializer can also accept independently evaluated ENDF data from other backends, while the current NJOY route continues to execute native LEAPR for every sample.

The manifest records the requested and encoded temperatures, selected IDs, reference and sample roles, runtime versions, elastic mode, NCMAT and ENDF digests, and the two control digests. A runtime mismatch, failed comparison, invalid tape, or failed ACE conversion stops the job before the ZIP becomes available. The comparison and extra process startup add overhead, especially for small requests.

With TARA 1.1.17 or later exposing `make_endf_parser`, every staged NCrystal tape is fully parsed using TARA's shared strict parser. TARA selects the compiled parser with control-record validation when supported and the Python parser otherwise. Older TARA revisions retain the original Python parser. A parsing failure is never retried. The existing MF7/MT4 single-temperature check and native same-input gate remain unchanged.

For one-pass exports with at least two stochastic samples and two allocated CPUs, the mandatory ACE check starts as soon as the first stochastic tape has passed the native same-input comparison and full validation. The serial writer continues with the remaining samples while the auxiliary native NJOY operation runs. A single CPU, singleton request or native writer retains the sequential check. The first sample and input digests are verified again before publication; a failed conversion or later sample failure prevents publication, and the workspace remains available until the auxiliary task finishes.

The default NCrystal writer allocation remains one. With `--sample-writer one_pass`, a positive explicit `--n-jobs N` requests up to N persistent writer processes after the first native control passes. Allocation is bounded by the remaining sample count and available CPU capacity, reserving one logical CPU for the auxiliary ACE check where available. The native writer remains serial; automatic `-1` is not supported for NCrystal. The parent prepares, validates and stages each sample, retaining deterministic archive order; only one conversion per writer is outstanding. NCrystal statistical selection remains serial.

Use `--profile PATH` to record opt-in stage timings for either NCrystal writer without changing the scientific archive. See [performance profiling](performance.md).

See [native qualification](validation.md#ncrystal-writer-comparison).
