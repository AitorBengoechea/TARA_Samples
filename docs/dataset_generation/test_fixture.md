# Generated graphite integration fixture

This is a development and CI dataset, not a public scientific dataset.
It uses the current production generator, the registered graphite sources,
5,000 stochastic candidates (independent of the public generation budget)
and fixed seed 42. It uses 50 selected stochastic XS samples per
characterization temperature, rather than the production default of 1000.
Duplicate rejection and all
native production acceptance checks remain active. At least 1,000 accepted
samples are required for the maximum-request integration regression.

## Reuse the existing scientific environment

Run from the repository root with the prepared managed Python, or an already
qualified active scientific environment (including NJOY). No fixture command
installs packages, updates TARA or builds NJOY.

```bash
# Generate a fresh private fixture. Repeat when generator inputs change.
.tara-local/venv/bin/python -m tools.generate_test_fixture

# Verify existing fixture provenance without regeneration.
.tara-local/venv/bin/python -m tools.generate_test_fixture --check

# Run the native integration suites, with skips treated as failures.
.tara-local/venv/bin/python -m tools.generate_test_fixture --test

# Run a normal request against that verified fixture, not the public graphite.
.tara-local/venv/bin/python -m tools.generate_test_fixture --run \
    -m tara_samples.export.generate_sample_endf graphite 293.6 10 \
    .tara-local/fixture-export.zip --seed 42 --n-jobs 1 \
    --njoy "$PWD/.tara-local/njoy-build/njoy"
```

The default workspace is `.tara-local/monoatomic-solid-fixture` (graphite).
The separate CAT-00c polyethylene fixture uses `poliatomic-solid-fixture`
(see below). The reserved `liquid-fixture` (liquid water) is not implemented.
Select a different ignored private subdirectory or external workspace with `--workspace PATH`
(before `--run`). Use `--njoy PATH` if the executing NJOY is not the managed
binary or selected by `TARA_NJOY_EXEC`. For a script with its own NJOY option,
pass the same executable to that script. The runner propagates the verified
fixture catalogue directory and NJOY environment to child processes. Do not
set the internal fixture environment variable manually.

Each regeneration writes a new private run directory, including production
validation/performance reports and a fresh materials catalogue. The receipt
selects the current run only after successful acceptance, and is invalidated
before regeneration. Previous private runs are retained for review; remove
obsolete run directories yourself after confirming no process uses them.
The receipt checks the generator/shared source fingerprint, graphite
configuration, library registry, installed TARA commit/source fingerprint,
scientific dependency versions, NJOY checksum and exact HDF5/catalogue bytes.
Changes to unrelated utilization code need not trigger generation. Do not run
concurrent generation commands in the same workspace; use distinct workspaces
for parallel development campaigns.

The normal published catalogue is unchanged and remains the default. Unit and
historical compatibility tests retain their existing purpose-built inputs;
public catalogue/documentation validation still checks the public files.

## Preview selected cross-section variability

The material documentation generator reads the stored XS summary without
recalculating cross sections or modifying the HDF5. Use the verified fixture
runner to create a private standalone preview alongside the current fixture
run; the published graphite page and figures are not touched.

```bash
.tara-local/venv/bin/python -m tools.generate_test_fixture --run -c '
import os
from pathlib import Path
from tools.update_material_documentation import generate
root = Path(os.environ["TARA_SAMPLES_TEST_MATERIALS"]).parent
(root / "docs").mkdir(exist_ok=True)
generate(root, selected="graphite")
generate(root, selected="graphite", check=True)
print(root / "docs/materials/graphite.html")
'
```

If using a non-default fixture workspace, pass `--workspace PATH` before
`--run`. Open the printed HTML file locally. It embeds the total and
inelastic thermal-scattering plots for each of the four temperatures and
identifies the subset size and recorded backend. The bands characterize
the selected thermodynamic-coverage subset, not the full stochastic
population. A historical dataset without a stored XS summary retains the
existing pending-characterization section. Do not commit private previews.

## Pull-request integration

The native workflow installs the pinned common TARA revision and qualified
NJOY release on a cold runner. Exact compatible runtime caches contain only
the Python environment, executable and installation receipts. Cache hits
are verified offline before use. Source acquisition uses the production
registry/digest validation; neither acquired input evaluations nor generated
HDF5, report outputs or test evidence are added to the runtime cache.
The workflow runs four independent native shards (core, NCrystal writer,
NJOY-generated XS, NCrystal-generated XS) in parallel on separate runners.
Each generates a new verified fixture, regardless of cache hit. Only the core
shard saves a cold runtime cache; all shards retain the same strict runtime
verification. The aggregate `graphite` check succeeds only when every shard
succeeds. The default local `--test` still runs the entire suite; use
`--test core`, `--test writer`, `--test xs-njoy` or `--test xs-ncrystal`
for a targeted native shard against a verified fixture.

The native suite runs the existing native generator tests and all current
native real-graphite utilization tests, including maximum-size portable replay
and small real exports through NJOY and NCrystal. Add future native integration
classes to `tests/native_fixture_suite.py`. Newly discovered tests default to
the core shard unless explicitly assigned; duplicate test IDs and empty shards
are rejected. The batch-density replay check requires exact grids, physical lengths and zero
patterns, finite nonnegative float64 values, and at most one ULP of difference
for nonzero density values across batch sizes. This narrowly bounded numerical
criterion covers the observed single-ULP roundoff on fresh graphite. Scalar
thermodynamic tolerances and exact thread-count and portable replay checks
remain unchanged. No test may silently skip in this suite. The existing fast CI and public scientific collection checks remain
independent. Require the aggregate `graphite` job through repository branch rules
after the first successful cold and warm workflow qualification. No fixture
or restricted input is committed, published or uploaded as a CI artifact.

## Private polyethylene fixture (CAT-00c–CAT-00e)

Use an isolated scientific Python environment with TARA candidate revision
`88ec3b8fe4c1bc018dff58ff27e2fec69e4d0c1e` and the existing qualified NJOY
binary. The runner does not install or update TARA. Pass the exact checkout
of this TARA revision; the runner snapshots the committed PE NCMAT and H1/C12
neutron files from its tests/fixtures directory, checking and recording their
SHA-256 identities. It never writes to that checkout or the public material
definitions/catalogue.

```bash
python -m tools.generate_test_fixture --fixture polyatomic-solid --tara-checkout /path/to/TARA
python -m tools.generate_test_fixture --fixture polyatomic-solid --check
python -m tools.generate_test_fixture --fixture polyatomic-solid --test
```

All commands accept the existing `--workspace` and `--njoy` options.
The private run contains separate NCMAT-only polyethylene_h and polyethylene_c
definitions, candidate counts 8 and 4 (two H origin cases and one C case),
seed 42, fixed topology and a common requested XS count of two at each
of 293.6, 600, 900 and 1200 K. Duplicate rejection, compact storage, normal
publication acceptance, and the unchanged Kennard–Stone selection policy
apply; actual accepted counts are reported. The diagnostic sampling bounds
are not a scientific uncertainty calibration.

The generator uses the selected natural H/C component's MF7 from the full
reconstructed NCMAT, paired with the matching neutron evaluation using
TARA's validator. THERMR uses the existing 5 eV processing domain;
the 1000-point 1e-5–1 eV curves are per selected principal atom (NATOM=1),
not compound-averaged XS. Only selected IDs, summaries, input hashes and
both engine identities are persisted. The `--test` control independently
regenerates the selected native MF7 and runs the verbose TARA THERMR deck
from disposable source-free HDF5 copies with only the matching neutron
inputs. It checks all four temperatures for each material against the
stored summaries with exact array comparisons. No native test is skipped.
The complete polyatomic `--test` also exercises the CAT-00d real CLI and
authenticated local HTTP routes at 293.6 K using the same fixed seed and
statistical selection (two stochastic H samples and one C sample, each with
reference ID 0). It checks original IDs, temperature, selected atom,
matching neutron input, first-stochastic ACE spot check, manifest hashes,
source-free portable replay, exact selected MF7 numeric fields and direct
THERMR XS comparison. Invalid component/input, unsupported writer/backend,
and occupied destination controls must fail without publication. The local
HTTP test is not a manual graphical-browser qualification.

### Export and local interface

Use the verified receipt for the current candidate runtime; do not install
or change the project-wide TARA pin through these commands. In the following
example, `python` is the already prepared scientific interpreter in the
active candidate environment, and `workspace` identifies the existing
accepted fixture. Pass the same NJOY executable to the runner and child
process. Edit the workspace path if a non-default directory was used.

```bash
(
    set -Eeuo pipefail
    repo="$(pwd -P)"
    workspace="$repo/.tara-local/poliatomic-solid-fixture"
    njoy="$(python -c 'from tools.generate_test_fixture import _njoy_path; print(_njoy_path())')"
    python -m tools.generate_test_fixture --fixture polyatomic-solid \
        --workspace "$workspace" --njoy "$njoy" --check
    run="$(python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p / json.loads((p/"fixture.json").read_text())["run"])' "$workspace")"
    exports="$(mktemp -d "$workspace/exports.XXXXXXXX")"

    for material in polyethylene_h polyethylene_c; do
        if [[ "$material" == polyethylene_h ]]; then
            neutron="$run/inputs/n_1-H-001g.jeff"
            count=2
        else
            neutron="$run/inputs/n_6-C-012g.jeff"
            count=1
        fi

        python -m tools.generate_test_fixture --fixture polyatomic-solid \
            --workspace "$workspace" --njoy "$njoy" --run \
            -m tara_samples.export.generate_sample_endf "$material" 293.6 "$count" \
            "$exports/$material.zip" --backend ncrystal --sample-writer native \
            --elastic-mode mixed --seed 42 --n-jobs 1 --njoy "$njoy" \
            --base-endf "$neutron"

        # Run on the graphical laptop. Close the application when idle
        # after completing the request and downloading the report and ZIP.
        python -m tools.generate_test_fixture --fixture polyatomic-solid \
            --workspace "$workspace" --njoy "$njoy" --run \
            -m tara_samples.local.launch --active-env --material "$material" \
            --base-endf "$neutron" --njoy "$njoy" --n-jobs 1 \
            --output "$exports/local-$material"
    done
    echo "Private result directory: $exports"
)
```

For each graphical request select the displayed material, 293.6 K and the
small count above. Check progress, selected component, successful validation
and ACE status, report opening, ZIP and manifest downloads, and idle Close
application. Record the manifest's actual planned IDs; interactive selection
does not expose the CLI seed. The automated fixed-seed HTTP test compares
CLI and local request identity under identical selection settings. Never
require different seeds to select identical IDs.

These are restricted development fixtures. The result is a selected natural
element evaluation from the intact solid, not a bulk mixture or a fully
evaluated compound transport library. Only native mixed-elastic MF7 export
and matching NJOY processing are supported for these selected H/C cases.
One-pass export, direct NCrystal model XS, NJOY LEAPR generation for these
NCMAT-only datasets, hosted PE requests, liquids and joint-species sampling
are outside this qualification.

### Consolidated qualification evidence

Preserve successful and failed validation logs and the two fixture receipts
with the actual candidate/source/runtime identities, accepted counts,
reference/selected IDs, native controls and artifact hashes. Use `--check`
to revalidate unchanged fixtures; rerun `--test` on a new platform or
changed runtime, not simply because this Markdown changes. Generate fresh
fixtures in a separate private workspace if the generation/runtime/input
fingerprint differs. Record all fast-suite skips and require the complete
native tests without skips.

The laptop must execute the real native CLI/local test and manual graphical
checks. For HPC, repeat the affected production generation and native fixture
tests within an actual single-node scheduler allocation using the site's
authorized resources and the same candidate revision; record the allocation,
worker/thread settings, software and source receipts, and actual test results.
An HPC login-node test, hosted test or prerequisite check is not compute-node
qualification. Neither native fixture execution nor this guide changes the
installed project-wide dependency pin, public catalogue or publication
authorization. Retain private artifacts and logs outside tracked files.
