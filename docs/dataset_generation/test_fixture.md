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
The reserved names for future fixture types are `poliatomic-solid-fixture`
(polyethylene) and `liquid-fixture` (liquid water); neither is implemented here.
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
