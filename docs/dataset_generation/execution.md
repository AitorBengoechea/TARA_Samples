# Laptop and HPC execution

[← Dataset generation](../generator.md)

Run from the repository root. First configure the selected materials and candidate counts as described in [configuration](configuration.md).

For development and CI, use the [generated graphite integration fixture](test_fixture.md)
with the existing scientific runtime; do not replace the published graphite dataset.

## Laptop execution

Prepare the scientific runtime below, then use its interpreter. The managed installation is one option, not a requirement for HPC or headless operation.

```bash
export TARA_NJOY_EXEC="$PWD/.tara-local/njoy-build/njoy"
.tara-local/venv/bin/python -m dataset_generation.create_dataset --check-inputs
.tara-local/venv/bin/python -m dataset_generation.create_dataset
```

Ordinary preflight does not create persistent inputs or outputs. Flat definitions acquire temporary verified source files during preflight and generation. Production creates `generated_materials/` only after successful preflight. It rejects output paths resolving into `materials/`, including aliases. Do not copy restricted inputs into the public collection. Use `--validation-temperature-k` to choose the independent native acceptance temperature for fixed-VDOS solids (default 293.6 K). This does not change the stored VDOS or the duplicate-detection temperature.

## Scientific environment and HPC

Before starting a new generation campaign, prepare or update TARA from official
`main` using [managed setup](../tara_samples/installation.md), or activate your
isolated scientific Python environment and update it explicitly on the laptop or
HPC login node with network access. Finish running calculations and queued jobs
using that environment before changing it. For an active environment:

```bash
(
    set -euo pipefail
    revision="$(git ls-remote --exit-code https://github.com/AitorBengoechea/TARA.git refs/heads/main | cut -f1)"
    [[ "$revision" =~ ^[0-9a-f]{40}$ ]]
    python -m pip install --upgrade --force-reinstall "tara[plot] @ git+https://github.com/AitorBengoechea/TARA.git@$revision"
    python -m pip check
    python - "$revision" <<'PY'
import json
import sys
from importlib.metadata import distribution

installed = json.loads(distribution("tara").read_text("direct_url.json") or "{}")
if installed.get("vcs_info", {}).get("commit_id") != sys.argv[1]:
    raise SystemExit("Installed TARA does not match the resolved main revision")
print("Installed TARA commit:", sys.argv[1])
PY
)
```

This explicit refresh may reinstall dependencies. The managed setup instead reuses
a verified current environment. Keep the environment unchanged for the duration
of a calculation, including queued HPC jobs; neither the dispatcher nor the Slurm
launcher installs packages. Select the prepared interpreter with `TARA_PYTHON`
if needed. The generation provenance records the installed revision and source
fingerprints. Activate the prepared TARA installation (including NCrystal,
endf-parserpy and the native dependencies required by the selected engines).
For NJOY, make `njoy` available on PATH or set `TARA_NJOY_EXEC` to the actual
executable path. Liquid production is not supported by the current production gate.
For Slurm execution, prepare the environment on the login node and review `hpc/launcher.sh` (partition, CPUs, time limit and environment). Submit from the repository root:

```bash
bash hpc/dispatch_manual.sh
```

The dispatcher runs `--check-inputs --stage-inputs <new-private-directory>` on the
login node before submission. It stages the verified flat-definition inputs
on shared storage under `hpc/.tara-inputs.*`, writes a receipt binding the
selected material definitions and source digests, and passes `--staged-inputs`
to the compute job. The compute node rechecks the receipt and copies the staged
bytes into its temporary workspace; it does not redownload sources. Keep
configuration and the scientific runtime unchanged while queued/running. Legacy
inputs still need to be accessible at their existing shared paths. The launcher
cleans the dispatcher-owned directory on ordinary exit or handled failure. If a
job is cancelled before launch or terminated abruptly, manually remove only the
printed staging directory after confirming no job is using it. Submission failures
normally remove the staging directory; ambiguous successful submission output
preserves it. The explicit `--staged-inputs` CLI never deletes a caller-owned
staging directory.

The dispatcher checks effective
settings, input discovery, TARA sampling configuration and replay capability,
and validates the selected standardized reference VDOS for every material.
Before the first material is sampled, the Python production command also
checks the audited TARA thermodynamics capability, required native imports and
NJOY executable, then verifies each material's auxiliary inputs, reference
mass, sampling cases and batch allocation limit. These production checks use
the resolved per-material seeds and release the prepared reference before
moving to the next material. Both preflight and generation require finite, nonnegative
VDOS values on a strictly increasing zero-origin grid and unit trapezoidal
area (absolute tolerance 1e-12). Disabling automatic normalization does not
exempt a spectrum from this unit-area requirement. Generation revalidates the
loaded reference before sampling. No additional acoustic-shape constraint is imposed.
One Slurm job processes the selected materials sequentially. Existing
outputs are not replaced while sampling. The existing job time limit
applies to sampling plus acceptance checks for all selected materials.

## Memory and temporary storage

TARA streams numerical batches after drawing each complete topology-level
stochastic design, preserving Latin hypercube stratification. The generator
writes each compact multiplier block once and retains copies of only the
acceptance spectra. No full case density matrix is assembled.
`MAX_BATCH_MATRIX_MIB` (default 1024; `None` disables the limit) guards the
estimated float64 density allocation for one numerical batch, not total
process memory. Allow additional memory for complete
stochastic multiplier matrices, numerical operators and I/O buffers. Reduce
`BATCH_SIZE` if necessary; this does not change the stochastic design.

For ensemble thermodynamics, a temporary column-major memory-mapped
float64 matrix reserves `8 * N_SAMPLES * 30` bytes on the staging filesystem
per material (using the effective material candidate count). Only accepted
rows are populated. For 10,000, 100,000, 1,000,000 and 10,000,000 candidates,
this is respectively 2.4 MB, 24 MB, 240 MB and 2.4 GB in decimal units.
Reservation is checked before use; insufficient storage fails generation.
Allow additional disk space for staged HDF5 files and existing published
outputs. Aggregation processes one property column at a time; the mapping,
operating-system page cache, column work arrays and duplicate index still
require memory. The temporary file is removed on normal exit or handled
failure; it is not a persistent or crash-recovery dataset.
