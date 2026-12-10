# Utilization validation and qualification

[← Utilization](../utilization.md)

## Thermodynamic replay qualification

Run the opt-in test from the repository root with the current verified TARA runtime and
the published development dataset at `materials/graphite.h5`. Use
`.tara-local/venv/bin/python` for a managed runtime or the Python interpreter
from an active scientific environment on the compute node. The same test runs
on a laptop and within a scheduler allocation on one HPC compute node.

```bash
TARA_SAMPLES_NATIVE_THERMO=1 NUMBA_NUM_THREADS=2 python -m unittest \
  discover -s tests/samples_tests -t . -p test_thermodynamic_replay.py -v
```

Choose a thread count within the CPUs allocated to the test process. With one
thread the test compares scalar and batch thermodynamics. With two or more it
also requires identical batch results with one thread and the configured thread
count. It checks stored graphite IDs at 293.6 K and 600 K using heat capacity,
effective temperature, entropy, and zero-point energy in TARA's native units.


## Thermodynamic scan and statistical selection

The opt-in native scan test compares stored IDs across a topology boundary at different worker counts, batch sizes and temperatures. The statistical selection test checks reproducibility. Use the same verified scientific runtime and current published fixture; report skips and missing inputs separately.

```bash
TARA_SAMPLES_NATIVE_THERMO=1 python -m unittest discover -s tests/samples_tests -t . \
  -p test_thermodynamic_scan.py -v
TARA_SAMPLES_NATIVE_THERMO=1 python -m unittest discover -s tests/samples_tests -t . \
  -p test_statistical_selection.py -v
```

## NCrystal writer comparison

With the qualified dependencies and published graphite dataset available, run:

```bash
TARA_SAMPLES_NATIVE_MF7=1 python -m unittest discover -s tests/samples_tests -t . -p test_ncrystal_mf7.py -v
```

This compares complete stochastic ENDF files generated from identical prepared inputs at 293.6 K and 600 K. Pair files on the same prepared NCMAT path because separate runs can record different input paths in the ENDF description.

## Portable ensemble

Verify selected-ID mapping, checksum and thermodynamic conventions, and replay using the recorded runtime. The dedicated native tests are opt-in:

```bash
TARA_SAMPLES_NATIVE_ENSEMBLE=1 python -m unittest discover -s tests/samples_tests -t . \
  -p test_portable_ensemble.py -v
```

A successful selected-subset export must not alter source HDF5 bytes or existing ENDF identity. Failure to build a required portable subset blocks archive publication.

## Hosted testing

The [Generate ENDF ZIP workflow](../../.github/workflows/generate-endf.yml) is an independent hosted NJOY testing facility for the graphite pilot (1–10 stochastic samples), not the local application's backend. Its [runtime contract](../../.github/runtime/README.md) records the exact TARA revision and native processing provenance. It must not be used as evidence for statistical-selection performance or for real HPC qualification.

## Native and platform qualification

Run the relevant checks in the actual laptop and compute-node runtime. Verify exact inputs, selected IDs, numerical conventions, output validation, and the controlled serial/parallel scientific comparisons in [performance](performance.md). Fast regression tests and a successful hosted pilot do not substitute for native or HPC qualification. Native Windows and macOS installer qualification remains pending.
