# Installation

Use Python 3.13 (the supplied TARA 1.0.1 source requires >=3.13). Install the checkout in editable mode as described in the README. A standard Python virtual environment or a user-created Conda environment is suitable. The workflow currently targets a Linux workstation or HPC; Windows and macOS have not been qualified.

## Install the linked TARA scientific engine

TARA is not bundled, but it is the scientific engine required for generation and reconstruction. Develop TARA and TARA_Samples together, maintaining the shared reconstruction contract. For coordinated development and new installations, use the TARA `main` branch (also used by replay CI):

```bash
python -m pip install "tara @ git+https://github.com/AitorBengoechea/TARA.git@main"
python -m pip install -e .
python -m pip check
```

Alternatively, install a compatible local TARA checkout (including when developing both repositories together):

```bash
python -m pip install /path/to/TARA
python -m pip install -e .
python -m pip check
```

For historical scientific reproduction, install the exact recorded TARA commit using `python -m pip install "tara @ git+https://github.com/AitorBengoechea/TARA.git@<recorded-commit>"` (replace the placeholder with the actual commit). A source archive or local checkout may not expose a commit in installation metadata; retain the corresponding source and environment. CI tracking `main` is a compatibility check, not a guarantee of historical numerical equivalence.

TARA's declared dependencies include NumPy, pandas, SciPy, Numba, PyTables, joblib, spglib, NCrystal, the NCrystal Liquids plugin, endf-parserpy and scikit-learn. The Liquids plugin is currently declared using a Git URL; record its resolved revision and freeze the tested environment for a release. The minimal catalog install intentionally does not resolve a name-only `tara` from PyPI. TARA is an explicit additional installation step for generation and replay. Network access is needed for upstream dependencies unless they have been installed through a local wheelhouse or approved environment.

Verify the actual installation:

```bash
python - <<'PY'
from importlib.metadata import version
from core.data.input_pdos import PhononSpectra
from core.sampler.concrete_samplers import TaraSampler
assert callable(PhononSpectra.from_standardized)
assert callable(TaraSampler.reconstruct_sample)
assert callable(TaraSampler.reconstruct_batch)
print('TARA:', version('tara'))
print('TARA_Samples:', version('TARA-Samples'))
PY
```

## Native engines

NJOY is an external executable. Install a supported version according to its own instructions, then point TARA at it:

```bash
export TARA_NJOY_EXEC=/path/to/njoy
```

Alternatively put its containing directory on `PATH`. A Bash alias is not visible to Python subprocess resolution. Do not put an institutional path in shared source code. NCrystal is supplied by the TARA installation; liquids may require an additional native capture-adapter build environment (see TARA documentation). NJOY is not used for a material with only NCMAT input; NCrystal ENDF export is not used for a material with only LEAPR input. Both must work if both source formats are supplied. `--check-inputs` validates source discovery/configuration and the replay API; it does not run engines. The full generation run checks runtime availability and executes final acceptance.

## Reproducibility

Record Python and the installed dependency versions, the upstream commit(s), executable versions and the release of the source nuclear data evaluation. Store an environment snapshot for the release (`python -m pip freeze`); inspect it for local paths and sensitive information before publishing. The HDF5 provenance includes imported TARA source hashes and installed version, a VCS commit when available, generator version/hash and numerical dependency versions. The current hash covers the TARA `core` and `input_output` Python sources, not all compiled dependencies. It is not a substitute for an archived software environment.
