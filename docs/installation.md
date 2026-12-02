# Installation

Use Python 3.13 (the supplied TARA 1.0.1 source requires >=3.13). Install the checkout in editable mode as described in the README. A standard Python virtual environment or a user-created Conda environment is suitable. The workflow currently targets a Linux workstation or HPC; Windows and macOS have not been qualified.

## Install TARA from an approved immutable revision

TARA is not bundled. The repository maintainer must choose and verify the exact upstream Git commit corresponding to the tested reconstruction API. A source ZIP does not establish a Git commit. Until that is done, use the reviewed local TARA checkout/archive with its own `pyproject.toml`:

```bash
python -m pip install /path/to/verified/TARA
python -m pip install -e .
python -m pip check
```

After an approved full commit ID (40 hexadecimal characters for SHA-1 or 64 for SHA-256) is published, substitute it below (do not use `main` for reproducible releases):

```bash
TARA_REVISION='<approved full commit SHA>'
python -m pip install "tara @ git+https://github.com/AitorBengoechea/TARA.git@${TARA_REVISION}"
python -m pip install -e .
python -m pip check
```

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
