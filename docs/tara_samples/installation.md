# Runtime installation and maintenance

[← Utilization](../utilization.md)

The automated installer currently targets Linux and Windows Subsystem for Linux
(WSL). The setup command and graphical application launcher can use Python
3.11 or newer. The scientific runtime requires an installed Python 3.13 or newer
(3.13 recommended), including `venv` and `ensurepip`. It need not be the
default `python` command. Install Git, CMake, GCC, G++, GFortran and Make
using your system's package manager. On Debian/Ubuntu, where a compatible
scientific Python is already available, the compiler tools can be installed with:

```bash
sudo apt install git cmake build-essential gfortran
```

A compatible scientific Python and its venv support must be obtained separately
if they are not available in your distribution. Depending on the platform and
package wheels, additional development libraries may be needed. The setup script itself does
not use administrator privileges or change system packages.

From the repository root, install or update with your existing Python (3.11 or newer):

```bash
python -m tara_samples.local.setup_local
```

Setup prefers the invoking interpreter if it supports the scientific runtime;
otherwise it looks on `PATH` for `python3.13`, newer versioned Python 3
executables, then `python3` and `python`. It checks the actual interpreter version
and availability of `venv` and `ensurepip` before creating the runtime. If the
compatible interpreter is not on `PATH`, run the same setup command using its
full executable path. Setup does not install Python itself or change the default
Python interpreter. An existing verified, current managed runtime is reused.

Setup resolves the latest official TARA `main` commit once per invocation and
installs that exact revision and its declared scientific dependencies in
`.tara-local/venv`. It builds NJOY 2016.78 from source in `.tara-local/njoy-build`,
matching the reference TARA CI build procedure. Network access is needed for
setup and updates, not during subsequent calculations. No sibling TARA checkout or
external Python environment is modified. The installed TARA revision and NJOY
source commit are recorded in `.tara-local/installed.json`, and the resolved
Python dependencies in `.tara-local/requirements-installed.txt`. The Python
dependencies are resolved at installation time rather than locked to the exact
hosted container versions; native compatibility and performance must be tested.

The installer checks imports, package consistency and the built NJOY executable
before marking the runtime installed. Setup also prepares reusable TARA/Numba
kernels on synthetic spectra and records the local cache in `.tara-local/numba-cache`
and `.tara-local/cache-receipt.json`. The managed Python selects a compatible
cache before imports for both command-line and graphical workflows. An explicit
Numba configuration takes precedence. TARA kernels outside its disk cache
still compile when first reached in each process.

Run the same setup command before starting new calculations to update TARA and
refresh the cache. Finish all existing calculations, close the application and
avoid concurrent setup calls before modifying a managed environment. Setup
reuses the Python environment and a verified NJOY build, and invalidates the
cache receipt before updating TARA. A missing or
incompatible cache falls back to normal Numba behavior. Keep the cache with its
original computer and runtime. Cache preparation uses synthetic inputs and adds
installation time. Scientific qualification uses separate production evidence.
Managed reuse checks the installed TARA commit and Python source hashes against
the distribution's installation records. New setups also record and check the
NJOY executable SHA-256. For older setups, compare the actual NJOY SHA-256
against the external validation receipt when qualifying the runtime. Compare
the current dependency freeze with `requirements-installed.txt` as part of the
same qualification. Runtime verification uses the recorded installed commit
without contacting GitHub. If a TARA update fails, its receipt remains incomplete;
rerun setup in place before using the managed Python for any calculation. A failed
initial installation or missing/changed NJOY requires moving `.tara-local` aside
before setup. An older installation without a recorded NJOY checksum may be reused
unchanged but must be rebuilt before an update. If cache preparation fails after
runtime verification, rerun setup in place. The script never deletes an existing
runtime. The directory is ignored by Git and should
not be shared or moved to another machine as an installed environment.
