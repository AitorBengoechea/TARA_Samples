# Graphical interface and public preview

[← Utilization](../utilization.md)

Obtain the published graphite development dataset at `materials/graphite.h5`.
A dataset with a public neutron source declaration can be used without a launch
argument; the evaluation is downloaded and verified for each request:

```bash
python -m tara_samples.local.launch
```

The historical graphite dataset still requires an explicit compatible base
neutron ENDF. This command also supports local-only sources and offline copies
of declared public evaluations:

```bash
python -m tara_samples.local.launch --base-endf /path/to/compatible-neutron.endf
```

A declared source requires the matching SHA-256 even with a local override.
See [base neutron evaluation](command_line.md#base-neutron-evaluation).

The launcher automatically uses the managed Python interpreter and built NJOY
when available. No activation is needed. If you prefer your own compatible
TARA installation, activate it and use `--active-env` (and `--njoy /path/to/njoy`
if needed). Without a managed installation, the launcher uses the current
Python environment. These two alternatives require Python 3.13 or newer. The automated installation is not yet qualified on native
Windows or macOS; existing compatible environments can still use the launcher.

After selecting the scientific runtime, the launcher checks its Python version
(3.13 or newer),
NumPy, PyTables, the installed TARA distribution and the specific APIs required
by the NJOY export, the NJOY executable and the readable graphite HDF5 file.
It checks the explicit local file's readability or validates the declared source
without downloading it. The exact acquisition and checksum verification occur
inside the selected request. Add `--check` to the appropriate launch command to
check prerequisites without starting a server or calculation.

Missing prerequisites produce actionable errors and a nonzero exit code. Prepare
the required compatible TARA revision before launching. The check does not install dependencies,
run NJOY, qualify the dataset, or establish native numerical compatibility.

For an explicitly configured private NCMAT-only H/C solid dataset, the
candidate-runtime launcher supports `--material polyethylene_h` or
`--material polyethylene_c` with its matching `--base-endf`, the native
serial writer and mixed elastic mode. Use the verified fixture runner and
`--active-env --n-jobs 1` as described in the
[private fixture procedure](../dataset_generation/test_fixture.md#export-and-local-interface).
The original single-dataset launch remains supported. The interface displays
Material, Atom, Temperature (K) and Stochastic samples, and a centred request
summary with physical state, display dataset identifier, temperature and count.
Display identifiers use `graphite_C` or `polyethylene_H` conventions; stored
keys, scientific requests, filenames and manifests retain their existing IDs.
The atom is resolved from the selected dataset, not a new sampling parameter.

To select several local datasets in one session, provide an explicit JSON
launch catalogue using `--catalogue /path/to/launch.json` instead of
`--material` and `--base-endf`. For example (private fixture paths are local):

```json
[
  {"dataset": "polyethylene_h", "material": "polyethylene", "base_endf": "inputs/n_1-H-001g.jeff"},
  {"dataset": "polyethylene_c", "material": "polyethylene", "base_endf": "inputs/n_6-C-012g.jeff"}
]
```

Paths are relative to the JSON file; `null` retains declaration-based neutron
resolution. Each entry must already exist in the active dataset catalogue and
pass local prerequisite checks. Material/atom pairs must be unique. For the
selected-solid fixture use `--active-env --n-jobs 1` with the verified runner.
The backend keeps each dataset bound to its own neutron input and rejects keys
outside the launch catalogue. This does not add any material to the public
frontend, change the graphite default, or enable unqualified liquids. The native HTTP tests and `--check` do not
replace manual graphical interaction on the laptop.

The launcher binds to `127.0.0.1` on a free port, prints its URL and attempts
to open Chrome, Edge or Chromium in a dedicated application window with a
disposable profile (Windows Chrome or Edge under WSL). If no dedicated
window is available, the launcher attempts to open the default browser.
If browser opening is unavailable, the server remains running; paste its
printed URL into a browser. Use `--no-browser` on a headless machine,
`--port 8000` for a fixed port, or `--njoy /path/to/njoy` for a custom NJOY
executable. Top-level links to the local interface are accepted, but
cross-origin API access is rejected and requests require the local session token.
It accepts one active calculation at a time; it does not dispatch GitHub
workflows. The browser receives actual stage updates and percentages of
completed ENDF files. With multiple workers the ACE check can run during
generation; the validation stage verifies all results before publishing. A failed
request does not expose a downloadable archive. Only the latest request is
available through that launcher's API. Completed validated ZIPs remain under
`output/local-requests/<request-id>/endf-samples.zip`; the browser can also save
a copy. Generated intermediate files are cleaned up. The browser loads the
ZIP as a blob for download. The saved ZIP is also directly accessible on disk.
The interface displays elapsed time measured by the browser and the progress
reported by the execution backend; no completion-time estimate is calculated.
After successful publication, **Download evaluation ZIP** saves the validated
archive, and **Open scientific report** opens its existing `report.html` in a
new browser tab without extracting the ZIP. The browser view provides a download
link to the archived manifest while the local interface remains open. Allow
pop-ups if needed, or extract the ZIP and open `report.html` directly.
The interface is a prototype under development. Click **Close application**
when idle to stop the local server and close its dedicated application window.
Report tabs in its disposable browser session may close with that window.
Normal browser tabs opened as a fallback or manually must be closed manually.
Other browser sessions are not affected. The button does not cancel active
calculations. Press Ctrl+C in the terminal if needed; active work is allowed
to finish.
GitHub authentication is not needed for local execution. Network access is
needed only for automatic acquisition or setup/update; an explicit matching
local file permits offline processing. The public Pages website remains in
simulation mode.

## Public interface preview

The [public preview](https://aitorbengoechea.github.io/TARA_Samples/) simulates requests; it does not dispatch workflows, authenticate users, or generate ENDF files. The local launcher runs real calculations. The online preview displays one view at a time: request configuration, simulated execution, then illustrative results. No scientific ZIP can be downloaded from the preview. The final view links to a fixed synthetic example report (graphite, 293.6 K, ten stochastic samples), not the result of the simulated request. It uses the production report template and chart renderer but contains invented values and no completed scientific checks.

The public-only page is `docs/preview/public-interface.html`; `docs/preview/public-interface-preview.html` remains the local launcher frontend. Both use the same request adapter, execution descriptions and bounded ZIP contents preview (including the portable ensemble). The public stages are sequential illustrations, not performance estimates; local parallel execution may overlap generation and validation. The preview can be built independently for development:

```bash
mkdir -p output
python tools/build_public_site.py output/public-interface
python -m http.server 8000 --bind 127.0.0.1 --directory output/public-interface
```

Open <http://localhost:8000/>. Choose a new output directory for each build. The complete production Pages site also includes the material catalogue and pages; see [publication](../validation.md#documentation-and-publication).

## Request adapter contract

The browser uses `docs/preview/request-backend.mjs` as an asynchronous adapter. The
public Pages implementation is simulated and does not submit real requests.
The local launcher uses the same adapter contract for real execution on the
user’s computer. No GitHub credentials are required.

| Method | Result |
| --- | --- |
| `submit({material, temperature_k, count})` | `{id}` identifying the request |
| `getStatus(id)` | Request identity, input snapshot, `mode`, `state`, `stage`, `progress_percent`, `phase`, `error`, `download_available` |
| `getDownload(id)` | Authorized download URL when available; otherwise `null` |
| `getReport(id)` | Authorized report HTML and manifest blob from the validated ZIP; otherwise `null` |

States are `queued`, `running`, `succeeded` and `failed`. Stage identifiers,
in order, are `validate_request`, `filter_dataset`, `generate_endf`,
`validate_endf` and `publish_results`; `stage` is null when no stage is active.
Progress is a percentage of completed work for generation or per-file
validation, or null when unavailable. The `ace` phase is distinct from
per-file validation: 100% file validation does not indicate ACE success.
`mode` is `simulation` or `execution`. The simulation never advertises a
scientific download; its success means only that the demonstration finished.
Real adapters must validate inputs server-side, protect request status and
download access, and publish only after all required validation succeeds.
The public Pages frontend simulates graphite requests of 1–10 samples. The
local launcher accepts 1–1,000 stochastic samples plus the automatic reference
and checks sample availability through the shared selector.

For development only, run the adapter tests from the managed Python environment:

```bash
.tara-local/venv/bin/python -m tests.samples_tests.run_js_tests
```

The runner downloads the pinned official Node.js Linux binary on first use,
checks its SHA-256 and caches the archive under `.tara-local/test-runtime/`.
Subsequent runs reuse the verified archive without internet access. This does
not install Node.js globally or change the scientific Python environment.
Ordinary dataset generation and utilization do not require Node.js.
