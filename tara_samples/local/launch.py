"""Serve the TARA_Samples interface and run requests on this computer."""

import argparse
import hmac
import json
import math
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from . import setup_local, application_window
from .. import dataset as dataset_access
from ..execution import parallel_tasks
from ..export import hosted_endf as pipeline
from ..selection.selection_plan import validate_request_count

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("validate_request", "filter_dataset", "generate_endf", "validate_endf", "publish_results")
CATALOGUE_MARKER = '<meta name="tara-local-catalogue" content="">'
TOKEN_MARKER = '<meta name="tara-local-token" content="">'
ASSETS = {
    "/request-backend.mjs": (ROOT / "docs/preview/request-backend.mjs", "text/javascript; charset=utf-8"),
    "/logo/logo_mod.png": (ROOT / "logo/logo_mod.png", "image/png"),
    "/logo/logo_2.jpg": (ROOT / "logo/logo_2.jpg", "image/jpeg"),
    "/logo/aprende_logo.png": (ROOT / "logo/aprende_logo.png", "image/png"),
}


def validate_request(value, *, material="graphite"):
    """Validate local request inputs before the shared selector checks availability."""
    if not isinstance(value, dict) or set(value) != {"material", "temperature_k", "count"}:
        raise ValueError("Provide material, temperature_k and count.")
    temperature, count = value["temperature_k"], value["count"]
    validate_request_count(count)
    if value["material"] != material or type(temperature) not in (int, float):
        raise ValueError(f"Select {material} and a positive finite temperature.")
    try:
        temperature = float(temperature)
    except OverflowError as error:
        raise ValueError("Enter a positive finite temperature in kelvin.") from error
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Enter a positive finite temperature in kelvin.")
    return {"material": material, "temperature_k": temperature, "count": count}


# Required public entry points used by the existing NJOY pipeline. Checking the
# imports (rather than only the package name) catches incompatible TARA layouts.
TARA_APIS = (
    ("input_output.leapr.workflows", "serialize_leapr_spectrum"),
    ("input_output.leapr.core", "LeaprFile"),
    ("core.data.input_pdos", "PhononSpectra"),
    ("core.config", "TaraConfig"),
    ("core.sampler.concrete_samplers", "TaraSampler"),
    ("analyzer.physics.thermodynamics", "ThermodynamicBatchCalculator"),
    ("processing.backends.njoy_processor", "NjoyProcessor"),
    ("processing.deck_builders.leapr_builder", "build_leapr_deck_from_module"),
    ("processing.validators.endf_validator", "EndfValidator"),
    ("processing.validators.tsl_temperature", "read_tsl_temperatures"),
    ("processing.pipelines.ace_pipeline", "UniversalAcePipeline"),
    ("processing.backends.njoy_executable", "resolve_njoy_executable"),
)


def _native_component(material):
    """Check the launch-bound local dataset, never a request-supplied backend."""
    import tables
    from ..export import ncrystal_mf7
    from inspect import signature
    from processing.backends.ncrystal_processor import select_solid_endf_component
    from processing.core.config import AceGenerationConfig

    with tables.open_file(dataset_access._dataset_path(material), mode="r") as data:
        metadata, _ = dataset_access._dataset_metadata(data, material, 293.6, "ncrystal")
        parameters = dataset_access._read_json(data.root.reconstruction.ncrystal.parameters_json)
        component = ncrystal_mf7.selected_component(parameters)
        ncrystal_mf7._template(parameters, allow_polyatomic=True)
        if component is None or metadata["atom_label"] != component or "/reconstruction/njoy/parameters_json" in data:
            raise ValueError("Select an NCMAT-only solid dataset with a selected H/C component.")
    if not callable(select_solid_endf_component) or "expected_component" not in signature(AceGenerationConfig.from_endf).parameters:
        raise ValueError("TARA lacks the selected-component native APIs.")
    ncrystal_mf7.writer_runtime("native")
    return metadata


def check_environment(base_endf, njoy_exec, *, material="graphite"):
    """Check local prerequisites without modifying or running scientific software.

    Return a list of actionable errors. A successful check is not a native
    generation or numerical validation test.
    """
    errors = []
    if sys.version_info < (3, 13):
        errors.append("Use Python 3.13 or newer, as required by the hosted TARA reference revision.")

    dependencies = {}
    for name in ("numpy", "tables", "sklearn"):
        try:
            dependencies[name] = import_module(name)
        except Exception as error:
            errors.append(f"Cannot import {name}: {error}. Check the active Python environment.")

    resolver = None
    try:
        version("tara")  # The export records the installed distribution version.
        for module, name in TARA_APIS:
            member = getattr(import_module(module), name)
            if not callable(member):
                raise TypeError(f"{module}.{name} is not callable")
            if name == "resolve_njoy_executable":
                resolver = member
    except Exception as error:
        errors.append(f"Incompatible or missing TARA installation: {error}. "
                      "Check the installed TARA APIs against the revision in "
                      ".github/workflows/generate-endf.yml. Activate a compatible environment.")

    try:
        if resolver is not None:
            resolved = Path(resolver(njoy_exec))
            if not resolved.is_file() or not os.access(resolved, os.X_OK):
                raise OSError(f"Not an executable file: {resolved}")
        elif shutil.which(njoy_exec) is None:
            raise OSError(f"Executable not found: {njoy_exec}")
    except Exception as error:
        errors.append(f"NJOY is unavailable: {error}. Set --njoy to the installed executable.")

    metadata = None
    try:
        dataset = dataset_access._dataset_path(material)
        with dataset.open("rb") as source:
            if not source.read(1):
                raise ValueError("File is empty")
        if "tables" in dependencies:
            if material != "graphite":
                metadata = _native_component(material)
            else:
                with dependencies["tables"].open_file(dataset, mode="r") as data:
                    if base_endf is None:
                        metadata = json.loads(data.root._v_attrs.metadata_json)
    except Exception as error:
        errors.append(f"Cannot open the {material} HDF5 dataset: {error}. "
                      f"Obtain the compatible development dataset at materials/{material}.h5.")

    if base_endf is None and metadata is not None:
        try:
            from ..export.neutron_input import source_spec

            # Declaration-only preflight: download occurs per request.
            source_spec(metadata)
        except ValueError as error:
            errors.append(f"Cannot resolve base neutron ENDF: {error}")
    if base_endf is not None:
        try:
            with base_endf.open("rb") as source:
                if not source.read(1):
                    raise ValueError("File is empty")
        except Exception as error:
            errors.append(f"Cannot read base neutron ENDF file {base_endf}: {error}. "
                          "Supply a compatible local file with --base-endf.")
    return errors


def run_pipeline(request, directory, update, *, base_endf=None, njoy_exec, n_jobs=-1, seed=None, material="graphite"):
    """Run the existing staged NJOY pipeline in a single local workspace."""
    from ..export import neutron_input

    update(STAGES[0])
    request = validate_request(request, material=material)
    if base_endf is not None and not base_endf.is_file():
        raise ValueError(f"Base neutron ENDF file not found: {base_endf}. Launch with --base-endf.")
    dataset = dataset_access._dataset_path(request["material"])
    if not dataset.is_file():
        raise ValueError(f"Material dataset not found: {dataset}. Obtain the development HDF5 dataset first.")
    update(STAGES[1])
    seed = secrets.randbits(64) if seed is None else seed
    if material != "graphite":
        from ..export import pipeline as native_pipeline

        _native_component(material)
        if n_jobs not in (-1, 1):
            raise ValueError("Selected solid components require one native writer.")
        native_pipeline.generate_bundle(
            material, request["temperature_k"], request["count"], directory / "endf-samples.zip",
            seed=seed, base_endf=base_endf, njoy_exec=njoy_exec, backend="ncrystal",
            sample_writer="native", elastic_mode="mixed", n_jobs=1, statistical=True, progress=update)
        return
    plan = pipeline.select(request["material"], request["temperature_k"], request["count"], seed,
                           statistical=True, n_jobs=n_jobs)
    with (neutron_input.resolve_for_plan(plan, base_endf, parent=directory) as resolved,
          TemporaryDirectory(dir=directory) as temporary):
        work = Path(temporary) / "generated"
        update(STAGES[2], 0)
        if n_jobs == 1:
            pipeline.generate(plan, work, njoy_exec, n_jobs=n_jobs,
                              progress=lambda p, phase: update(STAGES[2], p, phase))
            update(STAGES[3], 0)
            receipt = pipeline.validate(plan, work, njoy_exec=njoy_exec, n_jobs=n_jobs,
                                        resolved_base=resolved,
                                        progress=lambda p, phase: update(STAGES[3], p, phase))
        else:
            ace_results = []
            checked = pipeline.generate(plan, work, njoy_exec, n_jobs=n_jobs, combine_validation=True,
                                        ace_base=resolved.path, ace_results=ace_results,
                                        progress=lambda p, phase: update(STAGES[2], p, "file_validation"))
            update(STAGES[3], 0)
            receipt = pipeline.validate(plan, work, njoy_exec=njoy_exec, n_jobs=n_jobs, checked=checked,
                                        resolved_base=resolved,
                                        ace_receipt=ace_results[0] if ace_results else None,
                                        progress=lambda p, phase: update(STAGES[3], p, phase))
        update(STAGES[4])
        pipeline.publish(plan, work, receipt, directory / "endf-samples.zip")


def thermal_scattering_summary(archive):
    """Read the actual published manifest; do not recalculate scientific data."""
    with ZipFile(archive) as source:
        manifest = json.loads(source.read("manifest.json"))
    samples = manifest["samples"]
    reference = manifest.get("reference")
    records = [reference, *samples] if reference is not None else samples
    state = manifest.get("material_state")
    if state is None:
        # Older archives did not record material state.
        catalogue = json.loads((ROOT / "materials/manifest.json").read_text(encoding="utf-8"))
        entry = next(item for item in catalogue["materials"]
                     if item["material_id"] == manifest["material"])
        state = entry["material_state"]
    if state not in {"solid", "liquid"}:
        raise ValueError(f"Unsupported material state for summary: {state}")
    return {
        "material": manifest["material"],
        "material_state": state,
        "temperature_k": manifest["temperature_k"],
        "encoded_temperatures_k": sorted({sample["encoded_temperature_k"] for sample in records}),
        "sample_count": len(samples),
        "reference_included": reference is not None,
        "ace_export_index": manifest["ace_validation"].get("export_index"),
        "reference_library": manifest["reference_library"],
        "engine": manifest["engine"],
        "tara_version": manifest["runtime"]["tara_version"],
        "dataset_id": manifest["dataset_id"],
        "ace_sample_id": manifest["ace_validation"]["sample_id"],
        "archive_bytes": archive.stat().st_size,
        **({"selected_component": manifest["selected_component"]} if "selected_component" in manifest else {}),
    }


def material_presentation(dataset, group=None):
    """Resolve display identity from the installed dataset catalogue.

    Parameters
    ----------
    dataset : str
        Existing dataset key, unchanged in scientific requests.
    group : str or None
        Explicit compound slug for grouping independent component datasets.

    Returns
    -------
    dict
        Public display fields only, without paths or source declarations.
    """
    if dataset == "graphite" and group is None:
        return dict(dataset=dataset, material="graphite", atom="C", state="solid")
    path = dataset_access._dataset_path(dataset)
    entries = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))["materials"]
    entry = next(item for item in entries if item["material_id"] == dataset)
    atom, state = entry["atom_label"], entry["material_state"]
    import tables

    with tables.open_file(path, mode="r") as data:
        metadata = json.loads(data.root._v_attrs.metadata_json)
    if (metadata.get("material") != dataset or metadata.get("atom_label") != atom
            or metadata.get("state") != state):
        raise ValueError(f"Catalogue and HDF5 presentation identities differ: {dataset}")
    if not isinstance(atom, str) or not re.fullmatch(r"[A-Z][a-z]?", atom) or state != "solid":
        raise ValueError(f"Unsupported local presentation identity: {dataset}")
    if group is None:
        suffix = "_" + atom.lower()
        group = dataset[:-len(suffix)] if dataset.lower().endswith(suffix) else dataset
    if not re.fullmatch(r"[a-z][a-z0-9_]*", group):
        raise ValueError(f"Invalid material group: {group}")
    return dict(dataset=dataset, material=group, atom=atom, state=state)


def load_launch_catalogue(path):
    """Load explicit local dataset/base-neutron associations.

    Parameters
    ----------
    path : pathlib.Path
        JSON file containing a nonempty array of entries; base paths are relative
        to this file unless absolute. A null base uses the existing declaration.

    Returns
    -------
    tuple
        Immutable sequence of presentation entries and per-dataset base paths.
    """
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not values:
        raise ValueError("The launch catalogue must be a nonempty JSON array.")
    entries, bases, pairs = [], {}, set()
    for value in values:
        if (not isinstance(value, dict) or set(value) != {"dataset", "material", "base_endf"}
                or not isinstance(value["dataset"], str) or not isinstance(value["material"], str)
                or (value["base_endf"] is not None and not isinstance(value["base_endf"], str))):
            raise ValueError("Each entry requires dataset, material and base_endf (path or null).")
        data = material_presentation(value["dataset"], value["material"])
        pair = data["material"], data["atom"]
        if data["dataset"] in bases or pair in pairs:
            raise ValueError("Duplicate dataset or material/atom pair in launch catalogue.")
        base = value["base_endf"]
        if base == "":
            raise ValueError("Use a nonempty base_endf path or null.")
        bases[data["dataset"]] = None if base is None else (path.parent / Path(base).expanduser()).resolve()
        entries.append(data)
        pairs.add(pair)
    return tuple(entries), bases


def run_catalogue_request(request, directory, update, *, bases, njoy_exec, n_jobs):
    """Dispatch only to the base neutron file associated with the selected dataset.

    Parameters
    ----------
    request : dict
        Validated scientific request with the existing dataset key.
    directory : pathlib.Path
        Isolated request output directory.
    update : callable
        Existing progress callback.
    bases : dict
        Allowlisted dataset keys and corresponding validated input paths.
    njoy_exec : str
        NJOY executable.
    n_jobs : int
        Existing worker policy.
    """
    material = request["material"]
    if material not in bases:
        raise ValueError("Dataset is outside the launch catalogue.")
    run_pipeline(request, directory, update, base_endf=bases[material],
                 njoy_exec=njoy_exec, n_jobs=n_jobs, material=material)


class BusyError(Exception):
    """The local computational slot is occupied."""


class LocalRequests:
    """Manage one active calculation and retain completed ZIPs on local disk."""

    def __init__(self, output, runner, *, material="graphite", catalogue=None):
        self.output = Path(output).resolve()
        self.runner = runner
        self.catalogue = tuple(catalogue) if catalogue is not None else (material_presentation(material),)
        self.material = self.catalogue[0]["dataset"]
        self.allowed_materials = frozenset(entry["dataset"] for entry in self.catalogue)
        self.lock = threading.Lock()
        self.current = None
        self.worker = None
        self.closing = False

    def submit(self, value):
        material = value.get("material") if isinstance(value, dict) else None
        if not isinstance(material, str) or material not in self.allowed_materials:
            raise ValueError("Select a dataset from the launch catalogue.")
        request = validate_request(value, material=material)
        with self.lock:
            if self.closing:
                raise BusyError("The local application is closing.")
            if self.worker is not None and self.worker.is_alive():
                raise BusyError("A local calculation is already running.")
            identifier = secrets.token_hex(16)
            directory = self.output / identifier
            directory.mkdir(parents=True, exist_ok=False)
            self.current = {"id": identifier, "request": request, "mode": "execution", "state": "queued",
                            "stage": STAGES[0], "progress_percent": None, "phase": None,
                            "error": None, "download_available": False, "summary": None}
            self.worker = threading.Thread(target=self._execute, args=(identifier, directory, dict(request)),
                                           name="tara-local-calculation")
            self.worker.start()
        return {"id": identifier}

    def _execute(self, identifier, directory, request):
        def update(stage, progress=None, phase=None):
            with self.lock:
                self.current.update(state="running", stage=stage, progress_percent=progress, phase=phase)

        archive = directory / "endf-samples.zip"
        try:
            self.runner(request, directory, update)
            if not archive.is_file():
                raise RuntimeError("The pipeline did not publish its validated ZIP.")
        except Exception as error:
            traceback.print_exc()
            with self.lock:
                self.current.update(state="failed", error=str(error) or type(error).__name__,
                                    download_available=False)
            # Never serve a partial or failed result.
            archive.unlink(missing_ok=True)
        else:
            # Presentation failure must not invalidate an already validated ZIP.
            summary = None
            try:
                summary = thermal_scattering_summary(archive)
            except Exception:
                traceback.print_exc()
            with self.lock:
                self.current.update(state="succeeded", stage=None, progress_percent=None,
                                    phase=None, error=None, download_available=True, summary=summary)
            print(f"Validated ZIP: {archive}", flush=True)

    def status(self, identifier):
        with self.lock:
            if self.current is None or self.current["id"] != identifier:
                raise KeyError(identifier)
            return {**self.current, "request": dict(self.current["request"])}

    def download(self, identifier):
        status = self.status(identifier)
        if status["state"] != "succeeded" or not status["download_available"]:
            raise BusyError("The validated ZIP is not available.")
        return self.output / identifier / "endf-samples.zip"

    def report_member(self, identifier, member):
        """Return an allowlisted member of the current successfully published ZIP."""
        if member not in {"report.html", "manifest.json"}:
            raise KeyError(member)
        with ZipFile(self.download(identifier)) as archive:
            return archive.read(member)

    def begin_close(self):
        """Atomically prevent new requests; never interrupt an active calculation."""
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                raise BusyError("A calculation is still running. Close it after completion.")
            self.closing = True

    def join(self):
        if self.worker is not None:
            self.worker.join()


class LocalServer(ThreadingHTTPServer):
    """Listen only on loopback; never serve an arbitrary repository file."""

    def __init__(self, port, requests):
        self.requests = requests
        self.serving = threading.Event()
        self.token = secrets.token_hex(32)
        super().__init__(("127.0.0.1", port), LocalHandler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.host}"

    def service_actions(self):
        """Signal that serve_forever has entered its request loop."""
        self.serving.set()


class LocalHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, format, *args):
        # Request IDs and session headers need not appear in routine logs.
        pass

    def _headers(self, status, content_type, length, *, download=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="endf-samples.zip"')
        self.end_headers()

    def _bytes(self, status, data, content_type):
        self._headers(status, content_type, len(data))
        self.wfile.write(data)

    def _json(self, status, value):
        self._bytes(status, json.dumps(value, allow_nan=False).encode(), "application/json; charset=utf-8")

    def _allowed(self, *, api=False, entry_page=False):
        # A top-level link may navigate to the interface, but must not be able
        # to fetch its session token as a cross-origin resource or call APIs.
        navigation = (entry_page and self.headers.get("Sec-Fetch-Mode") == "navigate"
                      and self.headers.get("Sec-Fetch-Dest") == "document")
        # Reject DNS rebinding and cross-origin access; require a per-launch token for APIs.
        if (self.headers.get("Host") != self.server.host
                or self.headers.get("Origin", self.server.origin) != self.server.origin
                or (self.headers.get("Sec-Fetch-Site") == "cross-site" and not navigation)):
            self._json(403, {"error": "Only same-origin local requests are accepted."})
            return False
        if api and not hmac.compare_digest(self.headers.get("X-TARA-Session", "").encode(),
                                           self.server.token.encode()):
            self._json(403, {"error": "Invalid local session. Reload the interface."})
            return False
        return True

    def do_GET(self):
        # Ignore query parameters on the entry page only (e.g. link tracking).
        entry_page = self.path.partition("?")[0] == "/"
        if not self._allowed(api=self.path.startswith("/api/"), entry_page=entry_page):
            return
        if entry_page:
            html = (ROOT / "docs/preview/public-interface-preview.html").read_text(encoding="utf-8")
            if html.count(TOKEN_MARKER) != 1:
                self._json(500, {"error": "Local interface configuration missing."})
                return
            html = html.replace(TOKEN_MARKER, f'<meta name="tara-local-token" content="{self.server.token}">')
            from html import escape

            catalogue = self.server.requests.catalogue
            if isinstance(catalogue, tuple):
                if html.count(CATALOGUE_MARKER) != 1:
                    self._json(500, {"error": "Local catalogue configuration missing."})
                    return
                encoded = escape(json.dumps(catalogue), quote=True)
                html = html.replace(CATALOGUE_MARKER, f'<meta name="tara-local-catalogue" content="{encoded}">')
            if isinstance(self.server.requests.material, str) and self.server.requests.material != "graphite":

                material = escape(self.server.requests.material, quote=True)
                option = '<option value="graphite">Graphite</option>'
                if html.count(option) != 1:
                    self._json(500, {"error": "Local material configuration missing."})
                    return
                html = html.replace(option, f'<option value="{material}">{material}</option>')
            self._bytes(200, html.encode(), "text/html; charset=utf-8")
            return
        if self.path in ASSETS:
            path, content_type = ASSETS[self.path]
            self._bytes(200, path.read_bytes(), content_type)
            return
        parts = self.path.split("/")
        if len(parts) in (4, 5) and parts[:3] == ["", "api", "requests"]:
            try:
                if len(parts) == 4:
                    self._json(200, self.server.requests.status(parts[3]))
                    return
                if parts[4] == "download":
                    path = self.server.requests.download(parts[3])
                    with path.open("rb") as source:
                        self._headers(200, "application/zip", path.stat().st_size, download=True)
                        shutil.copyfileobj(source, self.wfile)
                    return
                if parts[4] in ("report", "manifest"):
                    member, content_type = {
                        "report": ("report.html", "text/html; charset=utf-8"),
                        "manifest": ("manifest.json", "application/json; charset=utf-8"),
                    }[parts[4]]
                    try:
                        data = self.server.requests.report_member(parts[3], member)
                    except BadZipFile:
                        self._json(500, {"error": "Cannot read the validated archive."})
                        return
                    self._bytes(200, data, content_type)
                    return
            except (KeyError, FileNotFoundError):
                self._json(404, {"error": "Request or archive member not found."})
                return
            except BusyError as error:
                self._json(409, {"error": str(error)})
                return
        self._json(404, {"error": "Not found."})

    def do_POST(self):
        if not self._allowed(api=True):
            return
        if self.path == "/api/close":
            try:
                self.server.requests.begin_close()
            except BusyError as error:
                self._json(409, {"error": str(error)})
                return
            try:
                self._json(200, {"closed": True})
            finally:
                # ThreadingHTTPServer handles requests outside serve_forever's thread.
                self.server.shutdown()
            return
        if self.path != "/api/requests":
            self._json(404, {"error": "Not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096 or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a small JSON request.")
            value = json.loads(self.rfile.read(length))
            response = self.server.requests.submit(value)
        except (ValueError, UnicodeError, RecursionError) as error:
            self._json(400, {"error": str(error)})
        except BusyError as error:
            self._json(409, {"error": str(error)})
        except OSError:
            traceback.print_exc()
            self._json(500, {"error": "Cannot create the local output directory."})
        else:
            self._json(202, response)


def open_browser(url):
    """Try the native browser, using Windows interoperability under WSL."""
    try:
        if sys.platform == "linux" and (os.environ.get("WSL_INTEROP")
                                       or os.environ.get("WSL_DISTRO_NAME")
                                       or "microsoft" in platform.release().lower()):
            # The URL is constructed by LocalServer from loopback and its port.
            subprocess.run(["cmd.exe", "/c", "start", "", url], check=True,
                           timeout=10, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        if sys.platform == "linux" and not any(os.environ.get(name) for name in
                                                ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER")):
            return False
        return webbrowser.open(url)
    except (OSError, subprocess.SubprocessError, webbrowser.Error):
        return False


def _serve_with_browser(server, url):
    """Serve before starting the browser; retain the main thread as window owner."""
    finished = threading.Event()
    errors = []
    window = None

    def serve():
        try:
            server.serve_forever()
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()
            # Also wake startup if the server failed before entering its loop.
            server.serving.set()

    worker = threading.Thread(target=serve, name="tara-http-server")
    worker.start()
    try:
        if not server.serving.wait(timeout=5):
            raise RuntimeError("Local HTTP server did not enter its request loop.")
        if not finished.is_set():
            window = application_window.open_application_window(url)
            if window is None:
                if open_browser(url):
                    print("Using a normal browser tab; close it manually after shutdown.", flush=True)
                else:
                    print("Could not open a browser automatically. Open the URL above manually.", flush=True)
        finished.wait()
        if errors:
            raise errors[0]
    finally:
        # Never call shutdown from the serving thread. Wait for in-flight
        # calculations before closing only the browser process we own.
        if not finished.is_set():
            server.shutdown()
        worker.join()
        try:
            server.requests.join()
        finally:
            if window is not None:
                window.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", default="graphite",
                        help="Launch for graphite or an explicitly configured local NCMAT-only H/C solid dataset")
    parser.add_argument("--catalogue", type=Path,
                        help="Explicit JSON catalogue of local datasets and per-dataset neutron inputs")
    parser.add_argument("--base-endf", type=Path,
                        help="Local neutron ENDF override (required for historical/local-only sources)")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="NJOY workers: -1 (default, TARA automatic), 1 (serial), or a positive count")
    parser.add_argument("--njoy", help="Override the NJOY executable name or path")
    parser.add_argument("--active-env", action="store_true",
                        help="Use the current Python environment instead of the managed runtime")
    parser.add_argument("--output", type=Path, default=ROOT / "output/local-requests")
    parser.add_argument("--port", type=int, default=0, help="Loopback port (0 selects a free port)")
    parser.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser")
    parser.add_argument("--check", action="store_true", help="Check prerequisites and exit without starting the server")
    args = parser.parse_args()
    base_endf = None if args.base_endf is None else args.base_endf.expanduser().absolute()
    managed = None
    if not args.active_env:
        try:
            managed = setup_local.installed_runtime()
        except RuntimeError as error:
            parser.exit(1, f"{error}\n")
    if managed is not None:
        python, njoy = managed
        if Path(sys.prefix).resolve() != python.parent.parent.resolve():
            # Keep the original working directory, flags and exit status; no activation required.
            print("Using the managed local TARA runtime...", flush=True)
            os.execve(str(python), [str(python), "-E", "-s", "-m", "tara_samples.local.launch",
                                    *sys.argv[1:]], setup_local.runtime_environment())
        njoy_exec = args.njoy or str(njoy)
        # Do not attribute a native run to a previously used hosted container.
        for key in ("TARA_SAMPLES_RUNTIME_IMAGE", "TARA_SAMPLES_TARA_COMMIT"):
            os.environ.pop(key, None)
    else:
        njoy_exec = args.njoy or "njoy"
    if Path(njoy_exec).expanduser().is_file():
        njoy_exec = str(Path(njoy_exec).expanduser().resolve())
    print(f"Checking local runtime (Python {platform.python_version()}, {sys.executable})...", flush=True)
    material_options = {} if args.material == "graphite" else {"material": args.material}
    catalogue, bases = None, None
    if args.catalogue is None:
        errors = check_environment(base_endf, njoy_exec, **material_options)
    else:
        if args.material != "graphite" or base_endf is not None:
            parser.error("--catalogue cannot be combined with --material or --base-endf.")
        try:
            catalogue, bases = load_launch_catalogue(args.catalogue.expanduser().absolute())
        except (OSError, ValueError, KeyError, TypeError, StopIteration, ImportError) as error:
            parser.error(f"Invalid launch catalogue: {error}")
        errors = [f"{material}: {error}" for material, base in bases.items()
                  for error in check_environment(base, njoy_exec, material=material)]
    if (args.material != "graphite" or (bases is not None and any(m != "graphite" for m in bases))) and args.n_jobs not in (-1, 1):
        errors.append("Selected solid components require --n-jobs 1 (or the default automatic setting).")
    try:
        parallel_tasks.worker_count(args.n_jobs, 1)
        if args.n_jobs != 1:
            from parallel_execution import create_executor
            if not callable(create_executor):
                raise TypeError("parallel_execution.create_executor is not callable")
    except (ImportError, ValueError, TypeError) as error:
        errors.append(f"Parallel runtime unavailable: {error}")
    if errors:
        print("Local runtime check failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        print("Use python -m tara_samples.local.setup_local to prepare an isolated Linux/WSL runtime, "
              "or repair your active environment.", file=sys.stderr)
        print("No calculation or web server was started.", file=sys.stderr)
        raise SystemExit(1)
    print(f"Local prerequisites available (TARA {version('tara')}). Native export still requires validation.",
          flush=True)
    if args.check:
        return
    if catalogue is None:
        requests = LocalRequests(args.output.expanduser(),
                                 lambda request, directory, update: run_pipeline(
                                     request, directory, update, base_endf=base_endf, njoy_exec=njoy_exec,
                                     n_jobs=args.n_jobs, **material_options), **material_options)
    else:
        requests = LocalRequests(args.output.expanduser(),
                                 lambda request, directory, update: run_catalogue_request(
                                     request, directory, update, bases=bases, njoy_exec=njoy_exec,
                                     n_jobs=args.n_jobs), catalogue=catalogue)
    with LocalServer(args.port, requests) as server:
        url = server.origin + "/"
        print(f"TARA_Samples local interface: {url}", flush=True)
        print("Prototype — not fully operational and under development. Use Close application when idle, or Ctrl+C; active work is allowed to finish.", flush=True)
        try:
            if args.no_browser:
                try:
                    server.serve_forever()
                finally:
                    requests.join()
            else:
                _serve_with_browser(server, url)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
