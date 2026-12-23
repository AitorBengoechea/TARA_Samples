"""Local execution contract and loopback HTTP integration, without native NJOY."""

import json
import subprocess
import tempfile
import threading
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

from tara_samples.local import launch


REQUEST = {"material": "graphite", "temperature_k": 293.6, "count": 2}
REPORT = b'<!doctype html><title>Fixture report</title><a href="manifest.json">Manifest</a>'


class CatalogueLaunchTests(unittest.TestCase):
    """Verify grouping and per-dataset input binding without native processing."""

    def test_explicit_catalogue_reads_actual_metadata_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries = [{"material_id": f"polyethylene_{atom.lower()}", "atom_label": atom,
                        "material_state": "solid"} for atom in ("H", "C")]
            (root / "manifest.json").write_text(json.dumps({"materials": entries}))
            config = root / "launch.json"
            values = [{"dataset": entry["material_id"], "material": "polyethylene",
                       "base_endf": f"{entry['atom_label']}.endf"} for entry in entries]
            config.write_text(json.dumps(values))

            def open_file(path, **kwargs):
                entry = next(item for item in entries if item["material_id"] == path.stem)
                attrs = SimpleNamespace(metadata_json=json.dumps({"material": path.stem,
                    "atom_label": entry["atom_label"], "state": "solid"}))
                return nullcontext(SimpleNamespace(root=SimpleNamespace(_v_attrs=attrs)))

            with (patch.object(launch.dataset_access, "_dataset_path", side_effect=lambda key: root / f"{key}.h5"),
                  patch.dict(launch.sys.modules, {"tables": SimpleNamespace(open_file=open_file)})):
                catalogue, bases = launch.load_launch_catalogue(config)
                self.assertEqual([entry["atom"] for entry in catalogue], ["H", "C"])
                self.assertEqual(bases["polyethylene_h"], root / "H.endf")
                self.assertEqual(bases["polyethylene_c"], root / "C.endf")
                config.write_text(json.dumps([values[0], values[0]]))
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    launch.load_launch_catalogue(config)
                entries[0]["material_state"] = "liquid"
                (root / "manifest.json").write_text(json.dumps({"materials": entries}))
                config.write_text(json.dumps(values))
                with self.assertRaises(ValueError):
                    launch.load_launch_catalogue(config)

    def test_catalogue_dispatch_binds_base_eval(self):
        bases = {"polyethylene_h": Path("H.endf"), "polyethylene_c": Path("C.endf")}
        with patch.object(launch, "run_pipeline") as run:
            for dataset, base in bases.items():
                request = {**REQUEST, "material": dataset}
                launch.run_catalogue_request(request, Path("out"), None, bases=bases, njoy_exec="njoy", n_jobs=1)
                run.assert_called_with(request, Path("out"), None, base_endf=base, njoy_exec="njoy", n_jobs=1, material=dataset)
            with self.assertRaises(ValueError):
                launch.run_catalogue_request(REQUEST, Path("out"), None, bases=bases, njoy_exec="njoy", n_jobs=1)

    def test_catalogue_page_and_request_allowlist(self):
        with tempfile.TemporaryDirectory() as temporary:
            entries = tuple(dict(dataset=f"polyethylene_{atom.lower()}", material="polyethylene", atom=atom,
                                 state="solid") for atom in ("H", "C"))
            requests = launch.LocalRequests(Path(temporary), Mock(), catalogue=entries)
            with launch.LocalServer(0, requests) as server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                    connection.request("GET", "/")
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    html = response.read().decode()
                    connection.close()
                    self.assertIn("polyethylene_h", html)
                    self.assertIn("polyethylene_c", html)
                    self.assertIn('id="atom"', html)
                    self.assertIn('justify-content:center;flex-wrap:wrap', html)
                    for dataset in ("graphite", "../polyethylene_h", "polyethylene_H"):
                        with self.assertRaises(ValueError):
                            requests.submit({**REQUEST, "material": dataset})
                    for entry in entries:
                        with patch.object(launch.threading, "Thread") as worker:
                            worker.return_value.is_alive.return_value = False
                            requests.submit({**REQUEST, "material": entry["dataset"]})
                            self.assertEqual(requests.current["request"]["material"], entry["dataset"])
                finally:
                    server.shutdown()
                    thread.join()


class LocalLaunchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.release = threading.Event()
        self.started = threading.Event()
        self.fail = False

        def runner(request, directory, update):
            update("generate_endf", 50)
            self.started.set()
            if not self.release.wait(5):
                raise RuntimeError("Test timed out")
            update("validate_endf", 100, "ace")
            if self.fail:
                raise ValueError("ACE failed")
            update("publish_results")
            with ZipFile(directory / "endf-samples.zip", "w") as archive:
                archive.writestr("report.html", REPORT)
                archive.writestr("manifest.json", json.dumps({
                    **request, "samples": [{"sample_id": 9, "encoded_temperature_k": 293.6},
                                            {"sample_id": 12, "encoded_temperature_k": 293.6}],
                    "reference_library": "JEFF-4.0", "engine": "njoy",
                    "reference": {"sample_id": 0, "encoded_temperature_k": 293.6},
                    "runtime": {"tara_version": "1.1.10"}, "dataset_id": "fixture-id",
                    "ace_validation": {"sample_id": 9, "export_index": 1},
                }))

        self.requests = launch.LocalRequests(self.root, runner)
        self.server = launch.LocalServer(0, self.requests)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02})
        self.thread.start()
        self.addCleanup(self.close)

    def close(self):
        self.release.set()
        self.requests.join()
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def http(self, method, path, value=None, *, auth=True, headers=None):
        head = {"Content-Type": "application/json"} if value is not None else {}
        if auth:
            head["X-TARA-Session"] = self.server.token
        head.update(headers or {})
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request(method, path, body=None if value is None else json.dumps(value), headers=head)
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def submit(self):
        code, data = self.http("POST", "/api/requests", REQUEST)
        self.assertEqual(code, 202)
        self.assertTrue(self.started.wait(3))
        return json.loads(data)["id"]

    def test_only_local_page_and_allowlisted_assets_are_served(self):
        code, data = self.http("GET", "/", auth=False)
        self.assertEqual(code, 200)
        self.assertIn(self.server.token.encode(), data)
        for path in launch.ASSETS:
            self.assertEqual(self.http("GET", path, auth=False)[0], 200)
        for path in ("/materials/manifest.json", "/.git/config", "/../README.md"):
            self.assertEqual(self.http("GET", path)[0], 404)
        self.assertEqual(self.http("GET", "/", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.http("GET", "/", headers={"Sec-Fetch-Site": "cross-site"})[0], 403)

    def test_top_level_navigation_does_not_relax_api_security(self):
        navigation = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate",
                      "Sec-Fetch-Dest": "document"}
        for path in ("/", "/?utm_source=chatgpt.com"):
            code, data = self.http("GET", path, auth=False, headers=navigation)
            self.assertEqual(code, 200)
            self.assertIn(self.server.token.encode(), data)
        for headers in ({**navigation, "Host": "evil.example"},
                        {**navigation, "Origin": "https://evil.example"},
                        {**navigation, "Sec-Fetch-Dest": "iframe"},
                        {**navigation, "Sec-Fetch-Mode": "cors"}):
            self.assertEqual(self.http("GET", "/", auth=False, headers=headers)[0], 403)
        for path in ("/api/requests/unknown", "/api/requests/unknown/download",
                     "/api/requests/unknown/report", "/api/requests/unknown/manifest",
                     "/request-backend.mjs"):
            self.assertEqual(self.http("GET", path, headers=navigation)[0], 403)
        self.assertEqual(self.http("POST", "/api/requests", REQUEST, headers=navigation)[0], 403)
        self.assertEqual(self.http("POST", "/api/requests", REQUEST, auth=False)[0], 403)
        self.assertIsNone(self.requests.current)

    def test_reject_unauthorized_cross_origin_and_invalid_requests(self):
        self.assertEqual(self.http("POST", "/api/requests", REQUEST, auth=False)[0], 403)
        self.assertEqual(self.http("POST", "/api/requests", REQUEST,
                                   headers={"Origin": "https://evil.example"})[0], 403)
        for change in ({"count": True}, {"count": 0}, {"count": 2.5}, {"count": 1001}, {"temperature_k": -1},
                       {"temperature_k": float("inf")}, {"temperature_k": True}, {"material": "../graphite"}):
            self.assertEqual(self.http("POST", "/api/requests", {**REQUEST, **change})[0], 400)
        self.assertIsNone(self.requests.current)

    def test_accepts_local_requests_above_preview_limit(self):
        """Pass the maximum supported count to the local pipeline unchanged."""
        request = {**REQUEST, "count": 1000}
        code, data = self.http("POST", "/api/requests", request)
        self.assertEqual(code, 202)
        self.assertTrue(self.started.wait(3))
        identifier = json.loads(data)["id"]
        status = json.loads(self.http("GET", f"/api/requests/{identifier}")[1])
        self.assertEqual(status["request"], request)

    def test_progress_busy_and_validated_zip_retrieval(self):
        identifier = self.submit()
        route = f"/api/requests/{identifier}"
        code, data = self.http("GET", route)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(data)["progress_percent"], 50)
        self.assertEqual(self.http("GET", route, auth=False)[0], 403)
        self.assertEqual(self.http("GET", route + "/download")[0], 409)
        self.assertEqual(self.http("POST", "/api/requests", REQUEST)[0], 409)
        self.release.set()
        self.requests.join()
        status = json.loads(self.http("GET", route)[1])
        self.assertEqual(status["state"], "succeeded")
        self.assertTrue(status["download_available"])
        self.assertEqual(status["summary"], {
            "material": "graphite", "material_state": "solid", "temperature_k": 293.6,
            "encoded_temperatures_k": [293.6],
            "sample_count": 2, "reference_included": True, "ace_export_index": 1,
            "reference_library": "JEFF-4.0", "engine": "njoy",
            "tara_version": "1.1.10", "dataset_id": "fixture-id", "ace_sample_id": 9,
            "archive_bytes": (self.root / identifier / "endf-samples.zip").stat().st_size,
        })
        code, data = self.http("GET", route + "/download")
        self.assertEqual(code, 200)
        self.assertEqual(data, (self.root / identifier / "endf-samples.zip").read_bytes())
        self.assertEqual(self.http("GET", route + "/download", auth=False)[0], 403)
        self.assertEqual(self.http("GET", "/api/requests/unknown")[0], 404)
        next_id = self.submit()
        self.requests.join()
        self.assertNotEqual(next_id, identifier)
        self.assertTrue((self.root / identifier / "endf-samples.zip").exists())

    def test_report_members_are_authenticated_and_bound_to_successful_request(self):
        identifier = self.submit()
        route = f"/api/requests/{identifier}"
        for member in ("report", "manifest"):
            self.assertEqual(self.http("GET", f"{route}/{member}", auth=False)[0], 403)
            self.assertEqual(self.http("GET", f"{route}/{member}")[0], 409)
        self.release.set()
        self.requests.join()
        with ZipFile(self.root / identifier / "endf-samples.zip") as source:
            self.assertEqual(self.http("GET", route + "/report"), (200, source.read("report.html")))
            self.assertEqual(self.http("GET", route + "/manifest"), (200, source.read("manifest.json")))
        for member in ("report", "manifest"):
            self.assertEqual(self.http("GET", f"{route}/{member}", auth=False)[0], 403)
            self.assertEqual(self.http("GET", f"{route}/{member}", headers={"Origin": "https://evil.example"})[0], 403)
            self.assertEqual(self.http("GET", f"/api/requests/unknown/{member}")[0], 404)
        self.assertEqual(self.http("GET", route + "/report.html")[0], 404)
        self.assertEqual(self.http("GET", route + "/../report")[0], 404)
        next_id = self.submit()
        self.requests.join()
        self.assertNotEqual(next_id, identifier)
        self.assertEqual(self.http("GET", route + "/report")[0], 404)

    def test_missing_report_does_not_disable_zip_download(self):
        identifier = self.submit()
        self.release.set()
        self.requests.join()
        archive = self.root / identifier / "endf-samples.zip"
        with ZipFile(archive) as source:
            manifest = source.read("manifest.json")
        with ZipFile(archive, "w") as source:
            source.writestr("manifest.json", manifest)
        route = f"/api/requests/{identifier}"
        self.assertEqual(self.http("GET", route + "/report")[0], 404)
        self.assertEqual(self.http("GET", route + "/download")[0], 200)
        archive.write_bytes(b"not a ZIP")
        self.assertEqual(self.http("GET", route + "/report")[0], 500)

    def test_ace_failure_never_enables_download(self):
        self.fail = True
        identifier = self.submit()
        with redirect_stderr(StringIO()):
            self.release.set()
            self.requests.join()
        route = f"/api/requests/{identifier}"
        status = json.loads(self.http("GET", route)[1])
        self.assertEqual(status["state"], "failed")
        self.assertEqual(status["phase"], "ace")
        self.assertFalse(status["download_available"])
        self.assertIsNone(status["summary"])
        self.assertEqual(self.http("GET", route + "/download")[0], 409)
        self.assertEqual(self.http("GET", route + "/report")[0], 409)
        self.assertEqual(self.http("GET", route + "/manifest")[0], 409)
        self.assertFalse((self.root / identifier / "endf-samples.zip").exists())

    def test_close_rejects_unauthorized_and_active_requests(self):
        self.assertEqual(self.http("POST", "/api/close", auth=False)[0], 403)
        self.assertEqual(self.http("POST", "/api/close", headers={"Origin": "https://evil.example"})[0], 403)
        identifier = self.submit()
        self.assertEqual(self.http("POST", "/api/close")[0], 409)
        self.assertFalse(self.requests.closing)
        self.release.set()
        self.requests.join()
        self.assertEqual(self.http("POST", "/api/close")[0], 200)
        self.thread.join(3)
        self.assertFalse(self.thread.is_alive())
        self.assertTrue(self.requests.closing)
        self.assertTrue((self.root / identifier / "endf-samples.zip").is_file())
        with self.assertRaises(launch.BusyError):
            self.requests.submit(REQUEST)

    def test_summary_uses_catalogue_material_state(self):
        catalogue = self.root / "materials"
        catalogue.mkdir()
        (catalogue / "manifest.json").write_text(json.dumps({"materials": [
            {"material_id": "fixture-liquid", "material_state": "liquid"},
        ]}), encoding="utf-8")
        archive = self.root / "fixture.zip"
        with ZipFile(archive, "w") as source:
            source.writestr("manifest.json", json.dumps({
                "material": "fixture-liquid", "temperature_k": 300,
                "samples": [{"encoded_temperature_k": 299.9}, {"encoded_temperature_k": 300}],
                "reference_library": "fixture", "engine": "njoy",
                "runtime": {"tara_version": "test"}, "dataset_id": "fixture-id",
                "ace_validation": {"sample_id": 1},
            }))
        with patch.object(launch, "ROOT", self.root):
            summary = launch.thermal_scattering_summary(archive)
        self.assertEqual(summary["material_state"], "liquid")
        self.assertEqual(summary["encoded_temperatures_k"], [299.9, 300])

    def test_summary_failure_preserves_validated_zip(self):
        identifier = self.submit()
        with (patch.object(launch, "thermal_scattering_summary", side_effect=ValueError("summary unavailable")),
              redirect_stderr(StringIO())):
            self.release.set()
            self.requests.join()
        status = self.requests.status(identifier)
        self.assertEqual(status["state"], "succeeded")
        self.assertIsNone(status["summary"])
        self.assertTrue(status["download_available"])
        self.assertEqual(self.http("GET", f"/api/requests/{identifier}/download")[0], 200)

    def test_selected_launch_uses_native_pipeline_only(self):
        from tara_samples.export import pipeline as native

        material = "polyethylene_h"
        request = {**REQUEST, "material": material}
        source = self.root / "private.h5"
        source.touch()
        update = Mock()
        with (patch.object(launch.dataset_access, "_dataset_path", return_value=source),
              patch.object(launch, "_native_component") as capability,
              patch.object(native, "generate_bundle") as generate,
              patch.object(launch.pipeline, "select") as hosted):
            launch.run_pipeline(request, self.root, update, njoy_exec="njoy",
                                material=material, n_jobs=1, seed=42)
            capability.assert_called_once_with(material)
            generate.assert_called_once_with(material, 293.6, 2, self.root / "endf-samples.zip",
                seed=42, base_endf=None, njoy_exec="njoy", backend="ncrystal", sample_writer="native",
                elastic_mode="mixed", n_jobs=1, statistical=True, progress=update)
            hosted.assert_not_called()
            with self.assertRaisesRegex(ValueError, "Select polyethylene_h"):
                launch.run_pipeline(REQUEST, self.root, update, njoy_exec="njoy", material=material)
            with self.assertRaisesRegex(ValueError, "one native writer"):
                launch.run_pipeline(request, self.root, update, njoy_exec="njoy", material=material, n_jobs=2)

    def test_pipeline_wiring_and_cleanup(self):
        dataset = self.root / "graphite.h5"
        dataset.touch()
        base = self.root / "base.endf"
        base.touch()
        output = self.root / "output"
        output.mkdir()
        updates = []
        plan = {"sample_ids": [1, 2]}
        receipt = {"manifest": {}}

        def generate(selected, work, njoy, *, progress, n_jobs=1):
            self.assertEqual(selected, plan)
            work.mkdir()
            progress(0, None)
            progress(100, None)

        from tara_samples.export import neutron_input
        resolved = neutron_input.ResolvedNeutron(base, None)

        def validate(selected, work, *, njoy_exec, progress, n_jobs=1, resolved_base):
            self.assertIs(resolved_base, resolved)
            self.assertEqual(njoy_exec, "njoy")
            self.assertTrue(work.is_dir())
            progress(100, "ace")
            return receipt

        def publish(selected, work, result, destination):
            self.assertEqual(result, receipt)
            destination.touch()

        with (patch.object(launch.dataset_access, "_dataset_path", return_value=dataset),
              patch.object(neutron_input, "resolve_for_plan", return_value=nullcontext(resolved)),
              patch.object(launch.pipeline, "export", None),
              patch.object(launch.pipeline, "select", return_value=plan) as select,
              patch.object(launch.pipeline, "generate", side_effect=generate),
              patch.object(launch.pipeline, "validate", side_effect=validate),
              patch.object(launch.pipeline, "publish", side_effect=publish)):
            launch.run_pipeline(REQUEST, output, lambda *args: updates.append(args), base_endf=base, njoy_exec="njoy", n_jobs=1)
        self.assertEqual(select.call_args.args[:3], ("graphite", 293.6, 2))
        self.assertEqual(select.call_args.kwargs, {"statistical": True, "n_jobs": 1})
        self.assertEqual(updates, [("validate_request",), ("filter_dataset",), ("generate_endf", 0),
                                   ("generate_endf", 0, None), ("generate_endf", 100, None),
                                   ("validate_endf", 0), ("validate_endf", 100, "ace"), ("publish_results",)])
        self.assertEqual([p.name for p in output.iterdir()], ["endf-samples.zip"])

    def test_default_pipeline_combines_generation_and_validation(self):
        dataset = self.root / "graphite.h5"
        dataset.touch()
        base = self.root / "base.endf"
        base.touch()
        plan = {"sample_ids": [1, 2]}
        checked = {1: (Path("sample_000001.endf"), 293.6)}
        updates = []
        from tara_samples.export import neutron_input
        resolved = neutron_input.ResolvedNeutron(base, None)
        with (patch.object(launch.dataset_access, "_dataset_path", return_value=dataset),
              patch.object(neutron_input, "resolve_for_plan", return_value=nullcontext(resolved)),
              patch.object(launch.pipeline, "select", return_value=plan),
              patch.object(launch.pipeline, "generate", return_value=checked) as generate,
              patch.object(launch.pipeline, "validate", return_value={}) as validate,
              patch.object(launch.pipeline, "publish")):
            launch.run_pipeline(REQUEST, self.root, lambda *args: updates.append(args),
                                base_endf=base, njoy_exec="njoy")
        self.assertEqual(generate.call_args.kwargs['n_jobs'], -1)
        self.assertTrue(generate.call_args.kwargs['combine_validation'])
        self.assertEqual(generate.call_args.kwargs['ace_base'], base)
        self.assertIs(validate.call_args.kwargs['resolved_base'], resolved)
        self.assertIsNone(validate.call_args.kwargs['ace_receipt'])
        self.assertIs(validate.call_args.kwargs['checked'], checked)
        self.assertEqual(validate.call_args.kwargs['n_jobs'], -1)

    def test_filter_failure_never_starts_generation_or_publishes(self):
        base = self.root / "base.endf"
        base.touch()
        dataset = self.root / "graphite.h5"
        dataset.touch()
        with (patch.object(launch.dataset_access, "_dataset_path", return_value=dataset),
              patch.object(launch.pipeline, "select", side_effect=ValueError("Only 1 statistical inliers qualify")),
              patch.object(launch.pipeline, "generate") as generate,
              patch.object(launch.pipeline, "publish") as publish):
            with self.assertRaisesRegex(ValueError, "Only 1 statistical inliers qualify"):
                launch.run_pipeline(REQUEST, self.root, lambda *args: None,
                                    base_endf=base, njoy_exec="njoy", n_jobs=1, seed=42)
        generate.assert_not_called()
        publish.assert_not_called()
        self.assertFalse((self.root / "endf-samples.zip").exists())


class EnvironmentCheckTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.base, self.dataset, self.njoy = (root / name for name in ("base.endf", "graphite.h5", "njoy"))
        for path in (self.base, self.dataset, self.njoy):
            path.write_bytes(b"fixture")
        self.modules = {"numpy": SimpleNamespace(), "sklearn": SimpleNamespace(),
                        "tables": SimpleNamespace(open_file=lambda *a, **k: nullcontext())}
        for module, name in launch.TARA_APIS:
            self.modules.setdefault(module, SimpleNamespace())
            setattr(self.modules[module], name, lambda *args: None)
        self.modules["processing.backends.njoy_executable"].resolve_njoy_executable = lambda name: self.njoy
        self.start_patch(patch.object(launch.dataset_access, "_dataset_path", return_value=self.dataset))
        self.start_patch(patch.object(launch, "version", return_value="1.1.10"))
        self.start_patch(patch.object(launch.sys, "version_info", (3, 13)))
        self.start_patch(patch.object(launch, "import_module", side_effect=self.fake_import))
        self.start_patch(patch.object(launch.os, "access", return_value=True))

    def start_patch(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def fake_import(self, name):
        if name not in self.modules:
            raise ModuleNotFoundError(f"No module named {name!r}")
        return self.modules[name]

    def check(self):
        return launch.check_environment(self.base, str(self.njoy))

    def test_compatible_environment(self):
        self.assertEqual(self.check(), [])

    def test_preflight_uses_owning_dataset_and_execution_modules(self):
        """The local preflight does not reach into the staged export facade."""
        with (patch.object(launch.pipeline, "export", None),
              patch.object(launch.sys, "argv", ["launch.py", "--check", "--base-endf",
                                               str(self.base), "--active-env", "--n-jobs", "1"]),
              patch.object(launch.parallel_tasks, "worker_count", wraps=launch.parallel_tasks.worker_count) as workers,
              patch.object(launch, "LocalServer") as server,
              redirect_stdout(StringIO())):
            self.assertEqual(self.check(), [])
            launch.main()
        workers.assert_called_once_with(1, 1)
        server.assert_not_called()

    def test_missing_tara_api_reports_original_error(self):
        del self.modules["input_output.leapr.workflows"]
        with patch.object(launch.shutil, "which", return_value=str(self.njoy)):
            errors = self.check()
        self.assertEqual(len(errors), 1)
        self.assertIn("input_output.leapr.workflows", errors[0])
        self.assertIn("TARA installation", errors[0])

    def test_missing_files_and_dependency_are_reported(self):
        self.base.unlink()
        self.dataset.unlink()
        self.njoy.unlink()
        del self.modules["tables"]
        errors = self.check()
        self.assertEqual(len(errors), 4)
        for text in ("Cannot import tables", "NJOY is unavailable", "graphite HDF5", "--base-endf"):
            self.assertTrue(any(text in error for error in errors), errors)

    def test_invalid_hdf5_and_python_version(self):
        def invalid(*args, **kwargs):
            raise OSError("invalid HDF5")
        self.modules["tables"].open_file = invalid
        with patch.object(launch.sys, "version_info", (3, 12)):
            errors = self.check()
        self.assertEqual(len(errors), 2)
        self.assertTrue(any("Python 3.13" in error for error in errors))
        self.assertTrue(any("invalid HDF5" in error for error in errors))

    def test_check_mode_does_not_start_server(self):
        with (patch.object(launch.sys, "argv", ["launch.py", "--check", "--base-endf", str(self.base), "--active-env", "--n-jobs", "1"]),
              patch.object(launch, "check_environment", return_value=[]),
              patch.object(launch, "LocalServer") as server,
              redirect_stdout(StringIO())):
            launch.main()
        server.assert_not_called()

    def test_owned_window_closes_after_server_stops(self):
        # A browser can request the actual page synchronously during launch.
        # Before the correction that request would time out before serve_forever.
        requests = Mock()
        window = Mock()
        order = []
        requests.join.side_effect = lambda: order.append("requests joined")
        window.close.side_effect = lambda: order.append("window closed")
        with launch.LocalServer(0, requests) as server:
            def open_window(url):
                self.assertEqual(url, server.origin + "/")
                connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                try:
                    connection.request("GET", "/")
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertIn(server.token.encode(), response.read())
                    connection.request("POST", "/api/close", headers={"X-TARA-Session": server.token})
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    response.read()
                finally:
                    connection.close()
                return window

            with (patch.object(launch.sys, "argv", ["launch.py", "--base-endf", str(self.base), "--active-env", "--n-jobs", "1"]),
                  patch.object(launch, "check_environment", return_value=[]),
                  patch.object(launch, "LocalServer", return_value=server),
                  patch.object(launch, "LocalRequests", return_value=requests),
                  patch.object(launch.application_window, "open_application_window", side_effect=open_window) as start,
                  patch.object(launch, "open_browser") as fallback,
                  redirect_stdout(StringIO())):
                launch.main()
            start.assert_called_once_with(server.origin + "/")
        self.assertEqual(order, ["requests joined", "window closed"])
        requests.begin_close.assert_called_once()
        fallback.assert_not_called()

    def test_fallback_browser_can_access_live_server(self):
        requests = Mock()
        with launch.LocalServer(0, requests) as server:
            def fallback(url):
                self.assertEqual(url, server.origin + "/")
                connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                try:
                    connection.request("GET", "/")
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    response.read()
                    connection.request("POST", "/api/close", headers={"X-TARA-Session": server.token})
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    response.read()
                finally:
                    connection.close()
                return True

            with (patch.object(launch.application_window, "open_application_window", return_value=None),
                  patch.object(launch, "open_browser", side_effect=fallback) as browser,
                  redirect_stdout(StringIO()) as log):
                launch._serve_with_browser(server, server.origin + "/")
            browser.assert_called_once_with(server.origin + "/")
        self.assertIn("normal browser tab", log.getvalue())
        requests.join.assert_called_once()

    def test_interrupted_browser_start_stops_server_and_joins_requests(self):
        requests = Mock()
        with launch.LocalServer(0, requests) as server:
            with (patch.object(launch.application_window, "open_application_window", side_effect=KeyboardInterrupt),
                  self.assertRaises(KeyboardInterrupt)):
                launch._serve_with_browser(server, server.origin + "/")
            self.assertFalse(any(thread.name == "tara-http-server" for thread in threading.enumerate()))
        requests.join.assert_called_once()

    def test_server_failure_prevents_browser_launch(self):
        requests = Mock()
        with launch.LocalServer(0, requests) as server:
            with (patch.object(server, "serve_forever", side_effect=OSError("server failure")),
                  patch.object(launch.application_window, "open_application_window") as start,
                  self.assertRaisesRegex(OSError, "server failure")):
                launch._serve_with_browser(server, server.origin + "/")
        start.assert_not_called()
        requests.join.assert_called_once()

    def test_no_browser_retains_direct_server_mode(self):
        with (patch.object(launch.sys, "argv", ["launch.py", "--no-browser", "--base-endf", str(self.base), "--active-env", "--n-jobs", "1"]),
              patch.object(launch, "check_environment", return_value=[]),
              patch.object(launch, "LocalServer") as server,
              patch.object(launch, "LocalRequests") as requests,
              patch.object(launch.application_window, "open_application_window") as window,
              patch.object(launch, "open_browser") as fallback,
              redirect_stdout(StringIO())):
            launch.main()
        server.return_value.__enter__.return_value.serve_forever.assert_called_once()
        requests.return_value.join.assert_called_once()
        window.assert_not_called()
        fallback.assert_not_called()

    def test_failed_preflight_prevents_browser_and_server(self):
        with (patch.object(launch.sys, "argv", ["launch.py", "--base-endf", str(self.base), "--active-env", "--n-jobs", "1"]),
              patch.object(launch, "check_environment", return_value=["Missing TARA"]),
              patch.object(launch, "LocalServer") as server,
              patch.object(launch, "open_browser") as browser,
              redirect_stdout(StringIO()), redirect_stderr(StringIO()) as stderr):
            with self.assertRaises(SystemExit) as failure:
                launch.main()
        self.assertEqual(failure.exception.code, 1)
        self.assertIn("Missing TARA", stderr.getvalue())
        server.assert_not_called()
        browser.assert_not_called()


class BrowserLaunchTests(unittest.TestCase):
    URL = "http://127.0.0.1:37249/"

    def test_wsl_uses_windows_browser(self):
        for environment, release in (({"WSL_INTEROP": "/run/WSL/socket"}, "linux"),
                                     ({"WSL_DISTRO_NAME": "Ubuntu"}, "linux"),
                                     ({}, "6.6.1-microsoft-standard-WSL2")):
            with (patch.object(launch.sys, "platform", "linux"),
                  patch.dict(launch.os.environ, environment, clear=True),
                  patch.object(launch.platform, "release", return_value=release),
                  patch.object(launch.subprocess, "run") as run,
                  patch.object(launch.webbrowser, "open") as native):
                self.assertTrue(launch.open_browser(self.URL))
                run.assert_called_once_with(["cmd.exe", "/c", "start", "", self.URL],
                                            check=True, timeout=10, stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL)
                native.assert_not_called()

    def test_wsl_failure_allows_manual_access(self):
        for error in (FileNotFoundError(), subprocess.CalledProcessError(1, "cmd.exe"),
                      subprocess.TimeoutExpired("cmd.exe", 10)):
            with (patch.object(launch.sys, "platform", "linux"),
                  patch.dict(launch.os.environ, {"WSL_DISTRO_NAME": "Ubuntu"}, clear=True),
                  patch.object(launch.subprocess, "run", side_effect=error),
                  patch.object(launch.webbrowser, "open") as native):
                self.assertFalse(launch.open_browser(self.URL))
                native.assert_not_called()

    def test_native_desktop_and_headless(self):
        for system, environment in (("linux", {"DISPLAY": ":0"}),
                                    ("linux", {"WAYLAND_DISPLAY": "wayland-0"}),
                                    ("win32", {}), ("darwin", {})):
            with (patch.object(launch.sys, "platform", system),
                  patch.dict(launch.os.environ, environment, clear=True),
                  patch.object(launch.platform, "release", return_value="native"),
                  patch.object(launch.webbrowser, "open", return_value=True) as native):
                self.assertTrue(launch.open_browser(self.URL))
                native.assert_called_once_with(self.URL)
                native.side_effect = launch.webbrowser.Error("no browser")
                self.assertFalse(launch.open_browser(self.URL))
        with (patch.object(launch.sys, "platform", "linux"),
              patch.dict(launch.os.environ, {}, clear=True),
              patch.object(launch.platform, "release", return_value="native"),
              patch.object(launch.webbrowser, "open") as native):
            self.assertFalse(launch.open_browser(self.URL))
            native.assert_not_called()


if __name__ == "__main__":
    unittest.main()
