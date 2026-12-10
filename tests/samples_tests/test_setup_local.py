"""Offline regression tests for the managed Linux/WSL installer and launcher."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tara_samples.local import launch, numerical_cache, setup_local as setup


class SetupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runtime = self.root / ".tara-local"
        self.pin = "a" * 40
        self.latest = patch.object(setup, "tara_revision", return_value=self.pin).start()
        self.commands = []
        self.addCleanup(patch.stopall)
        patch.object(setup.sys, "platform", "linux").start()
        patch.object(setup.sys, "version_info", (3, 13)).start()
        patch.object(setup.shutil, "which", return_value="/usr/bin/tool").start()
        self.verify_tara = patch.object(setup, "_verify_installed_tara").start()
        self.scientific_python = patch.object(setup, "_scientific_python",
                                              return_value=sys.executable).start()

    def fake_run(self, args, **kwargs):
        self.commands.append((args, kwargs))
        if "venv" in args and "-m" in args:
            python, _ = setup.runtime_paths(self.runtime)
            python.parent.mkdir(parents=True)
            python.touch()
            python.chmod(0o700)
        if args[:2] == ["cmake", "--build"]:
            _, njoy = setup.runtime_paths(self.runtime)
            njoy.parent.mkdir(parents=True)
            njoy.touch()
            njoy.chmod(0o700)
        stdout = "b" * 40 + "\n" if "rev-parse" in args else "numpy==2.0\n"
        return subprocess.CompletedProcess(args, 0, stdout=stdout)

    def install(self):
        with patch.object(setup.subprocess, "run", side_effect=self.fake_run), redirect_stdout(StringIO()):
            setup.setup(self.root, self.runtime)

    def test_install_commands_and_provenance(self):
        self.install()
        python, njoy = setup.installed_runtime(self.root, self.runtime)
        self.assertEqual((python, njoy), setup.runtime_paths(self.runtime))
        commands = [args for args, _ in self.commands]
        self.assertIn(f"tara[plot] @ git+{setup.TARA_URL}@{self.pin}", commands[1])
        self.assertIn("--require-virtualenv", commands[1])
        self.assertTrue(any("2016.78" in command and "clone" in command for command in commands))
        self.assertTrue(any(command[:2] == ["cmake", "--build"] for command in commands))
        self.assertTrue(all(kwargs["check"] for _, kwargs in self.commands))
        self.assertTrue(all(kwargs["cwd"] == self.root for _, kwargs in self.commands))
        record = json.loads((self.runtime / "installed.json").read_text())
        self.assertEqual(record, {"tara_commit": self.pin, "njoy_release": "2016.78", "njoy_commit": "b" * 40,
                                  "njoy_sha256": hashlib.sha256(b"").hexdigest()})
        self.assertIn("numpy==2.0", (self.runtime / "requirements-installed.txt").read_text())
        before = len(self.commands)
        self.install()
        self.assertEqual(len(self.commands), before + 1)
        self.assertEqual(self.commands[-1][0], self.commands[before - 1][0])
        self.assertEqual(Path(self.commands[-1][0][3]).name, "numerical_cache.py")
        self.assertEqual(self.commands[-1][1]["env"]["NUMBA_CACHE_DIR"], "")

    def test_cache_failure_can_retry_without_runtime_rebuild(self):
        """Retain the verified venv and NJOY after a cache-only failure."""
        with patch.object(setup, "_prepare_numerical_cache", side_effect=RuntimeError("cache failed")):
            with self.assertRaisesRegex(RuntimeError, "cache failed"):
                self.install()
        self.assertEqual(setup.installed_runtime(self.root, self.runtime), setup.runtime_paths(self.runtime))
        before = len(self.commands)
        with patch.object(setup.shutil, "which", return_value=None):
            self.install()
        self.assertEqual(len(self.commands), before + 1)
        self.assertEqual(Path(self.commands[-1][0][3]).name, "numerical_cache.py")

    def test_setup_from_older_python_uses_selected_scientific_interpreter(self):
        self.scientific_python.return_value = "/opt/scientific/bin/python3.13"
        with patch.object(setup.sys, "version_info", (3, 11)):
            self.install()
        self.assertEqual(self.commands[0][0], [self.scientific_python.return_value,
                         "-I", "-m", "venv", str(self.runtime / "venv")])
        self.scientific_python.assert_called_once()
        # Reuse must not depend on discovering another scientific interpreter.
        self.scientific_python.side_effect = RuntimeError("No compatible Python")
        with patch.object(setup.sys, "version_info", (3, 12)):
            self.install()
        self.scientific_python.assert_called_once()

    def test_missing_scientific_python_does_not_create_directory(self):
        self.scientific_python.side_effect = RuntimeError("No compatible scientific Python")
        with patch.object(setup.sys, "version_info", (3, 12)):
            with self.assertRaisesRegex(RuntimeError, "No compatible scientific Python"):
                setup.setup(self.root, self.runtime)
        self.assertFalse(self.runtime.exists())

    def test_install_failure_does_not_mark_runtime_ready(self):
        with patch.object(setup.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "pip")):
            with redirect_stdout(StringIO()), self.assertRaises(subprocess.CalledProcessError):
                setup.setup(self.root, self.runtime)
        self.assertFalse((self.runtime / "installed.json").exists())
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            setup.installed_runtime(self.root, self.runtime)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            setup.setup(self.root, self.runtime)

    def test_launch_verifies_receipt_without_resolving_main(self):
        self.install()
        self.latest.reset_mock()
        self.latest.side_effect = RuntimeError("network unavailable")
        self.assertEqual(setup.installed_runtime(self.root, self.runtime), setup.runtime_paths(self.runtime))
        self.latest.assert_not_called()

    def test_update_preserves_njoy_and_refreshes_receipt_and_cache(self):
        self.install()
        _, njoy = setup.runtime_paths(self.runtime)
        original_stat = njoy.stat()
        old = json.loads((self.runtime / "installed.json").read_text())
        cache_receipt = self.runtime / numerical_cache.RECEIPT
        cache_receipt.write_text("old cache")
        self.latest.return_value = "c" * 40
        self.commands.clear()
        self.install()
        commands = [args for args, _ in self.commands]
        self.assertFalse(any("venv" in args or "clone" in args or args[0] == "cmake" for args in commands))
        self.assertIn(f"tara[plot] @ git+{setup.TARA_URL}@{'c' * 40}", commands[0])
        self.assertIn("--upgrade", commands[0])
        self.assertEqual(json.loads((self.runtime / "installed.json").read_text()),
                         {**old, "tara_commit": "c" * 40})
        self.assertEqual(njoy.stat(), original_stat)
        self.assertFalse(cache_receipt.exists())
        self.assertEqual(commands[-1][-1], "c" * 40)
        self.verify_tara.assert_called_with(setup.runtime_paths(self.runtime)[0], "c" * 40, self.runtime)
        self.scientific_python.assert_called_once()

    def test_same_version_update_forces_exact_source_if_pip_keeps_old_commit(self):
        self.install()
        self.latest.return_value = "c" * 40
        self.commands.clear()
        self.verify_tara.side_effect = [ValueError("old commit"), None, None]
        self.install()
        commands = [args for args, _ in self.commands]
        self.assertIn("--force-reinstall", commands[1])
        self.assertIn("--no-deps", commands[1])
        self.assertEqual(commands[0][-1], commands[1][-1])

    def test_failed_update_blocks_launch_and_can_retry(self):
        self.install()
        self.latest.return_value = "c" * 40
        cache_receipt = self.runtime / numerical_cache.RECEIPT
        cache_receipt.write_text("old cache")
        with patch.object(setup.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "pip")):
            with redirect_stdout(StringIO()), self.assertRaises(subprocess.CalledProcessError):
                setup.setup(self.root, self.runtime)
        record = json.loads((self.runtime / "installed.json").read_text())
        self.assertIsNone(record["tara_commit"])
        self.assertFalse(cache_receipt.exists())
        with self.assertRaisesRegex(RuntimeError, "update is incomplete"):
            setup.installed_runtime(self.root, self.runtime)
        self.commands.clear()
        self.install()
        self.assertEqual(json.loads((self.runtime / "installed.json").read_text())["tara_commit"], "c" * 40)
        self.assertFalse(any(args[0] == "cmake" for args, _ in self.commands))

    def test_resolution_failure_does_not_change_runtime(self):
        self.install()
        receipt = self.runtime / "installed.json"
        before = receipt.read_bytes()
        cache_receipt = self.runtime / numerical_cache.RECEIPT
        cache_receipt.write_text("existing cache")
        self.latest.side_effect = subprocess.CalledProcessError(1, "git")
        with self.assertRaises(subprocess.CalledProcessError):
            self.install()
        self.assertEqual(receipt.read_bytes(), before)
        self.assertEqual(cache_receipt.read_text(), "existing cache")

    def test_managed_launch_rejects_drift_setup_repairs_tara_but_not_njoy(self):
        self.install()
        python, njoy = setup.runtime_paths(self.runtime)
        self.verify_tara.side_effect = ValueError("Installed TARA source changed")
        with self.assertRaisesRegex(RuntimeError, "Installed TARA source changed"):
            setup.installed_runtime(self.root, self.runtime)
        self.verify_tara.assert_called_with(python, self.pin, self.runtime)
        self.verify_tara.side_effect = [ValueError("Installed TARA source changed"), None, None]
        self.install()
        self.verify_tara.side_effect = None
        self.assertEqual(setup.installed_runtime(self.root, self.runtime), (python, njoy))

        njoy.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "Managed NJOY executable changed"):
            self.install()
        self.assertEqual(njoy.read_bytes(), b"changed")

    def test_legacy_managed_record_still_checks_installed_tara(self):
        """Reuse an installation that predates the NJOY binary hash field."""
        self.install()
        record_path = self.runtime / "installed.json"
        record = json.loads(record_path.read_text())
        record.pop("njoy_sha256")
        record_path.write_text(json.dumps(record))
        self.verify_tara.reset_mock()
        self.assertEqual(setup.installed_runtime(self.root, self.runtime), setup.runtime_paths(self.runtime))
        self.verify_tara.assert_called_once()

    def test_missing_tools_does_not_create_directory(self):
        with patch.object(setup.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "gfortran"):
                setup.setup(self.root, self.runtime)
        self.assertFalse(self.runtime.exists())

    def test_environment_isolation(self):
        with patch.dict(os.environ, {"PYTHONPATH": "/other/tara", "PIP_TARGET": "/other/env",
                                    "TARA_SAMPLES_RUNTIME_IMAGE": "hosted", "NJOY_EXEC": "/other/njoy",
                                    "VIRTUAL_ENV": "/other/env", "PATH": "/bin"}, clear=True):
            env = setup.runtime_environment(self.runtime)
        for name in ("PYTHONPATH", "PIP_TARGET", "TARA_SAMPLES_RUNTIME_IMAGE", "NJOY_EXEC"):
            self.assertNotIn(name, env)
        self.assertEqual(env["VIRTUAL_ENV"], str(self.runtime / "venv"))
        self.assertEqual(env["PATH"], str(self.runtime / "venv/bin") + os.pathsep + "/bin")

    def test_unsupported_platform(self):
        with patch.object(setup.sys, "platform", "win32"):
            with self.assertRaisesRegex(RuntimeError, "Linux and WSL"):
                setup.setup(self.root, self.runtime)
        self.assertFalse(self.runtime.exists())


class RevisionResolutionTests(unittest.TestCase):
    def test_resolves_exactly_main_from_official_remote(self):
        revision = "d" * 40
        with patch.object(setup.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=f"{revision}\trefs/heads/main\n")) as run:
            self.assertEqual(setup.tara_revision(), revision)
        self.assertEqual(run.call_args.args[0],
                         ["git", "ls-remote", "--exit-code", setup.TARA_URL, "refs/heads/main"])
        self.assertTrue(run.call_args.kwargs["check"])

    def test_rejects_ambiguous_or_invalid_remote_response(self):
        for response in ("", "a" * 40 + "\trefs/heads/other\n", "0" * 40 + "\trefs/heads/main\n",
                         ("a" * 40 + "\trefs/heads/main\n") * 2):
            with (self.subTest(response=response), patch.object(setup.subprocess, "run",
                  return_value=subprocess.CompletedProcess([], 0, stdout=response))):
                with self.assertRaisesRegex(ValueError, "TARA main revision"):
                    setup.tara_revision()


class InstalledIdentityTests(unittest.TestCase):
    def test_real_isolated_probe_checks_commit_origin_and_source_bytes(self):
        import base64

        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory)
            python, _ = setup.runtime_paths(runtime)
            subprocess.run([sys.executable, "-I", "-m", "venv", "--without-pip", str(runtime / "venv")],
                           check=True, capture_output=True)
            site = Path(subprocess.check_output([str(python), "-I", "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip())
            metadata = site / "tara-0.0.0.dist-info"
            metadata.mkdir()
            (metadata / "METADATA").write_text("Name: tara\nVersion: 0.0.0\n")
            source = site / "tara_identity_fixture.py"
            source.write_bytes(b"fixture = True\n")
            digest = base64.urlsafe_b64encode(hashlib.sha256(source.read_bytes()).digest()).decode().rstrip("=")
            (metadata / "RECORD").write_text(f"{source.name},sha256={digest},{source.stat().st_size}\n")
            pin = "a" * 40
            direct_url = metadata / "direct_url.json"
            install = {"url": setup.TARA_URL, "vcs_info": {"vcs": "git", "commit_id": pin}}
            direct_url.write_text(json.dumps(install))
            setup._verify_installed_tara(python, pin, runtime)
            with self.assertRaisesRegex(ValueError, "expected revision"):
                setup._verify_installed_tara(python, "b" * 40, runtime)
            direct_url.write_text(json.dumps({**install, "url": "https://example.invalid/TARA.git"}))
            with self.assertRaisesRegex(ValueError, "official Git repository"):
                setup._verify_installed_tara(python, pin, runtime)
            direct_url.write_text(json.dumps(install))
            source.write_bytes(b"fixture = False\n")
            with self.assertRaisesRegex(ValueError, "source changed"):
                setup._verify_installed_tara(python, pin, runtime)


class NumericalCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.runtime = Path(temporary.name).resolve()
        self.python = self.runtime / "venv/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        self.cache = self.runtime / "numba-cache/prepared-test"
        self.cache.mkdir(parents=True)
        self.pin = "a" * 40
        self.install_receipt = self.runtime / "installed.json"
        self.install_receipt.write_text(json.dumps({"tara_commit": self.pin}))
        self.direct_url = self.runtime / "direct_url.json"
        self.direct_url.write_text(json.dumps({"vcs_info": {"commit_id": self.pin}}))
        self.receipt = self.runtime / numerical_cache.RECEIPT
        self.receipt.write_text(json.dumps({
            "cache": self.cache.name,
            "identity": {
                "python": sys.version, "host": numerical_cache._host(),
                "runtime": str(self.runtime), "tara_commit": self.pin,
                "tara_direct_url": str(self.direct_url),
                "files": {str(self.python): numerical_cache._stamp(self.python),
                          str(self.direct_url): numerical_cache._stamp(self.direct_url)},
            },
        }))

    def configured_cache(self, environment):
        """Return the cache environment as configured by the startup hook."""
        with (patch.dict(os.environ, environment, clear=True),
              patch.dict(sys.modules, {"numba": None}),
              patch.object(sys, "prefix", str(self.runtime / "venv"))):
            del sys.modules["numba"]
            numerical_cache.configure()
            return os.environ.get("NUMBA_CACHE_DIR")

    def test_startup_uses_valid_cache_and_preserves_override(self):
        self.assertEqual(self.configured_cache({}), str(self.cache))
        self.assertEqual(self.configured_cache({"NUMBA_NUM_THREADS": "2"}), str(self.cache))
        self.assertEqual(self.configured_cache({"NUMBA_CACHE_DIR": "trial-cache"}), "trial-cache")
        self.assertIsNone(self.configured_cache({"NUMBA_CPU_NAME": "generic"}))

    def test_startup_ignores_incomplete_or_different_tara_revision(self):
        for revision in (None, "b" * 40):
            self.install_receipt.write_text(json.dumps({"tara_commit": revision}))
            self.assertIsNone(self.configured_cache({}))
        self.install_receipt.write_text(json.dumps({"tara_commit": self.pin}))
        self.direct_url.write_text(json.dumps({"vcs_info": {"commit_id": "b" * 40}}))
        self.assertIsNone(self.configured_cache({}))

    def test_startup_ignores_stale_missing_or_corrupt_receipt(self):
        with patch.object(numerical_cache, "_host", return_value="another-host"):
            self.assertIsNone(self.configured_cache({}))
        self.cache.rmdir()
        self.assertIsNone(self.configured_cache({}))
        self.cache.mkdir()
        self.python.write_text("changed interpreter")
        self.assertIsNone(self.configured_cache({}))
        self.receipt.write_text("{")
        self.assertIsNone(self.configured_cache({}))


class InterpreterDiscoveryTests(unittest.TestCase):
    def test_compatible_current_python_preferred(self):
        with (patch.object(setup.sys, "version_info", (3, 13)),
              patch.object(setup.sys, "executable", "/current/python"),
              patch.object(setup.shutil, "which") as which,
              patch.object(setup.subprocess, "run", return_value=subprocess.CompletedProcess(
                  [], 0, stdout="3.13\n")) as run):
            self.assertEqual(setup._scientific_python(), "/current/python")
        which.assert_not_called()
        self.assertEqual(run.call_args.args[0][:3], ["/current/python", "-I", "-c"])

    def test_older_python_discovers_installed_python313(self):
        for version in ((3, 11), (3, 12)):
            with (self.subTest(version=version),
                  patch.object(setup.sys, "version_info", version),
                  patch.object(setup.os, "get_exec_path", return_value=["/bin"]),
                  patch.object(setup.os, "listdir", return_value=["python3.13"]),
                  patch.object(setup.shutil, "which", return_value="/bin/python3.13") as which,
                  patch.object(setup.subprocess, "run", return_value=subprocess.CompletedProcess(
                      [], 0, stdout="3.13\n")) as run):
                self.assertEqual(setup._scientific_python(), "/bin/python3.13")
                which.assert_called_once_with("python3.13")
                self.assertEqual(run.call_args.args[0][:3], ["/bin/python3.13", "-I", "-c"])

    def test_rejects_mislabeled_or_unusable_interpreters_and_accepts_newer(self):
        with (patch.object(setup.sys, "version_info", (3, 12)),
              patch.object(setup.os, "get_exec_path", return_value=["/bin"]),
              patch.object(setup.os, "listdir", return_value=["python3.15", "python3.14", "python3.13-config"]),
              patch.object(setup.shutil, "which", side_effect=lambda name: "/bin/" + name),
              patch.object(setup.subprocess, "run", side_effect=[
                  subprocess.CompletedProcess([], 0, stdout="3.12\n"),
                  subprocess.CompletedProcess([], 1, stdout=""),
                  subprocess.CompletedProcess([], 0, stdout="3.15\n")]) as run):
            self.assertEqual(setup._scientific_python(), "/bin/python3.15")
        self.assertEqual([call.args[0][0] for call in run.call_args_list],
                         ["/bin/python3.13", "/bin/python3.14", "/bin/python3.15"])

    def test_falls_back_to_alias_when_versioned_python_is_unavailable(self):
        with (patch.object(setup.sys, "version_info", (3, 12)),
              patch.object(setup.os, "get_exec_path", return_value=["/bin"]),
              patch.object(setup.os, "listdir", side_effect=OSError("unreadable")),
              patch.object(setup.shutil, "which", side_effect=[None, "/bin/python3"]),
              patch.object(setup.subprocess, "run", return_value=subprocess.CompletedProcess(
                  [], 0, stdout="3.14\n"))):
            self.assertEqual(setup._scientific_python(), "/bin/python3")

    def test_missing_compatible_python_reports_actionable_error(self):
        with (patch.object(setup.sys, "version_info", (3, 12)),
              patch.object(setup.os, "get_exec_path", return_value=[]),
              patch.object(setup.shutil, "which", side_effect=["/bad/python", "/slow/python", "/old/python"]),
              patch.object(setup.subprocess, "run", side_effect=[
                  OSError("cannot execute"), subprocess.TimeoutExpired("python", 10),
                  subprocess.CompletedProcess([], 0, stdout="3.12\n")])):
            with self.assertRaisesRegex(RuntimeError, "No compatible scientific Python.*default Python"):
                setup._scientific_python()


class ManagedLauncherTests(unittest.TestCase):
    def test_reexecs_managed_python_preserving_arguments(self):
        python = Path("/managed/venv/bin/python")
        njoy = Path("/managed/njoy-build/njoy")
        args = ["launch.py", "--base-endf", "base.endf", "--check"]
        with (patch.object(launch.sys, "argv", args),
              patch.object(launch.sys, "version_info", (3, 11)),
              patch.object(launch.sys, "prefix", "/another/venv"),
              patch.object(setup, "installed_runtime", return_value=(python, njoy)),
              patch.object(setup, "runtime_environment", return_value={"PATH": "/bin"}),
              patch.object(launch.os, "execve", side_effect=SystemExit(0)) as execute,
              redirect_stdout(StringIO()), self.assertRaises(SystemExit)):
            launch.main()
        self.assertEqual(execute.call_args.args[0], str(python))
        self.assertEqual(execute.call_args.args[1],
                         [str(python), "-E", "-s", "-m", "tara_samples.local.launch", *args[1:]])

    def test_managed_njoy_and_explicit_override(self):
        python = Path("/managed/venv/bin/python")
        njoy = Path("/managed/njoy-build/njoy")
        for extra, expected in (([], str(njoy)), (["--njoy", "custom-njoy"], "custom-njoy")):
            with (patch.object(launch.sys, "argv", ["launch.py", "--base-endf", "base.endf", "--check", "--n-jobs", "1", *extra]),
                  patch.object(launch.sys, "prefix", str(python.parent.parent)),
                  patch.object(setup, "installed_runtime", return_value=(python, njoy)),
                  patch.object(launch, "check_environment", return_value=[]) as check,
                  patch.object(launch, "version", return_value="1.1.10"),
                  patch.dict(os.environ, {"TARA_SAMPLES_RUNTIME_IMAGE": "hosted"}),
                  redirect_stdout(StringIO())):
                launch.main()
                self.assertNotIn("TARA_SAMPLES_RUNTIME_IMAGE", os.environ)
            self.assertEqual(check.call_args.args[1], expected)

    def test_base_file_optional_in_managed_runtime(self):
        python = Path("/managed/venv/bin/python")
        njoy = Path("/managed/njoy-build/njoy")
        with (patch.object(launch.sys, "argv", ["launch.py", "--check", "--n-jobs", "1"]),
              patch.object(launch.sys, "prefix", str(python.parent.parent)),
              patch.object(setup, "installed_runtime", return_value=(python, njoy)),
              patch.object(launch, "check_environment", return_value=[]) as check,
              patch.object(launch, "version", return_value="1.1.10"),
              patch.object(launch, "LocalServer") as server,
              patch.dict(os.environ, {}), redirect_stdout(StringIO())):
            launch.main()
        check.assert_called_once_with(None, str(njoy))
        server.assert_not_called()

    def test_omitted_base_file_resolution_failure_is_reported(self):
        error = "Cannot resolve base neutron ENDF: supply a local file with --base-endf"
        with (patch.object(launch.sys, "argv",
                           ["launch.py", "--check", "--active-env", "--n-jobs", "1"]),
              patch.object(setup, "installed_runtime") as managed,
              patch.object(launch, "check_environment", return_value=[error]) as check,
              patch.object(launch, "LocalServer") as server,
              redirect_stdout(StringIO()), redirect_stderr(StringIO()) as stderr,
              self.assertRaises(SystemExit) as failure):
            launch.main()
        managed.assert_not_called()
        check.assert_called_once_with(None, "njoy")
        server.assert_not_called()
        self.assertEqual(failure.exception.code, 1)
        self.assertIn(error, stderr.getvalue())

    def test_active_environment_bypasses_managed_installation(self):
        with (patch.object(launch.sys, "argv", ["launch.py", "--base-endf", "base.endf", "--check", "--active-env", "--n-jobs", "1"]),
              patch.object(setup, "installed_runtime") as managed,
              patch.object(launch, "check_environment", return_value=[]) as check,
              patch.object(launch, "version", return_value="1.1.10"), redirect_stdout(StringIO())):
            launch.main()
        managed.assert_not_called()
        self.assertEqual(check.call_args.args[1], "njoy")


if __name__ == "__main__":
    unittest.main()
