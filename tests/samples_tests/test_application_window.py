"""Dedicated browser ownership and WSL interoperability contract tests."""

import base64
import io
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from tara_samples.local import application_window as app


URL = "http://127.0.0.1:37249/"


class ApplicationWindowTests(unittest.TestCase):
    def test_native_launch_uses_unique_profile_and_closes_owned_process(self):
        process = Mock()
        process.wait.side_effect = [subprocess.TimeoutExpired("browser", 0.5), 0]
        process.poll.side_effect = [None, 0]
        with (patch.object(app, "is_wsl", return_value=False),
              patch.object(app.sys, "platform", "linux"),
              patch.dict(app.os.environ, {"DISPLAY": ":0"}, clear=True),
              patch.object(app, "_native_browser", return_value="/browser"),
              patch.object(app.subprocess, "Popen", return_value=process) as start):
            window = app.open_application_window(URL)
            self.assertIsNotNone(window)
            self.addCleanup(app.shutil.rmtree, window.profile, ignore_errors=True)
            self.assertTrue(window.profile.is_dir())
            self.assertEqual(start.call_args.args[0][:3], ["/browser", f"--app={URL}",
                                                          f"--user-data-dir={window.profile}"])
            self.assertIn("--password-store=basic", start.call_args.args[0])
            window.close()
            process.terminate.assert_called_once()
            process.kill.assert_not_called()
            self.assertFalse(window.profile.exists())

    def test_non_linux_keeps_native_password_store(self):
        process = Mock()
        process.wait.side_effect = subprocess.TimeoutExpired("browser", 0.5)
        process.poll.return_value = 0
        for platform in ("win32", "darwin"):
            with (self.subTest(platform=platform),
                  patch.object(app, "is_wsl", return_value=False),
                  patch.object(app.sys, "platform", platform),
                  patch.object(app, "_native_browser", return_value="/browser"),
                  patch.object(app.subprocess, "Popen", return_value=process) as start):
                window = app.open_application_window(URL)
                try:
                    self.assertFalse(any(arg.startswith("--password-store=") for arg in start.call_args.args[0]))
                finally:
                    window.close()

    def test_native_early_exit_reports_status_and_removes_profile(self):
        process = Mock()
        process.wait.return_value = 7
        process.poll.return_value = 7
        with (patch.object(app, "is_wsl", return_value=False),
              patch.object(app.sys, "platform", "linux"),
              patch.dict(app.os.environ, {"DISPLAY": ":0"}, clear=True),
              patch.object(app, "_native_browser", return_value="/browser"),
              patch.object(app.subprocess, "Popen", return_value=process) as start,
              redirect_stderr(io.StringIO()) as stderr):
            self.assertIsNone(app.open_application_window(URL))
        self.assertIn("status 7", stderr.getvalue())
        profile = Path(start.call_args.args[0][2].split("=", 1)[1])
        self.assertFalse(profile.exists())
        process.terminate.assert_not_called()

    def test_native_spawn_failure_reports_error_and_removes_profile(self):
        with (patch.object(app, "is_wsl", return_value=False),
              patch.object(app.sys, "platform", "linux"),
              patch.dict(app.os.environ, {"DISPLAY": ":0"}, clear=True),
              patch.object(app, "_native_browser", return_value="/browser"),
              patch.object(app.subprocess, "Popen", side_effect=PermissionError) as start,
              redirect_stderr(io.StringIO()) as stderr):
            self.assertIsNone(app.open_application_window(URL))
        self.assertIn("PermissionError", stderr.getvalue())
        profile = Path(start.call_args.args[0][2].split("=", 1)[1])
        self.assertFalse(profile.exists())

    def test_native_already_closed_does_not_signal_other_processes(self):
        with tempfile.TemporaryDirectory() as root:
            profile = Path(root) / "profile"
            profile.mkdir()
            process = Mock()
            process.poll.return_value = 0
            app.ApplicationWindow(process, profile=profile).close()
            process.terminate.assert_not_called()
            process.kill.assert_not_called()
            self.assertFalse(profile.exists())

    def test_native_unresponsive_process_kills_only_owned_process(self):
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("browser", 5), 0]
        app.ApplicationWindow(process).close()
        process.terminate.assert_called_once()
        process.kill.assert_called_once()

    def test_wsl_helper_owns_windows_process_and_gets_close_message(self):
        process = Mock()
        process.stdout = io.BytesIO(b"TARA_READY\r\n")
        process.stdin = Mock()
        process.poll.side_effect = [None, 0]
        process.wait.return_value = 0
        with (patch.object(app, "is_wsl", return_value=True),
              patch.object(app.subprocess, "Popen", return_value=process) as start):
            window = app.open_application_window(URL)
        self.assertIsNotNone(window)
        command = start.call_args.args[0]
        self.assertEqual(command[:4], ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand"])
        script = base64.b64decode(command[4]).decode("utf-16-le")
        self.assertIn(base64.b64encode(URL.encode()).decode(), script)
        self.assertIn("--user-data-dir=", script)
        self.assertNotIn("--password-store=", script)
        self.assertIn("Start-Process -FilePath $browser", script)
        self.assertIn("$process.CloseMainWindow()", script)
        self.assertIn("$process.Kill()", script)
        self.assertNotIn("Stop-Process -Name", script)
        window.close()
        process.stdin.write.assert_called_once_with(b"close\n")
        process.stdin.close.assert_called_once()
        process.terminate.assert_not_called()
        process.kill.assert_not_called()

    def test_wsl_unavailable_falls_back(self):
        with (patch.object(app, "is_wsl", return_value=True),
              patch.object(app.subprocess, "Popen", side_effect=FileNotFoundError)):
            self.assertIsNone(app.open_application_window(URL))

    def test_wsl_helper_exits_without_ready_falls_back(self):
        process = Mock()
        process.stdout = io.BytesIO(b"")
        process.stdin = Mock()
        process.poll.return_value = 1
        process.wait.return_value = 1
        with (patch.object(app, "is_wsl", return_value=True),
              patch.object(app.subprocess, "Popen", return_value=process)):
            self.assertIsNone(app.open_application_window(URL))
        process.stdin.write.assert_not_called()
        process.stdin.close.assert_called_once()

    def test_no_desktop_or_supported_browser_falls_back(self):
        with (patch.object(app, "is_wsl", return_value=False),
              patch.object(app.sys, "platform", "linux"),
              patch.dict(app.os.environ, {}, clear=True),
              patch.object(app.subprocess, "Popen") as start):
            self.assertIsNone(app.open_application_window(URL))
            start.assert_not_called()
        with (patch.object(app, "is_wsl", return_value=False),
              patch.object(app.sys, "platform", "linux"),
              patch.dict(app.os.environ, {"DISPLAY": ":0"}, clear=True),
              patch.object(app, "_native_browser", return_value=None)):
            self.assertIsNone(app.open_application_window(URL))
