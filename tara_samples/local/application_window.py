"""Own a dedicated Chromium application window without touching other sessions."""

import base64
import os
import platform
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


# The Windows helper retains the Process handle. A unique Windows-side profile
# prevents Chrome/Edge from handing the launch to an existing browser session.
_WINDOWS_HELPER = r'''
$ErrorActionPreference = 'Stop'
$browser = $null
$profile = $null
$process = $null
try {
    foreach ($root in @(${env:ProgramFiles(x86)}, $env:ProgramFiles, $env:LOCALAPPDATA)) {
        if (-not $root) { continue }
        foreach ($relative in @('Microsoft\Edge\Application\msedge.exe', 'Google\Chrome\Application\chrome.exe')) {
            $candidate = Join-Path $root $relative
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { $browser = $candidate; break }
        }
        if ($browser) { break }
    }
    if (-not $browser) { throw 'Chrome or Edge not found' }
    $profile = Join-Path ([System.IO.Path]::GetTempPath()) ('tara-app-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $profile | Out-Null
    $url = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('URL_BASE64'))
    $arguments = @('--app=' + $url, ('--user-data-dir="' + $profile + '"'), '--no-first-run', '--no-default-browser-check')
    $process = Start-Process -FilePath $browser -ArgumentList $arguments -PassThru
    if ($process.WaitForExit(500)) { throw 'Application browser exited during startup' }
    [Console]::WriteLine('TARA_READY')
    [Console]::Out.Flush()
    [void][Console]::ReadLine()
} finally {
    if ($process -and -not $process.HasExited) {
        [void]$process.CloseMainWindow()
        if (-not $process.WaitForExit(3000)) {
            $process.Kill()
            [void]$process.WaitForExit(3000)
        }
    }
    if ($profile) { Remove-Item -LiteralPath $profile -Recurse -Force -ErrorAction SilentlyContinue }
}
'''


def is_wsl():
    return sys.platform == "linux" and bool(os.environ.get("WSL_INTEROP")
        or os.environ.get("WSL_DISTRO_NAME") or "microsoft" in platform.release().lower())


def _native_browser():
    """Find Chrome/Edge/Chromium without using the user's existing profile."""
    for name in ("msedge", "microsoft-edge", "microsoft-edge-stable", "google-chrome",
                 "google-chrome-stable", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    if sys.platform == "win32":
        roots = [os.environ.get(name) for name in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
        for root in filter(None, roots):
            for relative in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
                candidate = Path(root) / relative
                if candidate.is_file():
                    return str(candidate)
    if sys.platform == "darwin":
        for name in ("Microsoft Edge", "Google Chrome", "Chromium"):
            for root in (Path("/Applications"), Path.home() / "Applications"):
                candidate = root / f"{name}.app/Contents/MacOS/{name}"
                if candidate.is_file():
                    return str(candidate)
    return None


class ApplicationWindow:
    """Track only the process started for this application instance."""

    def __init__(self, process, *, profile=None, windows_helper=False):
        self.process = process
        self.profile = profile
        self.windows_helper = windows_helper

    def close(self):
        """Close our window and remove its disposable profile when possible."""
        process = self.process
        try:
            if self.windows_helper:
                # Ask the Windows-side owner to close its browser. Never send a
                # Linux signal to a Windows browser PID or kill by image name.
                try:
                    if process.poll() is None:
                        process.stdin.write(b"close\n")
                        process.stdin.flush()
                except OSError:
                    pass
                finally:
                    process.stdin.close()
                process.wait(timeout=12)
            elif process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        except (OSError, subprocess.SubprocessError):
            print("Could not close the dedicated application window automatically; close it manually.",
                  file=sys.stderr, flush=True)
        finally:
            if self.windows_helper and process.poll() is not None:
                process.stdout.close()
            if self.profile is not None and process.poll() is not None:
                shutil.rmtree(self.profile, ignore_errors=True)


def _open_wsl(url):
    script = _WINDOWS_HELPER.replace("URL_BASE64", base64.b64encode(url.encode()).decode("ascii"))
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    process = subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    window = ApplicationWindow(process, windows_helper=True)
    ready = queue.Queue(maxsize=1)

    def read_ready():
        try:
            ready.put(process.stdout.readline().strip() == b"TARA_READY")
        except (OSError, ValueError):
            ready.put(False)

    threading.Thread(target=read_ready, daemon=True).start()
    try:
        if ready.get(timeout=10):
            return window
    except queue.Empty:
        pass
    print("Dedicated Windows application browser did not signal readiness.",
          file=sys.stderr, flush=True)
    window.close()
    return None


def open_application_window(url):
    """Open an owned application window, or return None for ordinary-browser fallback."""
    try:
        if is_wsl():
            return _open_wsl(url)
        if sys.platform == "linux" and not any(os.environ.get(name) for name in ("DISPLAY", "WAYLAND_DISPLAY")):
            return None
        browser = _native_browser()
        if browser is None:
            return None
        profile = Path(tempfile.mkdtemp(prefix="tara-app-"))
        arguments = [browser, f"--app={url}", f"--user-data-dir={profile}",
                     "--no-first-run", "--no-default-browser-check"]
        if sys.platform == "linux":
            # This disposable profile has no user credentials. Do not unlock
            # GNOME/KWallet or change the user's normal browser password store.
            arguments.append("--password-store=basic")
        try:
            process = subprocess.Popen(arguments, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as error:
            shutil.rmtree(profile, ignore_errors=True)
            print(f"Dedicated application browser could not start ({type(error).__name__}).",
                  file=sys.stderr, flush=True)
            return None
        window = ApplicationWindow(process, profile=profile)
        try:
            status = process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            return window
        except BaseException:
            window.close()
            raise
        print(f"Dedicated application browser exited during startup (status {status}).",
              file=sys.stderr, flush=True)
        window.close()
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Dedicated application browser startup failed ({type(error).__name__}).",
              file=sys.stderr, flush=True)
    return None
