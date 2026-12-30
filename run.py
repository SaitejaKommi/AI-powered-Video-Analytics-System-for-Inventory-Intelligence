"""
Keeps the dashboard running: starts app.py, and starts it again if it crashes or freezes.

    python run.py [--no-browser]

Everything app.py prints goes to logs/app.log. That also avoids a Windows trap:
clicking inside the black window pauses any program that is printing to it.
"""
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8501"
CONFIG_ERROR = 2  # app.py's exit code when starting again cannot help


def healthy():
    try:
        with urllib.request.urlopen(f"{URL}/health", timeout=10):
            return True
    except (urllib.error.URLError, OSError):
        return False


def run_once(command, log_path, every=30, misses=4, start_time=60):
    """Run until it ends. Returns its exit code, or None if it froze and was killed."""
    with open(log_path, "ab") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "PYTHONUTF8": "1"})  # names in Telugu can be logged
        try:
            wait, missed = start_time, 0
            while True:
                try:
                    return process.wait(timeout=wait)
                except subprocess.TimeoutExpired:
                    wait = every
                missed = 0 if healthy() else missed + 1
                if missed >= misses:
                    return None
        except KeyboardInterrupt:  # Ctrl+C reaches app.py too, so let it stop the camera
            try:
                process.wait(timeout=30)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                pass
            return 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def main():
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    log = logs / "app.log"
    options = sys.argv[1:]
    print(f"Sri Saiteja Enterprises dashboard: {URL.replace('127.0.0.1', 'localhost')}")
    print("Keep this window open. Closing it stops the counting.")
    wait = 5
    while True:
        if log.exists() and log.stat().st_size > 5_000_000:
            log.replace(logs / "app.old.log")
        started = time.monotonic()
        code = run_once([sys.executable, "-u", "app.py", *options], log)
        if code == 0:
            return 0
        if code == CONFIG_ERROR:
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-6:]))
            return code
        wait = 5 if time.monotonic() - started > 600 else min(wait * 2, 300)
        why = "stopped answering" if code is None else "stopped unexpectedly"
        print(f"{time.strftime('%d %b, %H:%M')}  The app {why}. Starting it again in {wait} seconds. Details: {log}")
        time.sleep(wait)
        options = ["--no-browser"]  # do not open a new browser tab every time


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
