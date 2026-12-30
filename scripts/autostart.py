"""
Start the dashboard by itself when someone signs in to Windows.

    python scripts/autostart.py on
    python scripts/autostart.py off
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def startup_file():
    return (Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
            / "shop-dashboard.bat")


def turn_on():
    start = str(ROOT / "start.bat").replace("%", "%%")
    # chcp: so a folder name that is not in English still works.
    startup_file().write_text(f'@echo off\nchcp 65001 >nul\nstart "Shop dashboard" /min cmd /c ""{start}" --no-browser"\n',
                              encoding="utf-8", newline="\r\n")


def main():
    choice = sys.argv[1] if len(sys.argv) > 1 else ""
    if sys.platform != "win32" or choice not in ("on", "off"):
        sys.exit(__doc__)
    if choice == "on":
        turn_on()
        print("Done. The dashboard will start when this computer is signed in.")
        print(f"If you move the folder {ROOT}, run this again.")
    else:
        startup_file().unlink(missing_ok=True)
        print("Done. The dashboard will not start by itself any more.")


if __name__ == "__main__":
    main()
