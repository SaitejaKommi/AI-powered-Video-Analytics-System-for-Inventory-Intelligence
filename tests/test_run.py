import sys

import pytest

import run
from scripts import autostart


@pytest.fixture
def start(tmp_path, monkeypatch):
    def go(code, healthy=True):
        monkeypatch.setattr(run, "healthy", lambda: healthy)
        return run.run_once([sys.executable, "-c", code], tmp_path / "app.log", every=0.1, misses=3, start_time=0.3)
    return go


def test_exit_codes_come_through(start):
    assert start("import sys; sys.exit(7)") == 7
    assert start("import time; time.sleep(1)") == 0  # slow but healthy is left alone


def test_a_frozen_app_is_killed(start):
    assert start("import time; time.sleep(60)", healthy=False) is None


def test_crashes_are_restarted_but_config_errors_are_not(tmp_path, monkeypatch, capsys):
    codes, options, waits = iter([1, None, 1, 2]), [], []
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "run_once", lambda command, log: (log.write_text("bad line\n"), options.append(command[3:]), next(codes))[2])
    monkeypatch.setattr(run.time, "sleep", waits.append)
    monkeypatch.setattr(sys, "argv", ["run.py"])
    assert run.main() == 2
    assert options == [[], ["--no-browser"], ["--no-browser"], ["--no-browser"]]
    assert waits == [10, 20, 40] and "bad line" in capsys.readouterr().out


def test_autostart_file(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    autostart.startup_file().parent.mkdir(parents=True)
    monkeypatch.setattr(autostart, "ROOT", tmp_path / "my shop")
    autostart.turn_on()
    text = autostart.startup_file().read_bytes().decode()
    assert f'"{tmp_path / "my shop" / "start.bat"}" --no-browser' in text and text.count("\r\n") == 3
