import copy
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import pytest

from src.alerts.anomaly import AnomalyDetector
from src.counting.counter import LineCrossingCounter
from src.pipeline import Pipeline
from src.utils.config import camera_source, load_config, parse_hours, validate
from src.utils.database import InventoryDatabase
from src.utils.video import FileSource, mask_credentials

VERTICAL = [0.5, 0, 0.5, 1]


def track(i, x, y=250, size=40, label="Cement Bag"):
    r = size / 2
    return {"id": i, "label": label, "bbox": [x - r, y - r, x + r, y + r], "confidence": 0.9}


def walk(counter, i, xs, ys=None, size=(1000, 500)):
    ys = ys if ys is not None else [250] * len(xs)
    out = []
    for x, y in zip(xs, ys):
        out += [d for _, d in counter.update([track(i, x, y)], size)]
    return out


class Notifier:
    def __init__(self):
        self.sent = []

    def notify(self, alert_type, *_):
        self.sent.append(alert_type)


@pytest.fixture
def db(tmp_path):
    return InventoryDatabase(str(tmp_path / "t.db"))


# --- counting ---

def test_direction_follows_config_not_line_order():
    for line in (VERTICAL, [0.5, 1, 0.5, 0]):
        assert walk(LineCrossingCounter(line, "right"), 1, np.linspace(300, 700, 20)) == ["IN"]
        assert walk(LineCrossingCounter(line, "left"), 1, np.linspace(300, 700, 20)) == ["OUT"]
    line = [0, 0.5, 1, 0.5]
    assert walk(LineCrossingCounter(line, "down"), 1, [500] * 20, np.linspace(100, 400, 20)) == ["IN"]


@pytest.mark.parametrize("size", [(704, 576), (1920, 1080)])
def test_same_config_works_on_sub_and_main_stream(size):
    w, h = size
    counter = LineCrossingCounter(VERTICAL, "right")
    assert walk(counter, 1, np.linspace(0.2 * w, 0.8 * w, 20), [h / 2] * 20, size) == ["IN"]


def test_jitter_on_the_line_is_not_counted():
    counter = LineCrossingCounter(VERTICAL, "right")
    assert walk(counter, 1, [400] + [495, 505] * 50 + [400]) == []


def test_crossing_survives_a_gap_and_a_fast_jump():
    counter = LineCrossingCounter(VERTICAL, "right")
    walk(counter, 1, [300, 400])
    for _ in range(30):
        counter.update([], (1000, 500))
    assert walk(counter, 1, [650]) == ["IN"]


def test_going_around_a_short_line_is_not_counted():
    doorway = [0.5, 0.6, 0.5, 1.0]
    assert walk(LineCrossingCounter(doorway, "right"), 1, [400, 600], [100, 100]) == []
    assert walk(LineCrossingCounter(doorway, "right"), 1, [400, 600], [400, 400]) == ["IN"]


# --- database ---

def test_stock_and_correction(db):
    assert db.set_stock(100) == 100
    assert db.record_movement(1, "IN") == 101
    assert db.record_movement(2, "OUT") == 100
    assert db.set_stock(98) == 98
    assert InventoryDatabase(db.db_path).get_current_count() == 98
    assert db.get_day_totals() == (1, 1)


def test_concurrent_writers_lose_nothing(db):
    threads = [threading.Thread(target=lambda: [db.record_movement(1, "IN") for _ in range(25)]) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert db.get_current_count() == 100


# --- alerts ---

NIGHT, DAY = datetime(2026, 1, 1, 23), datetime(2026, 1, 1, 12)


def test_person_after_hours_alerts_once_per_cooldown(db):
    n = Notifier()
    a = AnomalyDetector(db, n, "Cement Bag", parse_hours(["08:00", "20:00"]), cooldown_seconds=300)
    person = [track(1, 100, label="person")]
    for i in range(50):
        a.evaluate(person, [], DAY, clock=i)
    assert n.sent == []
    for i in range(4):
        a.evaluate(person, [], NIGHT, clock=100 + i)
    assert n.sent == []
    for i in range(50):
        a.evaluate(person, [], NIGHT, clock=104 + i)
    assert n.sent == ["AFTER_HOURS_PERSON"]
    a.evaluate(person, [], NIGHT, clock=500)
    assert len(n.sent) == 2


def test_normal_stocking_does_not_alert(db):
    n = Notifier()
    a = AnomalyDetector(db, n, "Cement Bag", parse_hours(["08:00", "20:00"]))
    for i in range(5):
        a.evaluate([track(i, 600)], [(i, "IN")], DAY, clock=i)
    a.evaluate([], [], DAY, clock=10_000)
    assert n.sent == []


def test_vanish_alert_is_opt_in(db):
    n = Notifier()
    a = AnomalyDetector(db, n, "Cement Bag", None, vanish_after_seconds=60)
    a.evaluate([], [(1, "IN"), (2, "IN")], DAY, clock=0)
    a.evaluate([], [(2, "OUT")], DAY, clock=10)
    a.evaluate([], [], DAY, clock=61)
    assert n.sent == ["ITEM_VANISHED"]


def test_hours_past_midnight(db):
    a = AnomalyDetector(db, Notifier(), "x", parse_hours(["18:00", "02:00"]))
    assert not a.is_after_hours(datetime(2026, 1, 1, 1))
    assert a.is_after_hours(DAY)


# --- config and video ---

def test_shipped_config_is_valid_and_mistakes_are_caught():
    cfg = load_config()
    for section, key, bad in [
        ("line_crossing", "line", [960, 0, 960, 2000]),
        ("line_crossing", "in_direction", "up"),
        ("alerts", "business_hours", [480, 1200]),  # what YAML makes of unquoted 08:00
        ("tracking", "low_thresh", "high"),
    ]:
        broken = copy.deepcopy(cfg)
        broken[section][key] = bad
        assert validate(broken), key
    assert validate(None)


def test_dvr_url_escapes_password_and_is_masked():
    url = camera_source(0, {"DVR_HOST": "10.0.0.5", "DVR_PASSWORD": "p@ss#1", "DVR_CHANNEL": "3"})
    assert url == "rtsp://admin:p%40ss%231@10.0.0.5:554/cam/realmonitor?channel=3&subtype=1"
    assert "p%40ss" not in mask_credentials(url)
    assert mask_credentials("rtsp://a:p@ss@h/x") == "rtsp://***@h/x"
    assert camera_source("0", {}) == 0


@pytest.fixture
def clip(tmp_path):
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (1000, 500))
    for _ in range(20):
        out.write(np.zeros((500, 1000, 3), np.uint8))
    out.release()
    return path


def test_video_file_plays_once(clip):
    source, n = FileSource(clip), 0
    while source.read() is not None:
        n += 1
    assert n == 20 and source.finished


class FakeDetector:
    """One bag moving left to right."""

    def __init__(self):
        self.xs = iter(np.linspace(300, 700, 20))

    def track(self, frame):
        return [track(1, next(self.xs))]


def test_pipeline_end_to_end_and_double_start(clip, db):
    cfg = load_config()
    cfg["video"]["source"] = clip
    cfg["counting"]["target_class"] = "Cement Bag"
    db.set_stock(10)
    p = Pipeline(cfg, detector=FakeDetector(), db=db, notifier=Notifier())
    before = threading.active_count()
    for _ in range(5):  # five tabs pressing Start
        p.start()
    assert threading.active_count() <= before + 1
    deadline = time.time() + 10
    while p.running and time.time() < deadline:
        time.sleep(0.02)
    assert p.error is None and not p.running
    assert db.get_current_count() == 11
    image = cv2.imdecode(np.frombuffer(p.snapshot(), np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (480, 960, 3)
