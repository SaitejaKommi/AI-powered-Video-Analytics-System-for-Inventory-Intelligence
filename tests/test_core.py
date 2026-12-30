import copy
import sqlite3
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
from src.utils.motion import MotionGate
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

OPENING = {"UltraTech": 200, "Sagar": 29}


def move(db, direction, n):
    for i in range(n):
        db.record_movement(i, direction)


def test_opening_stock_by_brand(db):
    assert db.set_counted_stock(OPENING) == {}
    assert db.get_stock() == {"UltraTech": 200, "Sagar": 29}
    assert db.get_current_count() == 229
    assert db.get_unexplained() == 0


def test_honest_sale(db):
    db.set_counted_stock(OPENING)
    slip = db.open_slip("SALE", "Ravi", {"UltraTech": 7, "Sagar": 3})
    move(db, "OUT", 4)
    assert db.get_unexplained() == 0  # half way through is not theft
    move(db, "OUT", 6)
    db.finish_slip(slip)
    assert db.get_stock() == {"UltraTech": 193, "Sagar": 26}
    assert db.get_unexplained() == 0


def test_ordered_10_loaded_15(db):
    db.set_counted_stock(OPENING)
    slip = db.open_slip("SALE", "Ravi", {"UltraTech": 10})
    move(db, "OUT", 15)
    db.finish_slip(slip)
    (row,) = db.get_slips()
    assert (row["billed"], row["seen"]) == (10, 15)
    assert db.get_stock()["UltraTech"] == 190
    assert db.get_unexplained() == 5


def test_delivery_and_bag_carried_back(db):
    db.set_counted_stock(OPENING)
    slip = db.open_slip("DELIVERY", "Truck", {"Sagar": 50})
    move(db, "IN", 48)
    db.finish_slip(slip)
    assert db.get_unexplained() == 2  # billed 50, only 48 came
    slip = db.open_slip("SALE", "Ravi", {"Sagar": 5})
    move(db, "OUT", 6)
    move(db, "IN", 1)
    assert db.get_open_slip()["seen"] == 5


def test_bags_without_a_bill_and_cancelled_bill(db):
    db.set_counted_stock(OPENING)
    move(db, "OUT", 2)
    assert db.get_unexplained() == 2
    slip = db.open_slip("SALE", "Ravi", {"Sagar": 5})
    move(db, "OUT", 3)
    db.cancel_slip(slip)
    assert db.get_stock() == OPENING and db.get_unexplained() == 5


def test_physical_count_reports_missing_per_brand(db):
    db.set_counted_stock(OPENING)
    move(db, "OUT", 5)
    assert db.set_counted_stock({"UltraTech": 195, "Sagar": 29, "ACC": 10}) == {"UltraTech": -5}
    assert db.get_unexplained() == 0
    with pytest.raises(ValueError, match="Sagar"):
        db.set_counted_stock({"UltraTech": 195, "ACC": 10})


def test_adding_a_brand_does_not_hide_missing_bags(db):
    db.set_counted_stock(OPENING)
    move(db, "OUT", 5)
    db.add_brand("ACC", 60)
    assert db.get_stock()["ACC"] == 60 and db.get_unexplained() == 5
    with pytest.raises(ValueError):
        db.add_brand("acc ", 1)


def test_only_one_open_slip_and_no_double_finish(db):
    slip = db.open_slip("SALE", "A", {"Sagar": 1})
    with pytest.raises(ValueError):
        db.open_slip("SALE", "B", {"Sagar": 1})
    with pytest.raises(ValueError):
        db.set_counted_stock(OPENING)
    db.finish_slip(slip)
    with pytest.raises(ValueError):
        db.finish_slip(slip)
    assert db.get_stock() == {"Sagar": -1}


def test_old_database_is_upgraded(tmp_path):
    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE inventory_events (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp DATETIME, "
                 "object_id INTEGER, event_type TEXT, count_after_event INTEGER)")
    conn.execute("INSERT INTO inventory_events (event_type, count_after_event) VALUES ('IN', 7)")
    conn.commit()
    conn.close()
    assert InventoryDatabase(path).record_movement(1, "IN") == 8


def test_concurrent_writers_lose_nothing(db):
    threads = [threading.Thread(target=lambda: [db.record_movement(1, "IN") for _ in range(25)]) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert db.get_current_count() == 100


# --- live log, corrections, low stock, daily total ---

def at(db, monkeypatch, *times, direction="OUT"):
    for t in times:
        monkeypatch.setattr("src.utils.database._now", lambda t=t: t)
        db.record_movement(1, direction)


def test_bags_without_a_bill_are_grouped_then_named(db, monkeypatch):
    monkeypatch.setattr("src.utils.database._now", lambda: "2026-12-30 08:00:00")
    db.set_counted_stock({"UltraTech": 200, "Maha": 90})
    at(db, monkeypatch, *[f"2026-12-30 09:{m:02}:{s:02}" for m in range(15) for s in (0, 30)])
    at(db, monkeypatch, "2026-12-30 09:10:00", direction="IN")  # a separate entry, not mixed in
    at(db, monkeypatch, "2026-12-30 10:00:00", "2026-12-30 10:01:00")
    assert db.get_live_total() == 290 - 32 + 1

    second, _, first = db.get_loads("2026-12-30")
    assert (len(first["times"]), first["start"][11:], first["end"][11:]) == (30, "09:00:00", "09:14:30")
    assert first["status"] == "UNNAMED" and len(second["times"]) == 2

    monkeypatch.setattr("src.utils.database._now", lambda: "2026-12-31 09:00:00")  # named next morning
    db.name_load(first["ids"], "Ravi", {"UltraTech": 20, "Maha": 10})
    assert db.get_stock() == {"UltraTech": 180, "Maha": 80}
    assert db.get_live_total() == 290 - 32 + 1  # naming moves nothing twice
    with pytest.raises(ValueError, match="already"):
        db.name_load(first["ids"], "Ravi", {"Maha": 30})
    with pytest.raises(ValueError, match="Only 80"):
        db.name_load(second["ids"], "Kumar", {"Maha": 81})
    db.dismiss_load(second["ids"])
    assert db.get_unnamed_total() == -1
    assert db.get_live_total() == 261 and db.get_unexplained() == -1
    assert [r["sold"] for r in db.get_day_summary("2026-12-30")] == [10, 20]
    assert [r["sold"] for r in db.get_day_summary("2026-12-31")] == [0, 0]


def test_order_opened_one_day_and_loaded_the_next_keeps_its_name(db, monkeypatch):
    monkeypatch.setattr("src.utils.database._now", lambda: "2026-12-29 19:50:00")
    db.set_counted_stock(OPENING)
    slip = db.open_slip("SALE", "Ravi", {"UltraTech": 3})
    at(db, monkeypatch, "2026-12-29 19:55:00", "2026-12-30 09:00:00", "2026-12-30 09:01:00")
    db.finish_slip(slip)
    for day in ("2026-12-29", "2026-12-30"):
        (load,) = db.get_loads(day)
        assert (load["party"], load["status"], len(load["times"])) == ("Ravi", "DONE", 3)
    assert db.get_loads("2026-12-31") == []


def test_a_full_count_closes_older_loads(db):
    db.set_counted_stock(OPENING)
    move(db, "OUT", 3)
    db.set_counted_stock({"UltraTech": 197, "Sagar": 29})
    (load,) = db.get_loads()
    assert load["status"] == "COUNTED" and db.get_live_total() == 226
    with pytest.raises(ValueError):
        db.name_load(load["ids"], "Ravi", {"UltraTech": 3})


def test_live_total_follows_a_bill_and_cancel_gives_an_unnamed_load(db):
    db.set_counted_stock(OPENING)
    slip = db.open_slip("SALE", "Ravi", {"UltraTech": 10})
    move(db, "OUT", 4)
    assert db.get_live_total() == 225 and db.get_unnamed_total() == 0
    (load,) = db.get_loads()
    assert (load["status"], load["party"], len(load["times"])) == ("OPEN", "Ravi", 4)
    db.cancel_slip(slip)
    assert db.get_live_total() == 225 and db.get_unnamed_total() == 4


def test_hand_correction_is_logged_and_hides_nothing(db):
    db.set_counted_stock(OPENING)
    slip = db.open_slip("SALE", "Ravi", {"UltraTech": 10})
    move(db, "OUT", 15)
    db.finish_slip(slip)
    db.set_brand_stock("UltraTech", 185, "Counted again", expected=190)
    assert db.get_stock()["UltraTech"] == 185 and db.get_unexplained() == 5
    ((_, brand, change, note),) = db.get_corrections()
    assert (brand, change, note) == ("UltraTech", -5, "190 to 185: Counted again")
    with pytest.raises(ValueError, match="changed"):
        db.set_brand_stock("UltraTech", 100, "x", expected=190)


def test_low_stock_alerts_once_until_restocked(db):
    db.set_counted_stock({"UltraTech": 25, "Sagar": 29})
    db.set_low_limits({"UltraTech": 20, "Sagar": 0})
    assert db.take_new_low_stock() == []
    db.set_brand_stock("UltraTech", 20, "x")
    assert db.take_new_low_stock() == [("UltraTech", 20, 20)]
    assert db.take_new_low_stock() == [] and db.get_low_stock()
    db.set_brand_stock("UltraTech", 100, "x")
    assert db.take_new_low_stock() == []
    db.set_brand_stock("UltraTech", 5, "x")
    assert len(db.take_new_low_stock()) == 1


def test_day_summary_adds_up(db):
    db.set_counted_stock(OPENING)
    db.finish_slip(db.open_slip("DELIVERY", "Truck", {"Sagar": 50}))
    db.finish_slip(db.open_slip("SALE", "Ravi", {"Sagar": 9}))
    db.set_brand_stock("Sagar", 65, "Damaged bags")
    sagar = db.get_day_summary()[0]
    assert (sagar["came"], sagar["sold"], sagar["closing"]) == (50, 9, 65)
    assert sagar["opening"] + sagar["came"] - sagar["sold"] + sagar["corrected"] == sagar["closing"]
    assert db.get_day_summary("2000-01-01") == []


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


def test_extra_bags_alert_on_the_first_extra_bag(db):
    n = Notifier()
    a = AnomalyDetector(db, n, "Cement Bag")
    for party in ("Ravi", "Kumar"):
        slip = db.open_slip("SALE", party, {"UltraTech": 10})
        for i in range(15):
            db.record_movement(i, "OUT")
            a.check_slip(i, "OUT", db.get_open_slip(), clock=i)
            assert len(n.sent) == (party == "Kumar") + (i >= 10)
        db.finish_slip(slip)
    assert n.sent == ["EXTRA_BAGS"] * 2


def test_no_bill_and_camera_offline_alerts(db):
    n = Notifier()
    a = AnomalyDetector(db, n, "Cement Bag", camera_offline_seconds=120)
    a.check_slip(1, "IN", None, clock=0)
    a.check_slip(1, "OUT", None, clock=1)
    a.check_slip(2, "OUT", None, clock=2)
    assert n.sent == ["NO_BILL"]
    for clock in range(10, 400, 10):
        a.check_camera(False, clock=clock)
    a.check_camera(True, clock=400)
    a.check_camera(False, clock=410)
    assert n.sent == ["NO_BILL", "CAMERA_OFFLINE"]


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
    assert url == "rtsp://admin:p%40ss%231@10.0.0.5:554/cam/realmonitor?channel=3&subtype=0"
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
    db.set_counted_stock({"Sagar": 10})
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


def test_camera_mode_schedule_and_day_total(db):
    cfg = load_config()
    cfg["alerts"]["business_hours"] = ["09:00", "20:00"]
    n = Notifier()
    p = Pipeline(cfg, detector=FakeDetector(), db=db, notifier=n)
    calls = []
    p.start = lambda: calls.append("start")
    noon = datetime.now().replace(hour=12)
    night = noon.replace(hour=23)
    p.tick(noon)
    assert calls == []  # never opens a camera until someone switches it on
    p.set_mode("hours")
    assert p.should_run(noon) and not p.should_run(night)
    p.set_mode("always")
    assert p.should_run(night) and "start" in calls
    db.set_counted_stock(OPENING)
    assert Pipeline(cfg, detector=FakeDetector(), db=db, notifier=n).mode == "always"  # kept after a restart
    n.sent.clear()
    p.tick(noon)
    assert n.sent == []
    p.tick(night)
    p.tick(night)
    assert n.sent == ["DAY_TOTAL"]


def test_motion_gate_rests_and_wakes():
    gate = MotionGate(hold_frames=10)
    still = np.full((720, 1280, 3), 90, np.uint8)
    assert [gate.active(still) for _ in range(30)][-1] is False
    clock = still.copy()
    clock[20:50, 1100:1120] = 255  # a digit changing in the printed time
    assert not gate.active(clock)
    bag = still.copy()
    bag[400:600, 500:700] = 160
    assert gate.active(bag)


def test_drawn_line_is_kept_per_camera(db):
    cfg = load_config()
    cfg["video"]["source"] = "rtsp://admin:old@10.0.0.5:554/cam/realmonitor?channel=3&subtype=0"
    p = Pipeline(cfg, detector=object(), db=db, notifier=Notifier())
    assert not p.line_drawn
    p.set_line([0.1, 0.6, 0.9, 0.65], "up")
    assert walk(p.counter, 1, [500] * 20, np.linspace(100, 450, 20)) == ["OUT"]
    with pytest.raises(ValueError, match="short"):
        p.set_line([0.5, 0.5, 0.51, 0.5], "up")

    def reopened(source):
        other = copy.deepcopy(cfg)
        other["video"]["source"] = source
        return Pipeline(other, detector=object(), db=db, notifier=Notifier())

    same = reopened("rtsp://admin:new@10.0.0.5:554/cam/realmonitor?channel=3&subtype=1")  # new password and stream
    assert same.line == ([0.1, 0.6, 0.9, 0.65], "up")
    assert not reopened("rtsp://admin:new@10.0.0.5:554/cam/realmonitor?channel=5&subtype=0").line_drawn


def test_frozen_camera_thread_is_noticed(db):
    p = Pipeline(load_config(), detector=object(), db=db, notifier=Notifier())
    p._beat -= 1000
    assert not p.frozen  # switched off is not frozen
    p._thread = threading.current_thread()
    assert p.frozen
    p._beat = time.monotonic()
    assert not p.frozen
