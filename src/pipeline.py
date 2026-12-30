import json
import re
import threading
import time
from datetime import datetime

import cv2

from src.alerts.anomaly import AnomalyDetector
from src.alerts.notifier import AlertManager
from src.counting.counter import LineCrossingCounter
from src.utils.config import line_errors, parse_hours
from src.utils.database import InventoryDatabase
from src.utils.logger import logger
from src.utils.motion import MotionGate
from src.utils.video import annotate, mask_credentials, open_source


class Pipeline:
    """
    camera -> detect + track -> count -> alerts -> database

    Runs in one background thread, separate from the UI. Any number of browser
    tabs can watch, and counting continues when they are all closed.

    A second thread turns the camera on and off by the chosen mode, restarts it
    after an error, and sends low-stock alerts and the daily total.
    """

    MODES = ("off", "always", "hours")

    def __init__(self, cfg, detector=None, db=None, notifier=None):
        self.cfg = cfg
        self.db = db or InventoryDatabase(cfg["database"]["path"])
        self.notifier = notifier or AlertManager()
        self._detector = detector
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._source = None
        self._latest = None
        self._snapshots = {}  # plain or drawn on -> (frame and line it shows, JPEG)
        self._snapshot_lock = threading.Lock()
        self.fps = 0.0
        self.error = None
        self.resting = False
        self._finished = False  # a video file ended, do not play it again
        self._retry_at = 0.0
        self._tick_lock = threading.Lock()
        self._scheduler = None
        self._beat = time.monotonic()
        self._load_line()
        self._reset()

    def _reset(self):
        alerts = self.cfg["alerts"]
        self.target = self.cfg["counting"]["target_class"]
        self.counter = LineCrossingCounter(*self.line)
        self.anomaly = AnomalyDetector(
            self.db, self.notifier, self.target, parse_hours(alerts["business_hours"]),
            alerts["cooldown_seconds"], alerts["vanish_after_seconds"], alerts["camera_offline_seconds"])
        # The vanished-item alert needs to see every stored bag all the time.
        rest = self.cfg["video"].get("rest_when_still", True) and not alerts["vanish_after_seconds"]
        self.gate = MotionGate() if rest else None

    # --- counting line ---

    @property
    def _line_key(self):
        """A line belongs to one camera view, so another DVR channel starts without one."""
        return "line:" + re.sub(r"[?&]subtype=\d+", "", mask_credentials(self.cfg["video"]["source"]))

    def _load_line(self):
        saved = json.loads(self.db.get_setting(self._line_key) or "null")
        crossing = saved or self.cfg["line_crossing"]
        self.line_drawn = saved is not None
        self.line = (crossing["line"], crossing["in_direction"])

    def set_line(self, line, in_direction):
        """Move the counting line. Takes effect on the next frame."""
        errors = line_errors(line, in_direction)
        if errors:
            raise ValueError(errors[0])
        self.db.set_setting(self._line_key, json.dumps({"line": line, "in_direction": in_direction}))
        self.db.insert_alert("LINE_MOVED", None, "The counting line was moved")
        self._load_line()
        self.counter = LineCrossingCounter(*self.line)

    @property
    def detector(self):
        if self._detector is None:
            from src.detection.detector import DetectorTracker  # slow import, only when needed
            model = self.cfg["model"]
            self._detector = DetectorTracker(
                model["path"], self.target, self.cfg["tracking"], model["img_size"])
        return self._detector

    def process(self, frame):
        """Run one frame. Returns (tracks, crossings)."""
        tracks = self.detector.track(frame)
        h, w = frame.shape[:2]
        targets = [t for t in tracks if t["label"].lower() == self.target.lower()]
        crossings = self.counter.update(targets, (w, h))
        for obj_id, direction in crossings:
            stock = self.db.record_movement(obj_id, direction)
            logger.info(f"{self.target} #{obj_id} {direction}, camera count now {stock}")
            self.anomaly.check_slip(obj_id, direction, self.db.get_open_slip())
        self.anomaly.evaluate(tracks, crossings)
        return tracks, crossings

    # --- background thread ---

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    @property
    def frozen(self):
        """The camera thread should come round about once a second, also without video."""
        return self.running and time.monotonic() - self._beat > 180

    @property
    def connected(self):
        return self._source is not None and self._source.connected

    def start(self):
        with self._lock:
            if self.running:
                return
            self._stop.clear()
            self._latest = None
            self._beat = time.monotonic()
            self.fps = 0.0
            self._reset()
            self._thread = threading.Thread(target=self._run, daemon=True, name="pipeline")
            self._thread.start()

    def stop(self):
        with self._lock:
            self._stop.set()
            if self._thread:
                self._thread.join(timeout=20)

    # --- on/off and daily jobs ---

    @property
    def mode(self):
        return self.db.get_setting("camera_mode", "off")

    def set_mode(self, mode):
        if mode not in self.MODES:
            raise ValueError(f"Unknown camera mode: {mode}")
        if mode != self.mode:
            self.db.set_setting("camera_mode", mode)
            self.db.insert_alert("CAMERA_MODE", None, {
                "off": "Camera was switched off by hand", "always": "Camera set to always on",
                "hours": "Camera set to shop hours only"}[mode])
        self._finished = False
        self._retry_at = 0.0
        self.tick()

    def should_run(self, now):
        mode = self.mode
        return mode == "always" or (mode == "hours" and not self.anomaly.is_after_hours(now))

    def run_schedule(self, every=5):
        """Start the thread that keeps the camera in the chosen mode, also after a restart."""
        with self._lock:
            if self._scheduler is None:
                self._scheduler = threading.Thread(
                    target=self._schedule, args=(every,), daemon=True, name="schedule")
                self._scheduler.start()

    def _schedule(self, every):
        while True:
            try:
                self.tick()
            except Exception:
                logger.exception("Schedule check failed")
            time.sleep(every)

    def tick(self, now=None):
        now = now or datetime.now()
        with self._tick_lock:
            if not self.should_run(now):
                if self.running:
                    self.stop()
            elif not self.running and not self._finished and time.monotonic() >= self._retry_at:
                self._retry_at = time.monotonic() + 30
                self.start()
            for brand, left, limit in self.db.take_new_low_stock():
                detail = f"{brand} is low: {left} bags left (limit {limit})"
                logger.warning(detail)
                self.db.insert_alert("LOW_STOCK", None, detail)
                self.notifier.notify("LOW_STOCK", None, detail)
            self._send_day_total(now)

    def _send_day_total(self, now):
        """Once a day, at closing time."""
        hours, today = self.anomaly.business_hours, str(now.date())
        if hours is None or hours[0] > hours[1] or now.time() < hours[1]:
            return
        rows = self.db.get_day_summary(today)
        if not rows or self.db.get_setting("day_total_sent") == today:
            return
        self.db.set_setting("day_total_sent", today)
        lines = [f"Sold today: {sum(r['sold'] for r in rows)} bags"]
        lines += [f"  {r['brand']}: sold {r['sold']}, left {r['closing']}" for r in rows]
        out, came = self.db.get_unnamed()
        if out or came:
            lines.append(f"Not named yet, so not in this total: {out} bags out, {came} bags in")
        self.notifier.notify("DAY_TOTAL", None, "\n".join(lines))

    def _run(self):
        try:
            self.detector  # load the model before opening the camera
            self._source = open_source(self.cfg["video"]["source"])
            self.error = None
            while not self._stop.is_set():
                started = self._beat = time.monotonic()
                frame = self._source.read()
                if frame is None:
                    if self._source.finished:
                        logger.info("Video file finished")
                        self._finished = True
                        break
                    self.anomaly.check_camera(self._source.connected)
                    continue
                self.anomaly.check_camera(True)
                self.resting = self.gate is not None and not self.gate.active(frame)
                if self.resting:
                    self._latest = (frame, [])
                    continue
                tracks, _ = self.process(frame)
                self._latest = (frame, tracks)
                self.fps = 0.9 * self.fps + 0.1 / max(time.monotonic() - started, 1e-6)
        except Exception as e:
            logger.exception("Pipeline stopped")
            self.error = str(e)
        finally:
            if self._source:
                self._source.release()
                self._source = None

    def snapshot(self, plain=False, max_width=960):
        """Latest frame as JPEG bytes, or None. Encoded once and shared by all tabs. plain: nothing drawn on it."""
        latest, line = self._latest, self.line
        if latest is None:
            return None
        with self._snapshot_lock:
            shown, jpeg = self._snapshots.get(plain, ((None, None), None))
            if shown[0] is not latest or shown[1] is not line:
                frame, tracks = latest
                image = frame if plain else annotate(frame, tracks, *line)
                h, w = image.shape[:2]
                if w > max_width:
                    image = cv2.resize(image, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
                jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                self._snapshots[plain] = ((latest, line), jpeg)
            return jpeg
