import threading
import time

import cv2

from src.alerts.anomaly import AnomalyDetector
from src.alerts.notifier import AlertManager
from src.counting.counter import LineCrossingCounter
from src.utils.config import parse_hours
from src.utils.database import InventoryDatabase
from src.utils.logger import logger
from src.utils.video import annotate, open_source


class Pipeline:
    """
    camera -> detect + track -> count -> alerts -> database

    Runs in one background thread, separate from the UI. Any number of browser
    tabs can watch, and counting continues when they are all closed.
    """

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
        self._snapshot = (None, None)
        self._snapshot_lock = threading.Lock()
        self.fps = 0.0
        self.error = None
        self._reset()

    def _reset(self):
        crossing, alerts = self.cfg["line_crossing"], self.cfg["alerts"]
        self.target = self.cfg["counting"]["target_class"]
        self.counter = LineCrossingCounter(crossing["line"], crossing["in_direction"])
        self.anomaly = AnomalyDetector(
            self.db, self.notifier, self.target, parse_hours(alerts["business_hours"]),
            alerts["cooldown_seconds"], alerts["vanish_after_seconds"], alerts["camera_offline_seconds"])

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
    def connected(self):
        return self._source is not None and self._source.connected

    def start(self):
        with self._lock:
            if self.running:
                return
            self._stop.clear()
            self.error = self._latest = None
            self.fps = 0.0
            self._reset()
            self._thread = threading.Thread(target=self._run, daemon=True, name="pipeline")
            self._thread.start()

    def stop(self):
        with self._lock:
            self._stop.set()
            if self._thread:
                self._thread.join(timeout=20)

    def _run(self):
        try:
            self.detector  # load the model before opening the camera
            self._source = open_source(self.cfg["video"]["source"])
            while not self._stop.is_set():
                started = time.monotonic()
                frame = self._source.read()
                if frame is None:
                    if self._source.finished:
                        logger.info("Video file finished")
                        break
                    self.anomaly.check_camera(self._source.connected)
                    continue
                self.anomaly.check_camera(True)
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

    def snapshot(self, max_width=960):
        """Latest annotated frame as JPEG bytes, or None. Encoded once and shared by all tabs."""
        latest = self._latest
        if latest is None:
            return None
        with self._snapshot_lock:
            if self._snapshot[0] is not latest:
                frame, tracks = latest
                crossing = self.cfg["line_crossing"]
                image = annotate(frame, tracks, crossing["line"], crossing["in_direction"],
                                 self.db.get_current_count())
                h, w = image.shape[:2]
                if w > max_width:
                    image = cv2.resize(image, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
                jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                self._snapshot = (latest, jpeg)
            return self._snapshot[1]
