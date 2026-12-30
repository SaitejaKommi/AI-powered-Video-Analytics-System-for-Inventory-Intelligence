import os
import re
import threading
import time

# RTSP over UDP drops packets on Wi-Fi and gives smeared frames. Must be set before a capture opens.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2

from src.utils.logger import logger


def mask_credentials(source):
    """rtsp://admin:secret@host -> rtsp://***@host, safe for logs and the UI."""
    return re.sub(r"://[^/]*@", "://***@", str(source))


def open_capture(source, timeout_ms=10000):
    if isinstance(source, str) and "://" in source:
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms,
        ])
    return cv2.VideoCapture(source)


class FileSource:
    """Every frame, in order, once."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video file: {path}")
        self.connected = True
        self.finished = False

    def read(self):
        ok, frame = self.cap.read()
        self.finished = not ok
        return frame if ok else None

    def release(self):
        self.cap.release()


class LiveSource:
    """
    Newest frame from a camera, reconnecting for as long as it takes.

    A thread keeps draining the stream. If inference is slower than the camera,
    old frames are dropped; reading them in turn would fall further and further
    behind real time.
    """

    finished = False

    def __init__(self, source, max_backoff=30):
        self.source = source
        self.max_backoff = max_backoff
        self.connected = False
        self._frame = None
        self._ready = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="camera-reader")
        self._thread.start()

    def _run(self):
        backoff = 1
        while not self._stop.is_set():
            cap = open_capture(self.source)
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                if not self.connected:
                    logger.info(f"Camera connected: {mask_credentials(self.source)}")
                self.connected, backoff = True, 1
                with self._ready:
                    self._frame = frame
                    self._ready.notify()
            cap.release()
            self.connected = False
            if self._stop.is_set():
                break
            logger.warning(f"No video from {mask_credentials(self.source)}, retrying in {backoff}s")
            self._stop.wait(backoff)
            backoff = min(backoff * 2, self.max_backoff)

    def read(self, timeout=1.0):
        """Next unseen frame, or None if none arrived in time."""
        with self._ready:
            if self._frame is None:
                self._ready.wait(timeout)
            frame, self._frame = self._frame, None
            return frame

    def release(self):
        self._stop.set()
        self._thread.join(timeout=12)


def open_source(source):
    is_file = isinstance(source, str) and "://" not in source
    return FileSource(source) if is_file else LiveSource(source)


def annotate(frame, tracks, line, in_direction, stock=None):
    """Draw boxes, the counting line and, if given, the camera count on a copy of the frame."""
    frame = frame.copy()
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    for t in tracks:
        x1, y1, x2, y2 = (int(v) for v in t["bbox"])
        color = (0, 200, 0) if t["label"].lower() == "person" else (0, 165, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{t['label']} #{t['id']} {t['confidence']:.2f}"
        cv2.putText(frame, text, (x1, max(12, y1 - 5)), font, 0.45, color, 1, cv2.LINE_AA)

    a = (int(line[0] * w), int(line[1] * h))
    b = (int(line[2] * w), int(line[3] * h))
    cv2.line(frame, a, b, (0, 0, 255), 2)
    mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
    dx, dy = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[in_direction]
    tip = (mid[0] + dx * 50, mid[1] + dy * 50)
    cv2.arrowedLine(frame, mid, tip, (0, 0, 255), 2, tipLength=0.3)
    cv2.putText(frame, "IN", (tip[0] + 5, tip[1] - 8), font, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

    if stock is None:
        return frame
    cv2.rectangle(frame, (0, 0), (190, 32), (0, 0, 0), -1)
    cv2.putText(frame, f"Camera: {stock}", (8, 23), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame
