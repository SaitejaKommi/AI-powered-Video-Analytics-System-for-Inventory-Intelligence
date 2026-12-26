import time
from datetime import datetime

from src.utils.logger import logger


class AnomalyDetector:
    """After-hours activity, and optionally items that vanish from storage."""

    # Frames a person must be tracked before alerting, so one bad detection at night is ignored.
    MIN_PERSON_FRAMES = 5

    def __init__(self, db, notifier, target_class, business_hours=None,
                 cooldown_seconds=300, vanish_after_seconds=0):
        self.db = db
        self.notifier = notifier
        self.target_class = target_class
        self.business_hours = business_hours
        self.cooldown = cooldown_seconds
        self.vanish_after = vanish_after_seconds
        self._last_alert = {}
        self._person_frames = {}
        self._inside = {}  # id -> time last seen

    def is_after_hours(self, now):
        if self.business_hours is None:
            return False
        opening, closing = self.business_hours
        t = now.time()
        if opening <= closing:
            return not opening <= t < closing
        return closing <= t < opening  # e.g. open 18:00 to 02:00

    def evaluate(self, tracks, crossings, now=None, clock=None):
        now = now or datetime.now()
        clock = time.monotonic() if clock is None else clock

        if self.is_after_hours(now):
            for obj_id, direction in crossings:
                self._alert("AFTER_HOURS_MOVEMENT", obj_id, f"{self.target_class} moved {direction}", clock)
            people = [t["id"] for t in tracks if t["label"].lower() == "person"]
            self._person_frames = {i: self._person_frames.get(i, 0) + 1 for i in people}
            for obj_id, frames in self._person_frames.items():
                if frames >= self.MIN_PERSON_FRAMES:
                    self._alert("AFTER_HOURS_PERSON", obj_id, "Person on camera outside business hours", clock)
        else:
            self._person_frames = {}

        if self.vanish_after:
            self._check_vanished(tracks, crossings, clock)

    def _check_vanished(self, tracks, crossings, clock):
        for obj_id, direction in crossings:
            if direction == "IN":
                self._inside[obj_id] = clock
            else:
                self._inside.pop(obj_id, None)
        for t in tracks:
            if t["id"] in self._inside:
                self._inside[t["id"]] = clock
        for obj_id, seen in list(self._inside.items()):
            if clock - seen > self.vanish_after:
                del self._inside[obj_id]
                self._alert("ITEM_VANISHED", obj_id, "Counted IN, then disappeared without going OUT", clock)

    def _alert(self, alert_type, obj_id, detail, clock):
        last = self._last_alert.get(alert_type)
        if last is not None and clock - last < self.cooldown:
            return
        self._last_alert[alert_type] = clock
        logger.error(f"ALERT {alert_type} [ID {obj_id}]: {detail}")
        self.db.insert_alert(alert_type, obj_id, detail)
        self.notifier.notify(alert_type, obj_id, detail)
