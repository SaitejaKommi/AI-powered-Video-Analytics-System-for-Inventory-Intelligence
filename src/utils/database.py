import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from src.utils.logger import logger


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class InventoryDatabase:
    """
    SQLite ledger. Stock is the count_after_event of the last row.

    Writes are synchronous: a crossing happens every few seconds and the insert
    takes about a millisecond, so a queue would only add ways to lose events.
    """

    def __init__(self, db_path="data/inventory.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS inventory_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    object_id INTEGER,
                    event_type TEXT,
                    count_after_event INTEGER
                )""")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS security_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    alert_type TEXT,
                    object_id INTEGER,
                    last_zone TEXT
                )""")
        logger.info(f"Database ready at {db_path}")

    @contextmanager
    def _connect(self):
        # sqlite3's own `with conn` commits but does not close.
        conn = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        try:
            yield conn
        finally:
            conn.close()

    def _append(self, event_type, object_id, next_count):
        """Read the last count and insert the next one under a single write lock."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT count_after_event FROM inventory_events ORDER BY id DESC LIMIT 1").fetchone()
            count = next_count(row[0] if row else 0)
            conn.execute(
                "INSERT INTO inventory_events (timestamp, object_id, event_type, count_after_event) "
                "VALUES (?, ?, ?, ?)", (_now(), object_id, event_type, count))
            conn.execute("COMMIT")
        return count

    def record_movement(self, object_id, event_type):
        """Record "IN" or "OUT" and return the new stock."""
        delta = {"IN": 1, "OUT": -1}[event_type]
        return self._append(event_type, object_id, lambda count: count + delta)

    def set_stock(self, count):
        """Opening stock, or a correction after a physical count."""
        return self._append("ADJUST", None, lambda _: int(count))

    def get_current_count(self):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT count_after_event FROM inventory_events ORDER BY id DESC LIMIT 1").fetchone()
        return row[0] if row else 0

    def has_events(self):
        with self._connect() as conn:
            return conn.execute("SELECT 1 FROM inventory_events LIMIT 1").fetchone() is not None

    def get_day_totals(self, day=None):
        """(in, out) for a YYYY-MM-DD day, today by default."""
        day = day or _now()[:10]
        with self._connect() as conn:
            rows = dict(conn.execute(
                "SELECT event_type, COUNT(*) FROM inventory_events "
                "WHERE timestamp LIKE ? GROUP BY event_type", (day + "%",)).fetchall())
        return rows.get("IN", 0), rows.get("OUT", 0)

    def insert_alert(self, alert_type, object_id, detail):
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO security_alerts (timestamp, alert_type, object_id, last_zone) "
                "VALUES (?, ?, ?, ?)", (_now(), alert_type, object_id, detail))

    def get_recent_events(self, limit=10):
        """Newest first. limit=-1 returns everything."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT timestamp, event_type, object_id, count_after_event "
                "FROM inventory_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    def get_recent_alerts(self, limit=10):
        with self._connect() as conn:
            return conn.execute(
                "SELECT timestamp, alert_type, object_id, last_zone "
                "FROM security_alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
