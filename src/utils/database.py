import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta

from src.utils.logger import logger


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class InventoryDatabase:
    """
    Two independent records of the same godown, so they can be compared:

    - camera: inventory_events, every bag seen crossing the line
    - book:   stock_entries, stock per brand from counts, deliveries and sales

    A slip is one customer order or one delivery. While it is open, bags the
    camera sees are attached to it. Bags seen with no slip open are grouped into
    loads by the pauses between them, and the owner names each load afterwards.
    Book minus camera is what nobody explained.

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
            conn.execute("""
                CREATE TABLE IF NOT EXISTS slips (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL CHECK (kind IN ('SALE', 'DELIVERY')),
                    party TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    opened_at DATETIME NOT NULL,
                    closed_at DATETIME
                )""")
            # One doorway, so only one slip can own the bags going through it.
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_open_slip ON slips(status) WHERE status = 'OPEN'")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS slip_lines (
                    slip_id INTEGER NOT NULL REFERENCES slips(id),
                    brand TEXT NOT NULL,
                    quantity INTEGER NOT NULL CHECK (quantity > 0)
                )""")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS stock_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME NOT NULL,
                    brand TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    change INTEGER NOT NULL,
                    slip_id INTEGER REFERENCES slips(id)
                )""")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS low_limits (
                    brand TEXT PRIMARY KEY,
                    bags INTEGER NOT NULL,
                    alerted INTEGER NOT NULL DEFAULT 0
                )""")
            conn.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
            for table, column, kind in (("inventory_events", "slip_id", "INTEGER"),
                                        ("inventory_events", "mistake", "INTEGER NOT NULL DEFAULT 0"),
                                        ("stock_entries", "note", "TEXT")):
                columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
                if column not in columns:  # database from an older version
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
        logger.info(f"Database ready at {db_path}")

    @contextmanager
    def _connect(self):
        # sqlite3's own `with conn` commits but does not close.
        conn = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self):
        """One transaction, holding the write lock from the first read."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    @staticmethod
    def _camera_count(conn):
        row = conn.execute(
            "SELECT count_after_event FROM inventory_events ORDER BY id DESC LIMIT 1").fetchone()
        return row[0] if row else 0

    @staticmethod
    def _open_slip_id(conn):
        row = conn.execute("SELECT id FROM slips WHERE status = 'OPEN'").fetchone()
        return row[0] if row else None

    # --- camera ---

    def record_movement(self, object_id, event_type):
        """Record "IN" or "OUT" against the open slip, if any. Returns the new camera count."""
        with self._write() as conn:
            count = self._camera_count(conn) + {"IN": 1, "OUT": -1}[event_type]
            conn.execute(
                "INSERT INTO inventory_events (timestamp, object_id, event_type, count_after_event, slip_id) "
                "VALUES (?, ?, ?, ?, ?)", (_now(), object_id, event_type, count, self._open_slip_id(conn)))
        return count

    def get_current_count(self):
        with self._connect() as conn:
            return self._camera_count(conn)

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

    # --- book stock ---

    def get_stock(self):
        """{brand: bags} from counts, deliveries and sales."""
        with self._connect() as conn:
            return dict(conn.execute(
                "SELECT brand, SUM(change) FROM stock_entries GROUP BY brand ORDER BY brand").fetchall())

    def add_brand(self, brand, bags):
        """A brand already in the godown but not in the book yet. Not for deliveries."""
        brand, bags = brand.strip(), int(bags)
        if not brand or bags < 0:
            raise ValueError("Enter a brand name and the number of bags")
        with self._write() as conn:
            if conn.execute("SELECT 1 FROM stock_entries WHERE brand = ? COLLATE NOCASE", (brand,)).fetchone():
                raise ValueError(f"{brand} is already in the list")
            conn.execute("INSERT INTO stock_entries (timestamp, brand, kind, change) VALUES (?, ?, 'OPENING', ?)",
                         (_now(), brand, bags))
            conn.execute(
                "INSERT INTO inventory_events (timestamp, event_type, count_after_event) VALUES (?, 'ADJUST', ?)",
                (_now(), self._camera_count(conn) + bags))

    def set_counted_stock(self, counted):
        """
        Save a physical count of the whole godown: {brand: bags}.

        Resets the camera count to the same total. Returns {brand: difference}
        for the brands that did not match the book.
        """
        counted = {brand.strip(): int(n) for brand, n in counted.items() if brand.strip()}
        if any(n < 0 for n in counted.values()):
            raise ValueError("A count cannot be negative")
        with self._write() as conn:
            if self._open_slip_id(conn):
                raise ValueError("Finish the open loading before counting stock")
            book = dict(conn.execute("SELECT brand, SUM(change) FROM stock_entries GROUP BY brand").fetchall())
            missing = set(book) - set(counted)
            if missing:
                raise ValueError(f"Count every brand. Missing: {', '.join(sorted(missing))}")
            differences = {}
            for brand, n in counted.items():
                change = n - book.get(brand, 0)
                if change or brand not in book:
                    kind = "COUNT" if brand in book else "OPENING"
                    conn.execute("INSERT INTO stock_entries (timestamp, brand, kind, change) VALUES (?, ?, ?, ?)",
                                 (_now(), brand, kind, change))
                    if brand in book:
                        differences[brand] = change
            conn.execute(
                "INSERT INTO inventory_events (timestamp, event_type, count_after_event) VALUES (?, 'COUNT', ?)",
                (_now(), sum(counted.values())))
        return differences

    def set_brand_stock(self, brand, bags, reason, expected=None):
        """
        Correct one brand by hand. The camera count moves by the same amount, so
        a correction never hides bags that left without a bill.

        expected: the stock the user was looking at. Refuses if it has changed since.
        """
        bags = int(bags)
        if bags < 0:
            raise ValueError("Stock cannot be negative")
        if not reason.strip():
            raise ValueError("Choose or write a reason")
        with self._write() as conn:
            old = conn.execute("SELECT SUM(change) FROM stock_entries WHERE brand = ?", (brand,)).fetchone()[0]
            if old is None:
                raise ValueError(f"{brand} is not in the list")
            if expected is not None and old != expected:
                raise ValueError(f"{brand} changed to {old} while you were editing. Please check and try again.")
            if bags == old:
                return
            conn.execute(
                "INSERT INTO stock_entries (timestamp, brand, kind, change, note) VALUES (?, ?, 'EDIT', ?, ?)",
                (_now(), brand, bags - old, f"{old} to {bags}: {reason.strip()}"))
            conn.execute(
                "INSERT INTO inventory_events (timestamp, event_type, count_after_event) VALUES (?, 'ADJUST', ?)",
                (_now(), self._camera_count(conn) + bags - old))

    def get_corrections(self, limit=100):
        """Newest first: [(time, brand, change, note), ...] for hand edits and stock counts."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT timestamp, brand, change, COALESCE(note, 'Full stock count') FROM stock_entries "
                "WHERE kind IN ('EDIT', 'COUNT') ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    def get_live_total(self):
        """Bags in the shop right now: the book, minus bags that left but are not in the book yet."""
        slip = self.get_open_slip()
        moving = 0 if slip is None else slip["seen"] if slip["kind"] == "SALE" else -slip["seen"]
        return sum(self.get_stock().values()) - moving - self.get_unnamed_total()

    def get_day_summary(self, day=None):
        """[{brand, opening, came, sold, corrected, closing}, ...] for a YYYY-MM-DD day, today by default."""
        day = day or _now()[:10]
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT brand, SUM(CASE WHEN timestamp < :day THEN change ELSE 0 END), "
                "SUM(CASE WHEN timestamp >= :day AND kind = 'DELIVERY' THEN change ELSE 0 END), "
                "-SUM(CASE WHEN timestamp >= :day AND kind = 'SALE' THEN change ELSE 0 END), "
                "SUM(CASE WHEN timestamp >= :day AND kind NOT IN ('SALE', 'DELIVERY') THEN change ELSE 0 END), "
                "SUM(change) FROM stock_entries WHERE timestamp <= :day || ' 23:59:59' "
                "GROUP BY brand ORDER BY brand", {"day": day}).fetchall()
        return [dict(zip(("brand", "opening", "came", "sold", "corrected", "closing"), row)) for row in rows]

    def get_sold_by_day(self, last_day, days):
        """[{day, sold}, ...] oldest first, for the days up to and including last_day."""
        end = datetime.fromisoformat(last_day)
        wanted = [str((end - timedelta(days=n)).date()) for n in reversed(range(days))]
        with self._connect() as conn:
            sold = dict(conn.execute(
                "SELECT substr(timestamp, 1, 10), -SUM(change) FROM stock_entries "
                "WHERE kind = 'SALE' AND timestamp >= ? GROUP BY 1", (wanted[0],)).fetchall())
        return [{"day": day, "sold": sold.get(day, 0)} for day in wanted]

    # --- low stock ---

    def get_low_limits(self):
        with self._connect() as conn:
            return dict(conn.execute("SELECT brand, bags FROM low_limits").fetchall())

    def set_low_limits(self, limits):
        """{brand: bags}. 0 turns the alert off for that brand."""
        if any(int(n) < 0 for n in limits.values()):
            raise ValueError("A limit cannot be negative")
        with self._write() as conn:
            for brand, n in limits.items():
                conn.execute(
                    "INSERT INTO low_limits (brand, bags) VALUES (?, ?) ON CONFLICT(brand) DO UPDATE "
                    "SET alerted = CASE WHEN bags = excluded.bags THEN alerted ELSE 0 END, bags = excluded.bags",
                    (brand, int(n)))

    def get_low_stock(self):
        """[(brand, bags left, limit), ...] for brands at or below their limit."""
        limits = self.get_low_limits()
        return [(b, n, limits[b]) for b, n in self.get_stock().items() if limits.get(b) and n <= limits[b]]

    def take_new_low_stock(self):
        """Low brands not alerted yet. Each one is returned once, until it is restocked."""
        low = self.get_low_stock()
        with self._write() as conn:
            alerted = {b for b, in conn.execute("SELECT brand FROM low_limits WHERE alerted = 1").fetchall()}
            names = {b for b, _, _ in low}
            if names != alerted:
                conn.executemany("UPDATE low_limits SET alerted = ? WHERE brand = ?",
                                 [(int(b in names), b) for b in names ^ alerted])
        return [row for row in low if row[0] not in alerted]

    # --- settings ---

    def get_setting(self, key, default=None):
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key, value):
        with self._connect() as conn:
            conn.execute("INSERT INTO settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                         (key, value))

    # --- loads: what the camera saw, grouped ---

    # Bags seen with no slip open, since the last full count (which already includes them).
    _UNNAMED = ("event_type IN ('IN', 'OUT') AND slip_id IS NULL AND mistake = 0 "
                "AND id > (SELECT COALESCE(MAX(id), 0) FROM inventory_events WHERE event_type = 'COUNT')")

    def get_unnamed(self):
        """(out, in): bags the owner has not named yet."""
        with self._connect() as conn:
            rows = dict(conn.execute(f"SELECT event_type, COUNT(*) FROM inventory_events WHERE {self._UNNAMED} "
                                     "GROUP BY event_type").fetchall())
        return rows.get("OUT", 0), rows.get("IN", 0)

    def get_unnamed_total(self):
        out, came = self.get_unnamed()
        return out - came

    def get_loads(self, day=None, gap_minutes=5):
        """
        One entry per order or delivery on a day, newest first:
        {direction, status, party, lines, billed, start, end, times, back, ids}

        status: OPEN, DONE, CANCELLED (from a slip), UNNAMED, COUNTED (a stock count
        came after it) or MISTAKE. Without a slip, a pause longer than gap_minutes
        starts a new load. A slip opened one day and loaded the next is listed on
        both days, each time with all its bags.
        """
        day = day or _now()[:10]
        slips = ("SELECT id FROM slips WHERE opened_at LIKE :day UNION "
                 "SELECT slip_id FROM inventory_events WHERE timestamp LIKE :day AND slip_id IS NOT NULL")
        with self._connect() as conn:
            slip_ids = {row[0] for row in conn.execute(slips, {"day": day + "%"}).fetchall()}
            events = conn.execute(
                f"SELECT id, timestamp, event_type, slip_id, mistake, {self._UNNAMED} FROM inventory_events "
                f"WHERE event_type IN ('IN', 'OUT') AND (timestamp LIKE :day OR slip_id IN ({slips})) ORDER BY id",
                {"day": day + "%"}).fetchall()
        loads, by_slip, last = [], {}, {}
        for slip in self.get_slips(ids=slip_ids):
            load = {"direction": "OUT" if slip["kind"] == "SALE" else "IN", "status": slip["status"],
                    "party": slip["party"], "lines": slip["lines"], "billed": slip["billed"],
                    "start": slip["opened_at"], "end": slip["opened_at"], "times": [], "back": [], "ids": []}
            by_slip[slip["id"]] = load
            loads.append(load)
        gap = timedelta(minutes=gap_minutes)
        for event_id, time, direction, slip_id, mistake, unnamed in events:
            if slip_id in by_slip:
                load = by_slip[slip_id]
                if not load["times"] and not load["back"]:
                    load["start"] = time
                load["times" if direction == load["direction"] else "back"].append(time)
            else:
                status = "MISTAKE" if mistake else "UNNAMED" if unnamed else "COUNTED"
                load = last.get((direction, status))
                if load is None or datetime.fromisoformat(time) - datetime.fromisoformat(load["end"]) > gap:
                    load = {"direction": direction, "status": status, "party": None, "lines": {}, "billed": None,
                            "start": time, "end": time, "times": [], "back": [], "ids": []}
                    last[(direction, status)] = load
                    loads.append(load)
                load["times"].append(time)
            load["end"] = time
            load["ids"].append(event_id)
        return sorted(loads, key=lambda load: load["start"], reverse=True)

    def _claim_unnamed(self, conn, ids):
        """[(id, time, direction), ...] or an error if any was named meanwhile."""
        marks = ",".join("?" * len(ids))
        rows = conn.execute(f"SELECT id, timestamp, event_type FROM inventory_events "
                            f"WHERE id IN ({marks}) AND {self._UNNAMED} ORDER BY id", ids).fetchall()
        if not rows or len(rows) != len(ids):
            raise ValueError("This load was already handled")
        return rows

    def name_load(self, ids, party, lines):
        """The owner says who and which brands an unnamed load was. Moves the stock. Returns the slip id."""
        lines = {brand: int(n) for brand, n in lines.items() if n}
        if not lines or any(n < 0 for n in lines.values()):
            raise ValueError("Enter the number of bags for at least one brand")
        if not party.strip():
            raise ValueError("Enter a name")
        with self._write() as conn:
            rows = self._claim_unnamed(conn, ids)
            kind = "SALE" if rows[0][2] == "OUT" else "DELIVERY"
            start, end = rows[0][1], rows[-1][1]
            if kind == "SALE":
                stock = dict(conn.execute("SELECT brand, SUM(change) FROM stock_entries GROUP BY brand").fetchall())
                for brand, n in lines.items():
                    if n > stock.get(brand, 0):
                        raise ValueError(f"Only {stock.get(brand, 0)} bags of {brand} are in the stock list")
            slip_id = conn.execute(
                "INSERT INTO slips (kind, party, status, opened_at, closed_at) VALUES (?, ?, 'DONE', ?, ?)",
                (kind, party.strip(), start, end)).lastrowid
            sign = -1 if kind == "SALE" else 1
            for brand, n in lines.items():
                conn.execute("INSERT INTO slip_lines VALUES (?, ?, ?)", (slip_id, brand, n))
                # Dated when the bags moved, so naming it the next morning still counts for the right day.
                conn.execute(
                    "INSERT INTO stock_entries (timestamp, brand, kind, change, slip_id) VALUES (?, ?, ?, ?, ?)",
                    (end, brand, kind, sign * n, slip_id))
            conn.executemany("UPDATE inventory_events SET slip_id = ? WHERE id = ?", [(slip_id, i) for i in ids])
        return slip_id

    def dismiss_load(self, ids):
        """The camera was wrong. Keeps the events in the log, but takes them out of the count."""
        with self._write() as conn:
            rows = self._claim_unnamed(conn, ids)
            out = sum(1 if direction == "OUT" else -1 for _, _, direction in rows)
            conn.executemany("UPDATE inventory_events SET mistake = 1 WHERE id = ?", [(i,) for i in ids])
            conn.execute(
                "INSERT INTO inventory_events (timestamp, event_type, count_after_event) VALUES (?, 'ADJUST', ?)",
                (_now(), self._camera_count(conn) + out))

    def get_unexplained(self):
        """
        Bags the camera saw leave that no finished slip accounts for.

        Positive: more left than was billed. Bags on the open slip are not
        counted until it is finished.
        """
        slip = self.get_open_slip()
        in_progress = 0
        if slip:
            in_progress = slip["seen"] if slip["kind"] == "SALE" else -slip["seen"]
        return sum(self.get_stock().values()) - (self.get_current_count() + in_progress)

    # --- slips ---

    def open_slip(self, kind, party, lines):
        """lines: {brand: quantity}. Returns the slip id."""
        lines = {brand: int(n) for brand, n in lines.items() if n}
        if not lines or any(n < 0 for n in lines.values()):
            raise ValueError("Enter the number of bags for at least one brand")
        if not party.strip():
            raise ValueError("Enter a name")
        with self._write() as conn:
            if self._open_slip_id(conn):
                raise ValueError("Another loading is still open")
            slip_id = conn.execute("INSERT INTO slips (kind, party, opened_at) VALUES (?, ?, ?)",
                                   (kind, party.strip(), _now())).lastrowid
            conn.executemany("INSERT INTO slip_lines VALUES (?, ?, ?)",
                             [(slip_id, brand, n) for brand, n in lines.items()])
        return slip_id

    def finish_slip(self, slip_id):
        """Move the billed bags in the book. The camera difference stays visible on the slip."""
        with self._write() as conn:
            row = conn.execute("SELECT kind FROM slips WHERE id = ? AND status = 'OPEN'", (slip_id,)).fetchone()
            if row is None:
                raise ValueError("This loading is already closed")
            sign = -1 if row[0] == "SALE" else 1
            for brand, n in conn.execute(
                    "SELECT brand, quantity FROM slip_lines WHERE slip_id = ?", (slip_id,)).fetchall():
                conn.execute(
                    "INSERT INTO stock_entries (timestamp, brand, kind, change, slip_id) VALUES (?, ?, ?, ?, ?)",
                    (_now(), brand, row[0], sign * n, slip_id))
            conn.execute("UPDATE slips SET status = 'DONE', closed_at = ? WHERE id = ?", (_now(), slip_id))

    def cancel_slip(self, slip_id):
        """Nothing was billed, so any bags already seen go back to being an unnamed load."""
        with self._write() as conn:
            changed = conn.execute(
                "UPDATE slips SET status = 'CANCELLED', closed_at = ? WHERE id = ? AND status = 'OPEN'",
                (_now(), slip_id)).rowcount
            if changed:
                conn.execute("UPDATE inventory_events SET slip_id = NULL WHERE slip_id = ?", (slip_id,))

    def get_slips(self, status=None, ids=None, limit=-1):
        """Newest first: [{id, kind, party, status, opened_at, lines, billed, seen}, ...]"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, kind, party, status, opened_at FROM slips "
                "WHERE status LIKE ? ORDER BY id DESC LIMIT ?", (status or "%", limit)).fetchall()
            if ids is not None:
                rows = [row for row in rows if row[0] in ids]
            slips = []
            for slip_id, kind, party, state, opened_at in rows:
                lines = dict(conn.execute(
                    "SELECT brand, quantity FROM slip_lines WHERE slip_id = ?", (slip_id,)).fetchall())
                seen = dict(conn.execute(
                    "SELECT event_type, COUNT(*) FROM inventory_events WHERE slip_id = ? GROUP BY event_type",
                    (slip_id,)).fetchall())
                net_out = seen.get("OUT", 0) - seen.get("IN", 0)  # a bag carried back cancels out
                slips.append({
                    "id": slip_id, "kind": kind, "party": party, "status": state, "opened_at": opened_at,
                    "lines": lines, "billed": sum(lines.values()),
                    "seen": net_out if kind == "SALE" else -net_out})
        return slips

    def get_open_slip(self):
        slips = self.get_slips(status="OPEN")
        return slips[0] if slips else None
