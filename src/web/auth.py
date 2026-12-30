import hashlib
import hmac
import json
import secrets
import threading
import time

SESSION_DAYS = 180
MIN_PASSWORD = 10
MAX_TRIES, TRY_WINDOW = 5, 15 * 60


def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)


class Auth:
    """
    One owner, one email and password.

    The password is stored only as a salted scrypt hash, and sessions only as
    hashes, so a copy of the database does not let anyone sign in.
    """

    def __init__(self, db):
        self.db = db
        self._failed = {}  # client -> times of recent wrong passwords
        self._lock = threading.Lock()  # one check at a time, which also slows guessing

    @property
    def ready(self):
        return self.db.get_setting("login") is not None

    def set_login(self, email, password):
        """Also signs out every device."""
        email = email.strip().lower()
        if "@" not in email[1:-1]:
            raise ValueError("Enter a valid email")
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"Use at least {MIN_PASSWORD} characters for the password")
        salt = secrets.token_bytes(16)
        self.db.set_setting("login", json.dumps(
            {"email": email, "salt": salt.hex(), "hash": _hash(password, salt).hex()}))
        self.db.set_setting("sessions", "{}")

    def login(self, email, password, client):
        """Returns a session token, or None. Raises PermissionError after too many tries."""
        with self._lock:
            now = time.time()
            self._failed = {c: recent for c, times in self._failed.items()
                            if (recent := [t for t in times if now - t < TRY_WINDOW])}
            if len(self._failed.get(client, [])) >= MAX_TRIES:
                raise PermissionError("Too many wrong tries. Wait 15 minutes and try again.")
            saved = json.loads(self.db.get_setting("login") or "null")
            if saved is None:
                return None
            password_ok = hmac.compare_digest(_hash(password, bytes.fromhex(saved["salt"])).hex(), saved["hash"])
            email_ok = hmac.compare_digest(email.strip().lower().encode(), saved["email"].encode())
            if not (password_ok and email_ok):
                self._failed.setdefault(client, []).append(now)
                return None
            self._failed.pop(client, None)
            token = secrets.token_urlsafe(32)
            sessions = {k: end for k, end in self._sessions().items() if end > now}
            sessions[self._key(token)] = now + SESSION_DAYS * 86400
            self.db.set_setting("sessions", json.dumps(sessions))
            return token

    def check(self, token):
        return bool(token) and self._sessions().get(self._key(token), 0) > time.time()

    def logout(self, token):
        with self._lock:
            sessions = self._sessions()
            sessions.pop(self._key(token or ""), None)
            self.db.set_setting("sessions", json.dumps(sessions))

    def _sessions(self):
        return json.loads(self.db.get_setting("sessions", "{}"))

    @staticmethod
    def _key(token):
        return hashlib.sha256(token.encode()).hexdigest()
