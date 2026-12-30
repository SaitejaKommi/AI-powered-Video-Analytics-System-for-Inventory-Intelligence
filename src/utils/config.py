import os
from datetime import time
from pathlib import Path
from urllib.parse import quote

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DIRECTIONS = ("left", "right", "up", "down")


class ConfigError(ValueError):
    pass


def resolve_path(path):
    """Paths in config.yaml are relative to the repo, not to where you launched from."""
    path = Path(path)
    return str(path if path.is_absolute() else ROOT / path)


def parse_hours(hours):
    """["08:00", "20:00"] -> (time, time)"""
    if hours is None:
        return None
    opening, closing = (time.fromisoformat(h) for h in hours)
    return opening, closing


def camera_source(default, env=os.environ):
    """CAMERA_URL wins, then DVR_* (CP Plus URL format), then video.source."""
    if env.get("CAMERA_URL"):
        return env["CAMERA_URL"]
    if env.get("DVR_HOST"):
        # Passwords often contain @ or #, which break a URL unless escaped.
        user = quote(env.get("DVR_USER") or "admin", safe="")
        password = quote(env.get("DVR_PASSWORD") or "", safe="")
        return (
            f"rtsp://{user}:{password}@{env['DVR_HOST']}:{env.get('DVR_PORT') or 554}"
            f"/cam/realmonitor?channel={env.get('DVR_CHANNEL') or 1}"
            f"&subtype={env.get('DVR_SUBTYPE') or 0}"
        )
    if isinstance(default, str):
        if default.isdigit():
            return int(default)
        if "://" not in default:
            return resolve_path(default)
    return default


def line_errors(line, direction):
    """Problems with a counting line [x1, y1, x2, y2] in fractions of the picture."""
    errors = []
    line_ok = (
        isinstance(line, list) and len(line) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 for v in line)
        and max(abs(line[0] - line[2]), abs(line[1] - line[3])) >= 0.05
    )
    if not line_ok:
        errors.append("The line is too short or outside the picture. Use [x1, y1, x2, y2] from 0.0 to 1.0")
    if direction not in DIRECTIONS:
        errors.append(f"in_direction must be one of {', '.join(DIRECTIONS)}")
    elif line_ok:
        travels_along_line = line[0] == line[2] if direction in ("up", "down") else line[1] == line[3]
        if travels_along_line:
            errors.append(f"in_direction '{direction}' runs along the line, so nothing would ever cross it")
    return errors


def validate(cfg):
    errors = []
    if not isinstance(cfg, dict):
        return ["config.yaml is empty or not a mapping"]

    def number(section, key, low, high=None, kind=(int, float)):
        value = (cfg.get(section) or {}).get(key)
        ok = isinstance(value, kind) and not isinstance(value, bool)
        if not ok or value < low or (high is not None and value > high):
            limit = f"between {low} and {high}" if high is not None else f">= {low}"
            errors.append(f"{section}.{key} must be a number {limit} (got {value!r})")

    for section, key in (("model", "path"), ("counting", "target_class"), ("database", "path")):
        value = (cfg.get(section) or {}).get(key)
        if not isinstance(value, str) or not value:
            errors.append(f"{section}.{key} must be a non-empty string")

    number("model", "img_size", 32, kind=int)
    for key in ("new_track_thresh", "high_thresh", "low_thresh", "match_thresh"):
        number("tracking", key, 0, 1)
    number("tracking", "track_buffer", 1, kind=int)
    number("counting", "order_gap_minutes", 0.5)
    number("alerts", "cooldown_seconds", 0)
    number("alerts", "vanish_after_seconds", 0)
    number("alerts", "camera_offline_seconds", 0)

    crossing = cfg.get("line_crossing") or {}
    errors += [f"line_crossing: {e}" for e in line_errors(crossing.get("line"), crossing.get("in_direction"))]

    try:
        parse_hours((cfg.get("alerts") or {}).get("business_hours"))
    except (TypeError, ValueError):
        errors.append('alerts.business_hours must be null or ["HH:MM", "HH:MM"], with quotes')
    return errors


def load_config(path="configs/config.yaml"):
    load_dotenv(ROOT / ".env")
    with open(resolve_path(path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    errors = validate(cfg)
    if errors:
        raise ConfigError("\n".join(errors))
    cfg["model"]["path"] = resolve_path(cfg["model"]["path"])
    cfg["database"]["path"] = resolve_path(cfg["database"]["path"])
    cfg.setdefault("video", {})
    cfg["video"]["source"] = camera_source(cfg["video"].get("source", 0))
    return cfg
