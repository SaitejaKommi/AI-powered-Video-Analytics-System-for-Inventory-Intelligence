"""
Test the camera from .env and save a frame with a grid for placing the counting line.

    python scripts/check_camera.py

If the configured address fails and DVR_HOST is set, other URL formats seen on
CP Plus devices are tried too.
"""
import os
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from src.utils.config import load_config
from src.utils.video import mask_credentials, open_capture


def candidates(configured, env=os.environ):
    urls = [configured]
    if env.get("DVR_HOST") and not env.get("CAMERA_URL"):
        login = f"{quote(env.get('DVR_USER') or 'admin', safe='')}:{quote(env.get('DVR_PASSWORD') or '', safe='')}"
        host, ch = env["DVR_HOST"], env.get("DVR_CHANNEL") or 1
        urls += [
            f"rtsp://{login}@{host}:554/cam/realmonitor?channel={ch}&subtype=0",
            f"rtsp://{login}@{host}:554/live/av0",
            f"rtsp://{login}@{host}:5543/live/channel{ch}",
        ]
    return list(dict.fromkeys(urls))


def grab(source):
    cap = open_capture(source, timeout_ms=8000)
    frame = None
    for _ in range(15):  # the first few frames of a stream are often grey
        ok, latest = cap.read()
        if not ok:
            break
        frame = latest
    cap.release()
    return frame


def draw_grid(frame):
    h, w = frame.shape[:2]
    for i in range(1, 10):
        x, y = w * i // 10, h * i // 10
        cv2.line(frame, (x, 0), (x, h), (0, 255, 255), 1)
        cv2.line(frame, (0, y), (w, y), (0, 255, 255), 1)
        cv2.putText(frame, f"{i / 10}", (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{i / 10}", (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return frame


def main():
    for source in candidates(load_config()["video"]["source"]):
        print(f"Trying {mask_credentials(source)} ...")
        frame = grab(source)
        if frame is not None:
            print(f"  Works: {frame.shape[1]}x{frame.shape[0]}")
            cv2.imwrite("camera_check.jpg", draw_grid(frame))
            print("  Saved camera_check.jpg. Read the line position off the grid for config.yaml.")
            return 0
        print("  No video")
    print("\nNothing worked. Check that this computer is on the same network as the DVR, that RTSP is "
          "enabled in the DVR's network settings, and that DVR_USER/DVR_PASSWORD are the DVR's own login.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
