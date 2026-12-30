import socket
import sys
import threading
import webbrowser

import uvicorn

from src.pipeline import Pipeline
from src.utils.config import ConfigError, load_config
from src.web.server import create_app

HOST, PORT = "127.0.0.1", 8501  # this computer only; see "On his phone" in Readme.md


def main():
    url = f"http://localhost:{PORT}"
    # Claim the port before starting the camera, so a second start cannot count every bag twice.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sys.platform != "win32":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((HOST, PORT))
    except OSError:
        print(f"Already running. Opening {url}")
        webbrowser.open(url)
        return

    try:
        app = create_app(Pipeline(load_config()))
    except (ConfigError, OSError) as e:
        sys.exit(f"Problem in configs/config.yaml:\n{e}")
    print(f"Dashboard: {url}\nKeep this window open. Closing it stops the counting.")
    if "--no-browser" not in sys.argv:
        threading.Timer(2, webbrowser.open, [url]).start()
    try:
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[sock])
    except KeyboardInterrupt:  # Ctrl+C, after the camera has been stopped cleanly
        print("Stopped.")


if __name__ == "__main__":
    main()
