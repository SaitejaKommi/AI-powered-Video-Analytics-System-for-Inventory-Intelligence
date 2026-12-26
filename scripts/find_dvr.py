"""
Look for a DVR on the network this computer is connected to.

    python scripts/find_dvr.py

Run it only on the shop's own Wi-Fi or LAN: it tries to connect to every
address on the local network (x.x.x.1 to x.x.x.254).
"""
import socket
import sys
from concurrent.futures import ThreadPoolExecutor

PORTS = {554: "video (RTSP)", 37777: "CP Plus / Dahua recorder"}


def local_ip():
    # Connecting a UDP socket sends nothing, it only picks the outgoing address.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]


def is_open(host, port, timeout=1.0):
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


def scan(hosts):
    """{host: [open ports]} for hosts with at least one of PORTS open."""
    targets = [(h, p) for h in hosts for p in PORTS]
    with ThreadPoolExecutor(64) as pool:
        results = list(pool.map(lambda t: is_open(*t), targets))
    found = {}
    for (host, port), ok in zip(targets, results):
        if ok:
            found.setdefault(host, []).append(port)
    return found


def main():
    try:
        me = local_ip()
    except OSError:
        print("This computer is not connected to a network.")
        return 1
    prefix = me.rsplit(".", 1)[0]
    print(f"This computer is {me}. This will check {prefix}.1 to {prefix}.254.")
    if input("Are you on the SHOP network? Type yes to continue: ").strip().lower() != "yes":
        return 1
    found = scan(f"{prefix}.{i}" for i in range(1, 255))
    for host, ports in found.items():
        print(f"  {host}  " + ", ".join(PORTS[p] for p in ports))
    if not found:
        print("No DVR found. Check that the DVR's network cable is plugged into this same router.")
        return 1
    print("\nPut the DVR's address in .env as DVR_HOST. If several are listed, prefer the one marked CP Plus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
