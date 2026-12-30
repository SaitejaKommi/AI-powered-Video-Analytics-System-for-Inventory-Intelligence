"""
Choose the email and password for the dashboard, or change them.

    python scripts/set_login.py

Changing them signs out every phone and laptop.
"""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config
from src.utils.database import InventoryDatabase
from src.web.auth import MIN_PASSWORD, Auth


def main():
    auth = Auth(InventoryDatabase(load_config()["database"]["path"]))
    if auth.ready and "--if-missing" in sys.argv:
        return
    print("\nChoose the login for the dashboard.")
    while True:
        email = input("Email: ")
        password = getpass.getpass(f"Password (at least {MIN_PASSWORD} characters, nothing shows while you type): ")
        if password != getpass.getpass("Same password again: "):
            print("The two passwords are different. Try again.\n")
            continue
        try:
            auth.set_login(email, password)
        except ValueError as e:
            print(f"{e}. Try again.\n")
            continue
        print("Saved.")
        return


if __name__ == "__main__":
    main()
