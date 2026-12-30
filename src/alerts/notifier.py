import os
import smtplib
import threading
from datetime import datetime
from email.message import EmailMessage

from src.utils.logger import logger


class AlertManager:
    """Emails alerts from a background thread. Does nothing without EMAIL_* in .env."""

    def __init__(self):
        self.sender = os.getenv("EMAIL_SENDER")
        self.password = os.getenv("EMAIL_PASSWORD")
        self.receiver = os.getenv("EMAIL_RECEIVER")
        self.enabled = bool(self.sender and self.password and self.receiver)
        if not self.enabled:
            logger.warning("Email alerts are off: EMAIL_* is not set in .env")

    def notify(self, alert_type, object_id, detail):
        if self.enabled:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            threading.Thread(
                target=self._send, args=(timestamp, alert_type, object_id, detail), daemon=True).start()

    def _send(self, timestamp, alert_type, object_id, detail):
        msg = EmailMessage()
        titles = {"DAY_TOTAL": "Today's total sale", "LOW_STOCK": "Stock is low"}
        msg["Subject"] = titles.get(alert_type, f"Shop camera alert: {alert_type}")
        msg["From"] = self.sender
        msg["To"] = self.receiver
        msg.set_content(f"{timestamp}\n{detail}\n\nCheck the dashboard.")
        try:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as smtp:
                smtp.login(self.sender, self.password)
                smtp.send_message(msg)
            logger.info(f"Alert email sent: {alert_type}")
        except Exception as e:
            logger.error(f"Alert email failed: {e}")
