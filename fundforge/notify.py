"""Alerts to your phone via a Telegram bot (free). Falls back to the log file.

Setup: message @BotFather on Telegram -> /newbot -> copy the token into .env as
TELEGRAM_BOT_TOKEN. Send your bot any message, then open
https://api.telegram.org/bot<TOKEN>/getUpdates to find your chat id -> TELEGRAM_CHAT_ID.
"""
from __future__ import annotations

import logging
import os
import smtplib
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import requests

log = logging.getLogger(__name__)


class Notifier:
    def __init__(self, enabled: bool = True, min_interval_s: float = 2.0):
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN")
        self.chat = os.environ.get("TELEGRAM_CHAT_ID")
        self.enabled = enabled and bool(self.token and self.chat)
        self.min_interval = min_interval_s
        self._last = 0.0
        self._recent: dict[str, float] = {}

    def send(self, text: str, dedupe_minutes: float = 0) -> None:
        log.info("ALERT: %s", text.replace("\n", " | "))
        if dedupe_minutes:
            key = text[:80]
            if time.time() - self._recent.get(key, 0) < dedupe_minutes * 60:
                return
            self._recent[key] = time.time()
        if not self.enabled:
            return
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        try:
            requests.post(f"https://api.telegram.org/bot{self.token}/sendMessage",
                          json={"chat_id": self.chat, "text": text[:4000]}, timeout=15)
        except Exception as e:
            log.warning("telegram send failed: %s", e)
        self._last = time.time()


class Emailer:
    """Daily report by email when you host FundForge yourself.
    Gmail: turn on 2-step verification, create an App Password, then in .env set
    SMTP_HOST=smtp.gmail.com SMTP_PORT=587 SMTP_USER=you@gmail.com SMTP_PASSWORD=<app password>
    REPORT_EMAIL_TO=you@gmail.com"""

    def __init__(self):
        self.host = os.environ.get("SMTP_HOST")
        self.port = int(os.environ.get("SMTP_PORT", "587"))
        self.user = os.environ.get("SMTP_USER")
        self.password = os.environ.get("SMTP_PASSWORD")
        self.to = os.environ.get("REPORT_EMAIL_TO")
        self.enabled = all([self.host, self.user, self.password, self.to])

    def send(self, subject: str, html_body: str, text_body: str = "") -> bool:
        if not self.enabled:
            return False
        msg = MIMEMultipart("alternative")
        msg["Subject"], msg["From"], msg["To"] = subject, self.user, self.to
        msg.attach(MIMEText(text_body or subject, "plain", "utf-8"))
        msg.attach(MIMEText(html_body, "html", "utf-8"))
        try:
            with smtplib.SMTP(self.host, self.port, timeout=30) as s:
                s.starttls()
                s.login(self.user, self.password)
                s.send_message(msg)
            return True
        except Exception as e:
            log.warning("email send failed: %s", e)
            return False
