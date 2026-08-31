"""
n8n webhook notifications.

POSTs the alert snapshot + metadata to a configured n8n Webhook URL when a
fighting or phone-use alert fires (see config.WEBHOOK_ALERT_BEHAVIORS). n8n
owns everything downstream (e.g. a Telegram node) — this module's only job
is the one-way push, so no app changes are needed if the n8n workflow
changes later.

Fully optional — if N8N_WEBHOOK_URL isn't set in .env, calls are silently
skipped (logged once, not on every alert). The actual HTTP request runs in
a background thread so a slow/unreachable n8n instance never stalls the
detection loop that calls notify_alert().
"""

import logging
import threading
from datetime import datetime

import requests

import config

logger = logging.getLogger("smart_classroom.webhook")

_TIMEOUT_SECONDS = 10
_warned_unconfigured = False


def notify_alert(behavior: str, student_label: str, jpeg_bytes: bytes) -> None:
    """Fire-and-forget: POST the alert to the n8n webhook in a background thread."""
    global _warned_unconfigured
    if not config.N8N_WEBHOOK_URL:
        if not _warned_unconfigured:
            _warned_unconfigured = True
            logger.warning(
                "N8N_WEBHOOK_URL not set in .env — webhook alerts are disabled."
            )
        return
    threading.Thread(
        target=_send, args=(behavior, student_label, jpeg_bytes), daemon=True,
    ).start()


def _send(behavior: str, student_label: str, jpeg_bytes: bytes) -> None:
    payload = {
        "behavior": behavior,
        "student":  student_label,
        "time":     datetime.now().strftime("%H:%M:%S"),
    }
    try:
        resp = requests.post(
            config.N8N_WEBHOOK_URL,
            data=payload,
            files={"snapshot": ("alert.jpg", jpeg_bytes, "image/jpeg")},
            timeout=_TIMEOUT_SECONDS,
        )
        if not resp.ok:
            logger.error("n8n webhook POST failed (%s): %s", resp.status_code, resp.text[:200])
    except requests.RequestException:
        logger.exception("n8n webhook POST failed")
