"""
Activepieces webhook alerts.

POSTs a JSON payload to a configured Activepieces webhook once
utils.alert_counter.register_detection() confirms a "fighting" or
"phone_usage" event (the same behavior seen config.EVENT_ALERT_THRESHOLD
times within config.EVENT_ALERT_WINDOW_SECONDS — filters out one-off
misdetections). This module only fires the webhook; everything downstream
(e.g. a Telegram step) lives in the Activepieces flow itself.

Payload: {event_type, timestamp, confidence, snapshot} where `snapshot`
is the triggering frame as a base64-encoded JPEG data URI
("data:image/jpeg;base64,...") — it's the exact frame that tripped the
detection threshold, not a stale or blank one, since the caller encodes
it at the moment register_detection() returns True.

Fully optional — if ACTIVEPIECES_WEBHOOK_URL isn't set in .env, calls are
silently skipped (logged once, not on every alert). The HTTP call runs in
a background thread and every failure is caught and logged, so a slow or
unreachable webhook can never crash or stall the detection loop.
"""

import base64
import logging
import threading
from datetime import datetime, timezone

import requests

import config

logger = logging.getLogger("smart_classroom.activepieces")

_TIMEOUT_SECONDS = 10
_warned_unconfigured = False


def notify_event(event_type: str, confidence: float, jpeg_bytes: bytes) -> None:
    """Fire-and-forget: POST the confirmed event to the Activepieces
    webhook in a background thread."""
    global _warned_unconfigured
    if not config.ACTIVEPIECES_WEBHOOK_URL:
        if not _warned_unconfigured:
            _warned_unconfigured = True
            logger.warning(
                "ACTIVEPIECES_WEBHOOK_URL not set in .env — Activepieces "
                "alerts are disabled."
            )
        return
    threading.Thread(
        target=_send, args=(event_type, confidence, jpeg_bytes), daemon=True,
    ).start()


def _send(event_type: str, confidence: float, jpeg_bytes: bytes) -> None:
    payload = {
        "event_type": event_type,
        "timestamp":  datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "confidence": round(float(confidence), 3),
        "snapshot":   "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii"),
    }
    try:
        resp = requests.post(config.ACTIVEPIECES_WEBHOOK_URL, json=payload, timeout=_TIMEOUT_SECONDS)
        if not resp.ok:
            logger.error("Activepieces webhook failed (%s): %s", resp.status_code, resp.text[:200])
    except requests.RequestException:
        logger.exception("Activepieces webhook request failed")
