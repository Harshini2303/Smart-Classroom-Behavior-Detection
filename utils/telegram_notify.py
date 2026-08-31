"""
Direct Telegram Bot API alerts.

Fires only once utils.alert_counter.register_detection() confirms a
"fighting" or "phone_usage" event (the same event_type observed
config.EVENT_ALERT_THRESHOLD times within config.EVENT_ALERT_WINDOW_
SECONDS — filters out one-off misdetections). The confirmed frame is then
sent to Telegram via the Bot API's sendPhoto endpoint as a photo + caption.

Fully optional — if TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID aren't set in
.env, send_alert() silently skips (logged once, not on every alert). The
HTTP call runs in a background thread and every failure is caught and
logged, so a slow/unreachable Telegram API can never crash or stall the
detection loop.
"""

import logging
import threading
from datetime import datetime

import requests

import config

logger = logging.getLogger("smart_classroom.telegram")

_TIMEOUT_SECONDS = 10
_warned_unconfigured = False


def send_alert(event_type: str, confidence: float, jpeg_bytes: bytes) -> None:
    """Fire-and-forget: send the confirmed-alert photo to Telegram in a
    background thread."""
    global _warned_unconfigured
    if not (config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID):
        if not _warned_unconfigured:
            _warned_unconfigured = True
            logger.warning(
                "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set in .env — "
                "Telegram alerts are disabled."
            )
        return
    threading.Thread(
        target=_send, args=(event_type, confidence, jpeg_bytes), daemon=True,
    ).start()


def _send(event_type: str, confidence: float, jpeg_bytes: bytes) -> None:
    label = event_type.replace("_", " ").title()
    now   = datetime.now()
    caption = (
        f"🚨 Incident Detected: {label}\n"
        f"Date: {now.strftime('%Y-%m-%d')}\n"
        f"Time: {now.strftime('%H:%M:%S')}"
    )

    url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendPhoto"
    try:
        resp = requests.post(
            url,
            data={"chat_id": config.TELEGRAM_CHAT_ID, "caption": caption},
            files={"photo": ("alert.jpg", jpeg_bytes, "image/jpeg")},
            timeout=_TIMEOUT_SECONDS,
        )
        if not resp.ok:
            logger.error("Telegram sendPhoto failed (%s): %s", resp.status_code, resp.text[:200])
    except requests.RequestException:
        logger.exception("Telegram sendPhoto request failed")
