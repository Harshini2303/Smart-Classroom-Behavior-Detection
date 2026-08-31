"""
Rolling detection counter — noise filter for external automation alerts.

An event_type (fighting/phone_usage) only counts as "confirmed" once it's
been observed config.EVENT_ALERT_THRESHOLD times within config.
EVENT_ALERT_WINDOW_SECONDS (see register_detection()) — this filters out
one-off misdetections, since a single noisy frame no longer triggers
anything downstream. After firing, the event_type enters a
config.EVENT_ALERT_COOLDOWN_SECONDS cooldown during which further
detections are ignored entirely — otherwise a single ongoing incident
(the person keeps fighting/using their phone) would refire again within
a second or two of the last alert, since the counter would just refill
from zero and hit the threshold again almost immediately.

This module only tracks the counter; it doesn't send anything anywhere.
The caller (detection/engine.py) decides what to do once register_
detection() returns True — currently that's sending a Telegram alert (see
utils/telegram_notify.py).
"""

import threading
import time

import config


class _Counter:
    __slots__ = ("count", "window_start", "last_seen", "cooldown_until")

    def __init__(self):
        self.count = 0
        self.window_start = 0.0
        self.last_seen = 0.0
        self.cooldown_until = 0.0


_lock = threading.Lock()
_counters: dict[str, _Counter] = {}


def register_detection(event_type: str) -> bool:
    """Call once per processed frame where `event_type` was observed.

    Returns True exactly on the call that reaches
    config.EVENT_ALERT_THRESHOLD detections within config.
    EVENT_ALERT_WINDOW_SECONDS — the signal that this event is confirmed,
    not a one-off misdetection. The counter resets whenever the window
    elapses without reaching the threshold, and whenever detections have
    been silent for config.EVENT_ALERT_GAP_SECONDS (the behavior is
    considered to have ended). After firing, detections for this
    event_type are ignored for config.EVENT_ALERT_COOLDOWN_SECONDS so a
    single sustained incident doesn't trigger repeat alerts.
    """
    now = time.time()
    with _lock:
        c = _counters.setdefault(event_type, _Counter())

        if now < c.cooldown_until:
            return False

        gap_expired    = c.count > 0 and (now - c.last_seen) > config.EVENT_ALERT_GAP_SECONDS
        window_expired = c.count > 0 and (now - c.window_start) > config.EVENT_ALERT_WINDOW_SECONDS
        if gap_expired or window_expired:
            c.count = 0

        if c.count == 0:
            c.window_start = now

        c.count += 1
        c.last_seen = now

        if c.count >= config.EVENT_ALERT_THRESHOLD:
            c.count = 0
            c.cooldown_until = now + config.EVENT_ALERT_COOLDOWN_SECONDS
            return True
        return False
