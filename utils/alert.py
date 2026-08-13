"""
Alert sound helper.
Falls back to a terminal bell on non-Windows platforms.
"""

import logging
import sys
import time

logger = logging.getLogger(__name__)

try:
    import winsound
except ImportError:  # POSIX / macOS
    winsound = None

_last_alert_time: float = 0.0
COOLDOWN_SECONDS = 3.0


def trigger_alert() -> None:
    """Fire a short audible cue, rate-limited to one every `COOLDOWN_SECONDS`."""
    global _last_alert_time
    now = time.time()
    if now - _last_alert_time < COOLDOWN_SECONDS:
        return
    _last_alert_time = now

    if winsound is not None:
        try:
            winsound.Beep(1000, 300)
            return
        except Exception:
            pass

    # POSIX fallback: bell + log
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except Exception:
        pass
    logger.info("🔔 Alert triggered")
