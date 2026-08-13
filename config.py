"""
Smart Classroom Monitor — Configuration
=======================================
Centralised, environment-driven configuration for the entire system.
All values can be overridden via environment variables or a local .env file.

Categories:
    • Camera & detection thresholds
    • Alert behaviour triggers and cooldowns
    • Telegram notification credentials
    • Logging
"""

import os
import logging
import sys
from logging.handlers import RotatingFileHandler

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; set env vars manually or in .env


# ── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_FILE  = os.getenv("LOG_FILE", "smart_classroom.log")

_logger_initialised = False


def setup_logging() -> None:
    """Initialise the root logger with a polished format and optional file sink."""
    global _logger_initialised
    if _logger_initialised:
        return

    level = getattr(logging, LOG_LEVEL, logging.INFO)
    fmt   = "%(asctime)s [%(levelname)-7s] %(name)-22s │ %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    root = logging.getLogger()
    root.setLevel(level)

    # Replace any existing handlers (Flask adds its own in debug mode)
    for h in list(root.handlers):
        root.removeHandler(h)

    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    stdout = logging.StreamHandler(sys.stdout)
    stdout.setFormatter(formatter)
    root.addHandler(stdout)

    try:
        fileh = RotatingFileHandler(LOG_FILE, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fileh.setFormatter(formatter)
        root.addHandler(fileh)
    except Exception:
        # If the log file can't be written, just keep stdout logging
        pass

    # Quiet down noisy libraries
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("mediapipe").setLevel(logging.WARNING)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    _logger_initialised = True


setup_logging()
logger = logging.getLogger("smart_classroom")


# ── Camera ───────────────────────────────────────────────────────────────────
CAMERA_INDEX         = int(os.getenv("CAMERA_INDEX", 0))
FRAME_WIDTH          = int(os.getenv("FRAME_WIDTH", 640))
FRAME_HEIGHT         = int(os.getenv("FRAME_HEIGHT", 480))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.40))

# ── Detection ────────────────────────────────────────────────────────────────
# Behaviors that should produce an in-app alert + a CSV log row
ALERT_BEHAVIORS = {"using_phone", "distracted", "sleeping", "fighting"}

# How long between repeat alert entries for the same (student, behavior) pair.
ALERT_LOG_COOLDOWN_SECONDS = int(os.getenv("ALERT_LOG_COOLDOWN_SECONDS", 5))

# Skip a tracked person whose bounding box is shorter than this — typically
# an on-screen photo of a person, not a real student in the room.
MIN_PERSON_BOX_HEIGHT = int(os.getenv("MIN_PERSON_BOX_HEIGHT", 80))

# Per-class confidence floor, overriding the general CONFIDENCE_THRESHOLD.
# Phones are small/easily angled/partially occluded by the hand — YOLO's
# confidence on a genuine detection is often only 0.35-0.5, so a threshold
# at or above the general "person" bar was silently dropping real phone-use
# frames. Kept low and left to BEHAVIOR_SMOOTHING_FRAMES below to filter
# out the resulting noise. Laptops are larger/easier, so stay stricter.
OBJECT_CONF_OVERRIDES = {
    "cell phone": float(os.getenv("PHONE_CONF_THRESHOLD", 0.35)),
    "laptop":     float(os.getenv("LAPTOP_CONF_THRESHOLD", 0.55)),
}

# Max pixel distance (on a FRAME_WIDTH x FRAME_HEIGHT frame) between a
# detected phone/laptop and a tracked person's body-box centre for the two
# to be linked. A held phone can sit well outside a tight radius — a hand
# extended to the side, or a seated student viewed at an angle.
OBJECT_ASSOC_MAX_DIST = int(os.getenv("OBJECT_ASSOC_MAX_DIST", 260))

# The wrist-near-ear pose ("on a call") is trusted as "using_phone" via
# EITHER of two paths:
#   1. Fast path — the object detector also saw an actual cell phone for
#      that student within this many seconds.
#   2. Sustained path — see PHONE_TO_EAR_SUSTAIN_FRAMES below.
# The object detector frequently never sees the phone at all in this pose
# (occluded by hand/head), so path 1 alone under-detects real calls —
# path 2 exists specifically to catch those.
PHONE_CORROBORATION_WINDOW_SECONDS = float(os.getenv("PHONE_CORROBORATION_WINDOW_SECONDS", 6))

# Consecutive processed frames the wrist-near-ear pose must hold, on its
# own with no phone sighting, before it's trusted as "using_phone". A
# scratch/hair-adjustment is brief; a real call is sustained — this is
# what tells them apart when the phone itself is never seen. At the
# engine's actual measured processing rate (~5 processed frames/sec on
# typical hardware — see the dashboard's Frame Rate tile), 20 frames is
# ~4s, long enough that a quick touch won't cross it.
PHONE_TO_EAR_SUSTAIN_FRAMES = int(os.getenv("PHONE_TO_EAR_SUSTAIN_FRAMES", 20))

# Confidence required from the fighting classifier. Matches the threshold
# the model was actually evaluated at (see model_comparison_results/) —
# the previous hardcoded 0.90 was stricter than the benchmark, silently
# cutting recall below the measured 56.25%.
FIGHT_CONF_THRESHOLD = float(os.getenv("FIGHT_CONF_THRESHOLD", 0.80))

# Normalised margin the nose must drop below the shoulder line before a
# student is flagged "sleeping" — avoids false positives from a slight
# forward lean while reading/writing.
SLEEP_MARGIN = float(os.getenv("SLEEP_MARGIN", 0.03))

# Number of recent processed frames a behaviour must win a majority vote
# over before it's accepted for display/logging/alerting. Smooths out
# single-frame flicker and misclassifications across all behaviours.
BEHAVIOR_SMOOTHING_FRAMES = int(os.getenv("BEHAVIOR_SMOOTHING_FRAMES", 5))

# ── Alert thresholds (count of detections in the rolling 60-second window) ────
# Consumed by the /api/csv-data endpoint — external automation can poll it
# to decide when to notify.
PHONE_ALERT_THRESHOLD     = int(os.getenv("PHONE_ALERT_THRESHOLD", 5))
FIGHTING_ALERT_THRESHOLD  = int(os.getenv("FIGHTING_ALERT_THRESHOLD", 8))
ALERT_WINDOW_SECONDS      = int(os.getenv("ALERT_WINDOW_SECONDS", 60))

# ── Storage ──────────────────────────────────────────────────────────────────
CSV_LOG_PATH = os.getenv("CSV_LOG_PATH", "detection_log.csv")

# ── Reports (weekly/monthly dashboards + downloads) ────────────────────────────
# Rolling windows ending now, not calendar week/month.
REPORT_WEEKLY_DAYS    = int(os.getenv("REPORT_WEEKLY_DAYS", 7))
REPORT_MONTHLY_DAYS   = int(os.getenv("REPORT_MONTHLY_DAYS", 30))
# Cap on rows returned to the "Today's Log" table.
DAILY_LOG_TABLE_LIMIT = int(os.getenv("DAILY_LOG_TABLE_LIMIT", 200))

# ── Authentication ───────────────────────────────────────────────────────────
# Single dashboard operator account. Override all three in .env for real use.
SECRET_KEY    = os.getenv("SECRET_KEY", "dev-secret-key-change-me")
AUTH_USERNAME = os.getenv("AUTH_USERNAME", "admin")
AUTH_PASSWORD = os.getenv("AUTH_PASSWORD", "admin123")

if SECRET_KEY == "dev-secret-key-change-me" or AUTH_PASSWORD == "admin123":
    logger.warning(
        "Using default SECRET_KEY/AUTH_PASSWORD — set SECRET_KEY, AUTH_USERNAME "
        "and AUTH_PASSWORD in .env before exposing this app beyond localhost."
    )
