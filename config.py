"""
Smart Classroom Monitor — Configuration
=======================================
Centralised, environment-driven configuration for the entire system.
All values can be overridden via environment variables or a local .env file.

Categories:
    • Camera & detection thresholds
    • Alert behaviour triggers and cooldowns
    • n8n webhook URL for external automation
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
LOG_FILE  = os.getenv("LOG_FILE", "logs/smart_classroom.log")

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
        os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)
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
# Laptops are large/easy to detect reliably even at a stricter threshold.
# (Phone-use detection no longer goes through this generic object model's
# COCO "cell phone" class — it was too imprecise, needing conf as low as
# 0.35 to catch anything. See PHONE_MODEL_CONF_THRESHOLD below, which
# drives a dedicated phone-use detector instead.)
OBJECT_CONF_OVERRIDES = {
    "laptop": float(os.getenv("LAPTOP_CONF_THRESHOLD", 0.55)),
}

# Max pixel distance (on a FRAME_WIDTH x FRAME_HEIGHT frame) between a
# detected phone/laptop and a tracked person's body-box centre for the two
# to be linked. A held phone can sit well outside a tight radius — a hand
# extended to the side, or a seated student viewed at an angle.
OBJECT_ASSOC_MAX_DIST = int(os.getenv("OBJECT_ASSOC_MAX_DIST", 260))

# The wrist-near-ear pose ("on a call") is trusted as "using_phone" via
# EITHER of two paths:
#   1. Fast path — the phone-use detector also saw a phone for that
#      student within this many seconds.
#   2. Sustained path — see PHONE_TO_EAR_SUSTAIN_FRAMES below.
# The phone-use detector frequently never sees the phone at all in this
# pose (occluded by hand/head), so path 1 alone under-detects real calls
# — path 2 exists specifically to catch those.
PHONE_CORROBORATION_WINDOW_SECONDS = float(os.getenv("PHONE_CORROBORATION_WINDOW_SECONDS", 6))

# Consecutive processed frames the wrist-near-ear pose must hold, on its
# own with no phone sighting, before it's trusted as "using_phone". A
# scratch/hair-adjustment is brief; a real call is sustained — this is
# what tells them apart when the phone itself is never seen. At the
# engine's actual measured processing rate (~5 processed frames/sec on
# typical hardware — see the dashboard's Frame Rate tile), 20 frames is
# ~4s, long enough that a quick touch won't cross it.
PHONE_TO_EAR_SUSTAIN_FRAMES = int(os.getenv("PHONE_TO_EAR_SUSTAIN_FRAMES", 20))

# Confidence required from the fighting classifier. The model was
# retrained on a much larger dataset (datasets/fighting/, 5,123 train
# images vs. the original 258 - see scripts/train_fighting_yolo11.py)
# specifically to fix low recall (was 56.25% at conf=0.80 on the
# original small dataset). Measured on a held-out 468-image test set
# (scripts/test_fighting_model.py): conf=0.4 roughly matches the
# original model's precision (~90%) while lifting recall to 64.7% -
# going lower (0.3) trades more precision for still more recall (71.0%)
# if missed fights are judged worse than extra false alerts.
FIGHT_CONF_THRESHOLD = float(os.getenv("FIGHT_CONF_THRESHOLD", 0.40))

# Confidence required from the dedicated phone-use classifier
# (models/phone_model_yolo11n.pt). Measured on a held-out 311-image test
# set (scripts/test_phone_model.py): precision holds at ~99% down to
# conf=0.5, while recall craters from 88% (@0.5) to 60% (@0.6) to 40%
# (@0.7) — true detections cluster in the 0.5-0.6 confidence band, so
# going higher throws away real detections for almost no precision gain.
PHONE_MODEL_CONF_THRESHOLD = float(os.getenv("PHONE_MODEL_CONF_THRESHOLD", 0.5))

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
CSV_LOG_PATH = os.getenv("CSV_LOG_PATH", "data/detection_log.csv")

# Annotated-frame snapshots captured at alert time, shown as a gallery on the
# dashboard. Capped at ALERT_LOG_MAXLEN (see detection/engine.py) — the
# oldest file is deleted as soon as its alert entry is evicted, so this
# directory never grows unbounded.
ALERT_SNAPSHOT_DIR = os.getenv("ALERT_SNAPSHOT_DIR", "data/alert_snapshots")

# ── n8n webhook (external automation) ───────────────────────────────────────
# Optional — leave blank in .env to disable. Point this at an n8n Webhook
# node's URL; the app POSTs behavior/student/time + the alert snapshot photo
# (multipart, field name "snapshot") to it, and n8n handles everything
# downstream (e.g. a Telegram node) — no app changes needed if the n8n
# workflow changes later.
N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL", "")

# Only these behaviors trigger the webhook. Sleeping/distracted stay
# on-dashboard only — they're common and low-urgency; fighting/phone-use are
# the ones worth paging someone for.
WEBHOOK_ALERT_BEHAVIORS = {"fighting", "using_phone"}

# ── Rolling-counter alert gate (see utils/alert_counter.py) ─────────────────
# An event_type (fighting/phone_usage) must be observed this many times
# within EVENT_ALERT_WINDOW_SECONDS before an alert actually fires —
# filters out one-off misdetections. The counter resets after the window
# elapses without reaching the threshold, or after EVENT_ALERT_GAP_SECONDS
# of no detections (the behavior ended).
EVENT_ALERT_THRESHOLD      = int(os.getenv("EVENT_ALERT_THRESHOLD", 5))
EVENT_ALERT_WINDOW_SECONDS = float(os.getenv("EVENT_ALERT_WINDOW_SECONDS", 10))
EVENT_ALERT_GAP_SECONDS    = float(os.getenv("EVENT_ALERT_GAP_SECONDS", 3))

# After a confirmed alert fires, further detections of the SAME event_type
# are ignored for this many seconds — otherwise a single ongoing incident
# (still fighting / still on the phone) would refire again within a second
# or two, since the counter would just refill from zero and hit the
# threshold again almost immediately.
EVENT_ALERT_COOLDOWN_SECONDS = float(os.getenv("EVENT_ALERT_COOLDOWN_SECONDS", 45))

# ── Telegram Bot API alerts (direct — active path) ──────────────────────────
# Optional — leave both blank in .env to disable. Create a bot via
# @BotFather on Telegram to get a token, message the bot once so it can see
# your chat, then ask @userinfobot (or GET .../getUpdates) for your chat id.
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "")

# ── Activepieces webhook (external automation — currently unused/dormant) ───
# Kept configured but not wired into detection/engine.py right now (see
# utils/activepieces_notify.py) — the app POSTs to Telegram directly above
# instead, since Activepieces wasn't logging runs for confirmed-delivered
# requests. Revisit once that's sorted out with their support.
# Optional — leave blank in .env to disable. POSTs a JSON payload
# {event_type, timestamp, confidence, snapshot} once the counter above
# confirms a "fighting" or "phone_usage" event; an Activepieces flow
# handles everything downstream (e.g. a Telegram step).
ACTIVEPIECES_WEBHOOK_URL = os.getenv("ACTIVEPIECES_WEBHOOK_URL", "")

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
