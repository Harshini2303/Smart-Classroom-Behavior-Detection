"""
CSV logger.
Runs as a side-channel observer: every detection appends a row to
``detection_log.csv``. Rolling-window alert counts are computed on
demand by the ``/api/csv-data`` endpoint for external automation to
poll.
"""

import csv
import logging
import os
from datetime import datetime

import config

logger = logging.getLogger(__name__)

CSV_FILE = config.CSV_LOG_PATH


# ── CSV ──────────────────────────────────────────────────────────────────────
def init_csv() -> None:
    """Create the log file with a header if it doesn't exist yet."""
    if os.path.exists(CSV_FILE):
        return
    try:
        os.makedirs(os.path.dirname(CSV_FILE) or ".", exist_ok=True)
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["timestamp", "behavior", "confidence", "student_id"]
            )
        logger.info("📄 Created CSV log: %s", CSV_FILE)
    except Exception as e:
        logger.error("Could not create CSV log: %s", e)


def log_to_csv(behavior: str, confidence: float, student_id: str) -> None:
    """Append one detection row."""
    try:
        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                datetime.now().isoformat(timespec="seconds"),
                behavior,
                round(float(confidence), 3),
                student_id,
            ])
        logger.debug("logged %s | %s | %.2f", student_id, behavior, confidence)
    except Exception as e:
        logger.error("CSV write error: %s", e)


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    init_csv()
    log_to_csv("using_phone", 0.90, "Student 1")
    log_to_csv("using_phone", 0.91, "Student 1")
    print(f"CSV path: {os.path.abspath(CSV_FILE)}")
