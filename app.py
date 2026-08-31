"""
Smart Classroom Monitor — Flask web server.

Exposes the detection engine to the browser via:
    • Pages                      /, /weekly, /monthly, /about
    • MJPEG video stream         /video_feed
    • Server-Sent Events feed    /stats_stream
    • JSON APIs                  /api/csv-data, /api/health, /api/behavior-history,
                                  /api/detections, /api/summary
    • CSV export (raw log)       /api/export-csv
    • PDF report (graphs)        /api/export-report (?range=weekly|monthly)

All of the above (except /login) require an authenticated session.
"""

import csv
import json
import logging
import os
import time
from datetime import datetime, timedelta

from flask import (
    Flask, Response, jsonify, redirect, render_template, request, send_file,
    send_from_directory, url_for,
)
from flask_login import (
    LoginManager, UserMixin, current_user, login_required, login_user, logout_user,
)
from werkzeug.security import check_password_hash, generate_password_hash

import config
import reports
from detection.engine import DetectionEngine

logger = logging.getLogger("smart_classroom.app")

# ── App + engine ─────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False
app.secret_key = config.SECRET_KEY

engine = DetectionEngine()
# Camera/model loading is deferred until the first authenticated request —
# see load_user() below — rather than starting the moment the process
# boots, so detection only runs once someone has actually logged in.


# ── Auth ─────────────────────────────────────────────────────────────────────
# Single dashboard operator account, credentials from config (env-driven).
_PASSWORD_HASH = generate_password_hash(config.AUTH_PASSWORD)

login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = None


class User(UserMixin):
    id = config.AUTH_USERNAME


@login_manager.user_loader
def load_user(user_id: str):
    if user_id != config.AUTH_USERNAME:
        return None
    # Fires for every authenticated request (fresh login or a remembered
    # session cookie on a later visit) — engine.start() is idempotent, so
    # this reliably starts detection on first login without ever
    # restarting the camera/models on subsequent requests.
    engine.start()
    return User()


@app.route("/login", methods=["GET", "POST"])
def login():
    """Sign-in page for the dashboard."""
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    error = None
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == config.AUTH_USERNAME and check_password_hash(_PASSWORD_HASH, password):
            login_user(User(), remember=True)
            logger.info("User '%s' logged in", username)
            return redirect(url_for("index"))
        logger.warning("Failed login attempt for username '%s'", username)
        error = "Invalid username or password."

    return render_template("login.html", error=error)


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


# ── Pages ────────────────────────────────────────────────────────────────────
@app.route("/")
@login_required
def index():
    """Main dashboard — live feed + today's log."""
    return render_template("index.html")


@app.route("/weekly")
@login_required
def weekly():
    """Weekly (last 7 days, rolling) dashboard."""
    return render_template("weekly.html")


@app.route("/monthly")
@login_required
def monthly():
    """Monthly (last 30 days, rolling) dashboard."""
    return render_template("monthly.html")


@app.route("/about")
@login_required
def about():
    """About the system."""
    return render_template("about.html")


# ── Streaming endpoints ─────────────────────────────────────────────────────
@app.route("/video_feed")
@login_required
def video_feed():
    """Multipart MJPEG stream of annotated camera frames."""
    boundary = b"--frame"

    def generate():
        while True:
            frame = engine.get_frame_jpeg()
            yield (boundary +
                   b"\r\nContent-Type: image/jpeg\r\n\r\n" +
                   frame + b"\r\n")
            time.sleep(0.03)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/alert_snapshot/<filename>")
@login_required
def alert_snapshot(filename):
    """Annotated JPEG frame captured at the moment an alert fired."""
    return send_from_directory(
        os.path.abspath(config.ALERT_SNAPSHOT_DIR), filename, mimetype="image/jpeg",
    )


@app.route("/stats_stream")
@login_required
def stats_stream():
    """Server-Sent Events feed of the engine's live stats."""
    def generate():
        while True:
            try:
                payload = json.dumps(engine.get_stats())
                yield f"data: {payload}\n\n"
                time.sleep(0.5)
            except GeneratorExit:
                return
            except Exception as e:
                logger.error("stats_stream error: %s", e)
                time.sleep(1)

    return Response(
        generate(),
        content_type="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── JSON APIs ────────────────────────────────────────────────────────────────
@app.route("/api/health")
@login_required
def health():
    """Liveness probe used by the browser footer & external monitors."""
    stats = engine.get_stats()
    return jsonify({
        "status":          "ok" if stats.get("model_loaded") else "loading",
        "model_loaded":    bool(stats.get("model_loaded")),
        "uptime_seconds":  stats.get("session_elapsed", 0),
        "fps":             stats.get("fps", 0),
        "timestamp":       datetime.now().isoformat(timespec="seconds"),
    })


@app.route("/api/behavior-history")
@login_required
def behavior_history():
    """Return the rolling 5-second behaviour snapshots for the trend chart."""
    return jsonify({
        "history":   engine.get_behavior_history(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })


@app.route("/api/detections")
@login_required
def api_detections():
    """Raw detection rows for a period. ?range=today|weekly|monthly (default 'today')."""
    range_ = request.args.get("range", "today")
    if range_ not in ("today", "weekly", "monthly"):
        return jsonify({"error": "invalid range"}), 400
    return jsonify({
        "rows":      reports.get_log_rows(range_),
        "range":     range_,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })


@app.route("/api/summary")
@login_required
def api_summary():
    """Aggregated KPIs + per-day series. ?range=weekly|monthly (default 'weekly')."""
    range_ = request.args.get("range", "weekly")
    if range_ not in ("weekly", "monthly"):
        return jsonify({"error": "invalid range"}), 400
    return jsonify(reports.get_summary(range_))


@app.route("/api/csv-data")
@login_required
def get_csv_data():
    """
    Summarise detections over the last 60 seconds and report any
    alert thresholds that have been crossed.
    """
    try:
        with open(config.CSV_LOG_PATH, "r", encoding="utf-8") as f:
            logs = list(csv.DictReader(f))
    except FileNotFoundError:
        return jsonify({
            "success":          False,
            "error":            f"{config.CSV_LOG_PATH} not found",
            "counts":           {},
            "alerts":           [],
            "recent_logs_count": 0,
            "timestamp":        datetime.now().isoformat(timespec="seconds"),
        }), 200
    except Exception as e:
        logger.error("csv-data error: %s", e)
        return jsonify({
            "success": False,
            "error":   str(e),
            "counts":  {},
            "alerts":  [],
        }), 500

    cutoff      = datetime.now() - timedelta(seconds=config.ALERT_WINDOW_SECONDS)
    counts:     dict[str, int] = {}
    recent_logs = 0

    for row in logs:
        try:
            ts = datetime.fromisoformat(row["timestamp"])
        except (KeyError, ValueError):
            continue
        if ts >= cutoff:
            recent_logs += 1
            behavior = row.get("behavior")
            if behavior:
                counts[behavior] = counts.get(behavior, 0) + 1

    alerts = []
    if counts.get("using_phone", 0) >= config.PHONE_ALERT_THRESHOLD:
        alerts.append({
            "behavior":  "using_phone",
            "count":     counts["using_phone"],
            "threshold": config.PHONE_ALERT_THRESHOLD,
            "status":    "ALERT THRESHOLD MET",
        })
    if counts.get("fighting", 0) >= config.FIGHTING_ALERT_THRESHOLD:
        alerts.append({
            "behavior":  "fighting",
            "count":     counts["fighting"],
            "threshold": config.FIGHTING_ALERT_THRESHOLD,
            "status":    "ALERT THRESHOLD MET",
        })

    return jsonify({
        "success":          True,
        "counts":           counts,
        "alerts":           alerts,
        "recent_logs_count": recent_logs,
        "timestamp":        datetime.now().isoformat(timespec="seconds"),
        "window_seconds":   config.ALERT_WINDOW_SECONDS,
    })


@app.route("/api/export-csv")
@login_required
def export_csv():
    """Download the full detection_log.csv (raw data, for Excel/Sheets analysis)."""
    range_ = request.args.get("range", "all")
    if range_ != "all":
        return jsonify({
            "error": "weekly/monthly CSV exports have moved — "
                     "use /api/export-report?range=weekly|monthly for a PDF report",
        }), 400

    path = os.path.abspath(config.CSV_LOG_PATH)
    if not os.path.exists(path):
        return jsonify({"error": "No data logged yet"}), 404
    filename = f"classroom_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return send_file(
        path, as_attachment=True,
        download_name=filename, mimetype="text/csv",
    )


@app.route("/api/export-report")
@login_required
def export_report():
    """Download a chart-based PDF report. ?range=weekly|monthly (required)."""
    range_ = request.args.get("range", "")
    if range_ not in ("weekly", "monthly"):
        return jsonify({"error": "invalid range"}), 400

    summary = reports.get_summary(range_)
    if not summary["total_detections"]:
        return jsonify({"error": "No data logged in this period"}), 404

    pdf_bytes = reports.render_pdf_report(range_)
    filename  = f"classroom_{range_}_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ── Error handlers ──────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def server_error(e):
    logger.error("Server error: %s", e)
    return jsonify({"error": "Internal server error"}), 500


# ── Entry point ─────────────────────────────────────────────────────────────
def _print_banner() -> None:
    """Show a polished startup banner so users know the server is ready."""
    bar = "─" * 60
    print(f"\n{bar}")
    print("  🎓  Smart Classroom Monitor")
    print(f"  • Dashboard     →  http://localhost:5000")
    print(f"  • Device        →  {engine.device.upper()}")
    print(f"  • Camera index  →  {config.CAMERA_INDEX}")
    print(f"  • Log file      →  {config.LOG_FILE}")
    print(f"{bar}\n")


if __name__ == "__main__":
    _print_banner()
    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
    finally:
        engine.stop()
