"""
Read-side aggregation over detection_log.csv for the daily/weekly/monthly
dashboards and ranged CSV report downloads.

Only behaviors in config.ALERT_BEHAVIORS are ever written to the log (see
detection/engine.py — "attentive" is the default state and is never logged),
so aggregation here only tracks those four.
"""

import csv
import io
from collections import Counter
from datetime import datetime, timedelta

import matplotlib
matplotlib.use("Agg")  # headless Flask process — no GUI backend available
import matplotlib.pyplot as plt

import config

_FIELDNAMES = ["timestamp", "behavior", "confidence", "student_id"]

# Light-mode behavior colors for the PDF (always light-background regardless
# of the app's active UI theme — printed/exported documents are conventionally
# light, and the theme preference lives client-side only, unreachable here).
# Kept in sync manually with templates/base.html's light :root palette.
_PDF_COLORS = {
    "using_phone": "#ea580c",
    "distracted":  "#ca8a04",
    "sleeping":    "#dc2626",
    "fighting":    "#b91c1c",
}
_PDF_LABELS = {
    "using_phone": "Using Phone",
    "distracted":  "Distracted",
    "sleeping":    "Sleeping",
    "fighting":    "Fighting",
}
_PDF_TEXT_DARK  = "#1e293b"
_PDF_TEXT_MUTED = "#475569"


def _read_rows() -> list[dict]:
    """Read detection_log.csv into dicts with a parsed ``timestamp`` datetime."""
    rows = []
    try:
        with open(config.CSV_LOG_PATH, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    row["timestamp"] = datetime.fromisoformat(row["timestamp"])
                except (KeyError, ValueError):
                    continue
                rows.append(row)
    except FileNotFoundError:
        pass
    return rows


def _cutoff_for(range_: str) -> datetime | None:
    """Earliest timestamp to include for ``range_``, or None for no cutoff."""
    now = datetime.now()
    if range_ == "today":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if range_ == "weekly":
        return now - timedelta(days=config.REPORT_WEEKLY_DAYS)
    if range_ == "monthly":
        return now - timedelta(days=config.REPORT_MONTHLY_DAYS)
    return None  # "all"


def filter_rows(range_: str) -> list[dict]:
    """Rows within ``range_`` ('today' | 'weekly' | 'monthly' | 'all'), oldest-first."""
    cutoff = _cutoff_for(range_)
    rows = _read_rows()
    if cutoff is not None:
        rows = [r for r in rows if r["timestamp"] >= cutoff]
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def get_log_rows(range_: str = "today") -> list[dict]:
    """JSON-ready rows for the log table, newest-first, capped at DAILY_LOG_TABLE_LIMIT."""
    rows = list(reversed(filter_rows(range_)))[: config.DAILY_LOG_TABLE_LIMIT]
    return [
        {
            "time":       r["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
            "student_id": r.get("student_id", ""),
            "behavior":   r.get("behavior", ""),
            "confidence": r.get("confidence", ""),
        }
        for r in rows
    ]


def get_daily_counts(range_: str) -> list[dict]:
    """Per-calendar-day behavior counts, zero-filled, oldest-to-newest."""
    days = config.REPORT_WEEKLY_DAYS if range_ == "weekly" else config.REPORT_MONTHLY_DAYS
    today = datetime.now().date()
    buckets = {
        today - timedelta(days=i): {b: 0 for b in config.ALERT_BEHAVIORS}
        for i in range(days - 1, -1, -1)
    }

    for r in filter_rows(range_):
        d = r["timestamp"].date()
        b = r.get("behavior")
        if d in buckets and b in buckets[d]:
            buckets[d][b] += 1

    return [{"date": d.strftime("%Y-%m-%d"), **counts} for d, counts in sorted(buckets.items())]


def get_summary(range_: str) -> dict:
    """KPI summary for the weekly/monthly dashboards."""
    rows = filter_rows(range_)
    days = config.REPORT_WEEKLY_DAYS if range_ == "weekly" else config.REPORT_MONTHLY_DAYS

    behavior_counts = Counter(r.get("behavior", "") for r in rows)
    student_counts  = Counter(r.get("student_id", "") for r in rows)
    day_counts      = Counter(r["timestamp"].date() for r in rows)

    return {
        "range":                 range_,
        "days":                  days,
        "total_detections":      len(rows),
        "total_alerts":          sum(behavior_counts.values()),
        "most_common_behavior":  behavior_counts.most_common(1)[0][0] if behavior_counts else None,
        "busiest_day":           day_counts.most_common(1)[0][0].strftime("%Y-%m-%d") if day_counts else None,
        "busiest_student":       student_counts.most_common(1)[0][0] if student_counts else None,
        "behavior_breakdown":    dict(behavior_counts),
        "daily_counts":          get_daily_counts(range_),
    }


def rows_to_csv_bytes(rows: list[dict]) -> bytes:
    """Serialise rows (as returned by filter_rows) back to CSV bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(_FIELDNAMES)
    for r in rows:
        writer.writerow([
            r["timestamp"].isoformat(timespec="seconds"),
            r.get("behavior", ""),
            r.get("confidence", ""),
            r.get("student_id", ""),
        ])
    return buf.getvalue().encode("utf-8")


def render_pdf_report(range_: str) -> bytes:
    """
    Chart-only PDF report for ``range_`` in {'weekly', 'monthly'} — graphs,
    not a raw-row table. Sole data source is get_summary(range_).
    """
    behaviors = list(config.ALERT_BEHAVIORS & _PDF_COLORS.keys())
    behaviors.sort(key=list(_PDF_COLORS).index)  # stable, consistent ordering

    summary = get_summary(range_)
    title = f"Smart Classroom Monitor — {'Weekly' if range_ == 'weekly' else 'Monthly'} Report"
    period_label = f"Last {summary['days']} days"

    fig = plt.figure(figsize=(8.5, 11), dpi=150, facecolor="white")
    try:
        fig.suptitle(title, fontsize=16, fontweight="bold", color=_PDF_TEXT_DARK, y=0.965)
        fig.text(0.5, 0.935, period_label, ha="center", fontsize=10.5, color=_PDF_TEXT_MUTED)
        fig.text(
            0.5, 0.915, f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            ha="center", fontsize=8.5, color=_PDF_TEXT_MUTED,
        )

        if not summary["total_detections"]:
            fig.text(
                0.5, 0.5, "No detections in this period", ha="center", va="center",
                fontsize=13, color=_PDF_TEXT_MUTED, style="italic",
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="pdf")
            return buf.getvalue()

        most_common = _PDF_LABELS.get(summary["most_common_behavior"], summary["most_common_behavior"] or "—")
        kpi_line = (
            f"Total Detections: {summary['total_detections']}    |    "
            f"Most Common: {most_common}    |    "
            f"Busiest Day: {summary['busiest_day'] or '—'}    |    "
            f"Busiest Student: {summary['busiest_student'] or '—'}"
        )
        fig.text(0.5, 0.885, kpi_line, ha="center", fontsize=9, color=_PDF_TEXT_DARK)

        gs  = fig.add_gridspec(2, 1, height_ratios=[3, 2], top=0.85, bottom=0.08, hspace=0.4, left=0.18, right=0.95)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])

        daily = summary["daily_counts"]
        dates = [datetime.strptime(d["date"], "%Y-%m-%d").strftime("%b %d") for d in daily]
        x = list(range(len(dates)))

        if range_ == "weekly":
            width = 0.8 / max(len(behaviors), 1)
            for i, b in enumerate(behaviors):
                offsets = [xi + (i - (len(behaviors) - 1) / 2) * width for xi in x]
                ax1.bar(offsets, [d.get(b, 0) for d in daily], width=width,
                         label=_PDF_LABELS[b], color=_PDF_COLORS[b])
            ax1.set_xticks(x)
            ax1.set_xticklabels(dates, rotation=45, ha="right", fontsize=8, color=_PDF_TEXT_MUTED)
        else:
            for b in behaviors:
                ax1.plot(x, [d.get(b, 0) for d in daily], label=_PDF_LABELS[b],
                          color=_PDF_COLORS[b], linewidth=1.5, marker="o", markersize=2)
            step = max(len(dates) // 10, 1)
            ax1.set_xticks(x[::step])
            ax1.set_xticklabels(dates[::step], rotation=45, ha="right", fontsize=8, color=_PDF_TEXT_MUTED)

        ax1.set_title("Daily Breakdown", fontsize=11, fontweight="bold", color=_PDF_TEXT_DARK, loc="left")
        ax1.tick_params(axis="y", labelsize=8, labelcolor=_PDF_TEXT_MUTED)
        ax1.spines[["top", "right"]].set_visible(False)
        ax1.spines[["left", "bottom"]].set_color("#cbd2e0")
        ax1.grid(axis="y", color="#e2e6ee", linewidth=0.8)
        ax1.set_axisbelow(True)
        ax1.legend(fontsize=7.5, frameon=True, framealpha=0.85, edgecolor="#e2e6ee", loc="best", ncol=2)

        breakdown = summary["behavior_breakdown"]
        total     = sum(breakdown.values()) or 1
        present   = [b for b in behaviors if breakdown.get(b)]
        counts    = [breakdown[b] for b in present]
        colors    = [_PDF_COLORS[b] for b in present]
        labels    = [_PDF_LABELS[b] for b in present]

        y_pos = list(range(len(present)))
        ax2.barh(y_pos, counts, color=colors)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(labels, fontsize=9, color=_PDF_TEXT_DARK)
        ax2.invert_yaxis()
        for i, cnt in enumerate(counts):
            ax2.text(cnt, i, f"  {cnt} ({cnt / total * 100:.0f}%)", va="center", fontsize=8, color=_PDF_TEXT_DARK)
        ax2.set_title("Behavior Breakdown", fontsize=11, fontweight="bold", color=_PDF_TEXT_DARK, loc="left")
        ax2.spines[["top", "right", "left"]].set_visible(False)
        ax2.get_xaxis().set_visible(False)

        buf = io.BytesIO()
        fig.savefig(buf, format="pdf")
        return buf.getvalue()
    finally:
        plt.close(fig)
