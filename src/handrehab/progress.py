"""Practice-history statistics shared by the desktop app and the exported progress report.

Session rows are dictionaries read from `sessions/sessions.csv`. Everything here is pure and
timezone-naive on purpose: dates are local calendar dates written by `session.log_session`.
"""
from __future__ import annotations

import datetime as dt
import statistics
from typing import Dict, Iterable, List, Optional, Sequence


def num(value, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def row_date(row: Dict) -> Optional[dt.date]:
    try:
        return dt.date.fromisoformat(str(row.get("date", ""))[:10])
    except ValueError:
        return None


def row_rate(row: Dict) -> Optional[float]:
    """Repetitions per minute for one session."""
    duration = num(row.get("duration_s"))
    count = num(row.get("count"))
    if duration and duration > 0 and count is not None:
        return count * 60 / duration
    return None


def row_tracked(row: Dict) -> Optional[float]:
    accepted = num(row.get("accepted_frames"))
    frames = num(row.get("frames"))
    if accepted is not None and frames:
        return accepted / frames
    return None


def day_streak(days: Iterable[dt.date], today: Optional[dt.date] = None) -> int:
    """Consecutive practice days ending today, or yesterday when today has not been practised yet."""
    days = set(days)
    today = today or dt.date.today()
    if today in days:
        current = today
    elif today - dt.timedelta(days=1) in days:
        current = today - dt.timedelta(days=1)
    else:
        return 0
    streak = 0
    while current in days:
        streak += 1
        current -= dt.timedelta(days=1)
    return streak


def weekly_totals(rows: Sequence[Dict], weeks: int = 8, today: Optional[dt.date] = None) -> List[Dict]:
    """Repetition totals per Monday-based calendar week, oldest first, empty weeks included."""
    today = today or dt.date.today()
    this_monday = today - dt.timedelta(days=today.weekday())
    starts = [this_monday - dt.timedelta(weeks=weeks - 1 - i) for i in range(weeks)]
    totals = {start: 0.0 for start in starts}
    for row in rows:
        day = row_date(row)
        if day is None:
            continue
        monday = day - dt.timedelta(days=day.weekday())
        if monday in totals:
            totals[monday] += num(row.get("count"), 0.0) or 0.0
    return [{"week_start": start, "reps": totals[start]} for start in starts]


def exercise_breakdown(rows: Sequence[Dict]) -> List[Dict]:
    groups: Dict[str, List[Dict]] = {}
    for row in rows:
        groups.setdefault(str(row.get("exercise", "")), []).append(row)
    out = []
    for exercise, items in groups.items():
        rates = [r for r in (row_rate(row) for row in items) if r is not None]
        tracked = [t for t in (row_tracked(row) for row in items) if t is not None]
        out.append({"exercise": exercise, "sessions": len(items),
                    "reps": sum(num(row.get("count"), 0.0) or 0.0 for row in items),
                    "rate": statistics.fmean(rates) if rates else None,
                    "tracked": statistics.fmean(tracked) if tracked else None})
    return sorted(out, key=lambda item: (-item["reps"], item["exercise"]))


def summary(rows: Sequence[Dict], today: Optional[dt.date] = None) -> Dict:
    """Headline numbers for the progress tab and the care-team export."""
    today = today or dt.date.today()
    week_start = today - dt.timedelta(days=6)
    counts = [num(row.get("count"), 0.0) or 0.0 for row in rows]
    rates = [rate for rate in (row_rate(row) for row in rows) if rate is not None]
    tracked = [value for value in (row_tracked(row) for row in rows) if value is not None]
    dates = [day for day in (row_date(row) for row in rows) if day is not None]
    week_rows = [row for row in rows if (row_date(row) or dt.date.min) >= week_start]
    week_dates = sorted({day for day in (row_date(row) for row in week_rows) if day is not None})
    return {
        "sessions": len(rows),
        "total_reps": sum(counts),
        "best_session": max(counts) if counts else None,
        "median_reps": statistics.median(counts) if counts else None,
        "avg_rate": statistics.fmean(rates) if rates else None,
        "tracked": statistics.fmean(tracked) if tracked else None,
        "week_sessions": len(week_rows),
        "week_reps": sum(num(row.get("count"), 0.0) or 0.0 for row in week_rows),
        "week_days": len(week_dates),
        "streak_days": day_streak(dates, today),
        "active_days": len(set(dates)),
        "first_day": min(dates) if dates else None,
        "last_day": max(dates) if dates else None,
        "weekly": weekly_totals(rows, today=today),
        "exercises": exercise_breakdown(rows),
    }
