import datetime as dt

from handrehab.progress import day_streak, summary, weekly_totals
from handrehab.report import progress_html


def row(date, count=10, duration=60, exercise="finger_tap", frames=100, accepted=90, **extra):
    values = {"date": date, "count": count, "duration_s": duration, "exercise": exercise,
              "frames": frames, "accepted_frames": accepted}
    values.update(extra)
    return values


def test_day_streak_counts_back_from_today_or_yesterday():
    today = dt.date(2026, 12, 4)
    assert day_streak([today, today - dt.timedelta(days=1), today - dt.timedelta(days=2)], today) == 3
    assert day_streak([today - dt.timedelta(days=1), today - dt.timedelta(days=2)], today) == 2
    assert day_streak([today - dt.timedelta(days=2)], today) == 0
    assert day_streak([], today) == 0


def test_summary_uses_rolling_week_and_calendar_weeks():
    today = dt.date(2026, 12, 4)          # Friday
    rows = [row("2026-12-04T10:00:00", 12), row("2026-12-03T10:00:00", 8, exercise="open_close"),
            row("2026-11-20T10:00:00", 5)]
    stats = summary(rows, today=today)
    assert stats["sessions"] == 3 and stats["total_reps"] == 25
    assert stats["week_sessions"] == 2 and stats["week_days"] == 2 and stats["week_reps"] == 20
    assert stats["streak_days"] == 2 and stats["active_days"] == 3
    assert stats["exercises"][0]["exercise"] == "finger_tap"
    weeks = weekly_totals(rows, weeks=4, today=today)
    assert [w["reps"] for w in weeks] == [0, 5, 0, 20]


def test_empty_progress_is_safe():
    today = dt.date(2026, 12, 4)
    stats = summary([], today=today)
    assert stats["sessions"] == 0 and stats["streak_days"] == 0
    text = progress_html([], {})
    assert "No practices have been saved yet" in text
    assert "<svg" in text                      # the empty weekly chart is still a valid chart


def test_progress_html_has_summary_charts_and_escaped_content():
    rows = [row("2026-12-04T10:00:00", 12), row("2026-12-03T10:00:00", 8, exercise="open_close")]
    text = progress_html(rows, {"finger_tap": "Finger tapping", "open_close": "<Open & close>"})
    assert "HandRehab progress summary" in text
    assert "Current streak" in text and "Repetitions per week" in text
    assert "Finger tapping" in text and "&lt;Open &amp; close&gt;" in text
    assert "no video" in text.lower()
    assert text.count("<svg") == 2
