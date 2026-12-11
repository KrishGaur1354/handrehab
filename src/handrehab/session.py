"""Session log: one CSV row per session. Only metrics are stored, never video or images."""
from __future__ import annotations

import csv
import datetime as dt
import os
import tempfile
from pathlib import Path
from typing import Dict

FIELDS = ["date", "hand", "backend", "exercise", "count", "duration_s", "rate_hz",
          "mean_amplitude", "amplitude_decay", "slowing", "pauses", "dropout_frames", "partial_resets",
          "frames", "no_hand_frames", "wrong_hand_frames", "low_confidence_frames", "accepted_frames",
          "fps", "threshold_lo", "threshold_hi", "calibrated", "smoothing", "touch_accuracy",
          "in_range_reps", "in_range_pct"]


def log_session(path, metrics: Dict, hand: str, backend: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    fields = FIELDS
    if not new:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            old_fields = reader.fieldnames or FIELDS
            old_rows = list(reader)
        fields = list(old_fields) + [field for field in FIELDS if field not in old_fields]
        if fields != old_fields:
            # Expand old session logs without dropping any previously recorded columns or rows.
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8",
                                                 dir=path.parent, delete=False) as temp:
                    temp_path = temp.name
                    writer = csv.DictWriter(temp, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(old_rows)
                os.replace(temp_path, path)
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)
    row = {k: metrics.get(k, "") for k in fields}
    row.update(date=dt.datetime.now().isoformat(timespec="seconds"), hand=hand,
               backend=backend, exercise=metrics["exercise"],
               count=metrics.get("count", metrics.get("sequences", "")))
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)
