"""Personal range-of-motion calibration.

Fixed thresholds assume a healthy range of motion. After a stroke, a patient may only close the
thumb-index gap to 0.4 palm lengths, so a fixed "tap <= 0.25" rule never counts a single repetition.
Calibration records a few comfortable full-range movements and places the hysteresis thresholds inside
that person's own range. Profiles are stored per exercise and hand in a small JSON file on the device.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np

DEFAULTS = {"finger_tap": (0.25, 0.60), "open_close": (1.0, 1.6)}
LOW_FRACTION, HIGH_FRACTION = 0.30, 0.70     # thresholds at 30 % and 70 % of the personal range
MIN_RANGE = {"finger_tap": 0.12, "open_close": 0.18}


@dataclass
class Calibration:
    exercise: str
    hand: str
    lo: float
    hi: float
    range_min: float
    range_max: float
    samples: int
    date: str

    @property
    def span(self) -> float:
        return self.range_max - self.range_min


class CalibrationError(ValueError):
    pass


def fit(exercise: str, hand: str, values: Iterable[float]) -> Calibration:
    """Robust thresholds from signal samples: 5th/95th percentiles bound the comfortable range."""
    v = np.asarray([x for x in values if x == x], np.float64)
    if v.size < 30:
        raise CalibrationError("Not enough hand tracking during calibration. Keep the hand in view and try again.")
    lo_p, hi_p = np.percentile(v, [5, 95])
    span = hi_p - lo_p
    if span < MIN_RANGE.get(exercise, 0.1):
        raise CalibrationError("The movement was too small to calibrate. Open and close as fully as is "
                               "comfortable, a few times, then try again.")
    return Calibration(exercise, hand, float(lo_p + LOW_FRACTION * span), float(lo_p + HIGH_FRACTION * span),
                       float(lo_p), float(hi_p), int(v.size), dt.datetime.now().isoformat(timespec="seconds"))


class ProfileStore:
    """Calibrations saved in one JSON file, keyed by "exercise:hand"."""

    def __init__(self, path="sessions/profile.json"):
        self.path = Path(path)

    def _load(self) -> Dict[str, dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def get(self, exercise: str, hand: str) -> Optional[Calibration]:
        item = self._load().get(f"{exercise}:{hand}")
        if not item:
            return None
        try:
            return Calibration(**item)
        except TypeError:
            return None

    def save(self, cal: Calibration) -> None:
        data = self._load()
        data[f"{cal.exercise}:{cal.hand}"] = asdict(cal)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def clear(self, exercise: str, hand: str) -> None:
        data = self._load()
        if data.pop(f"{exercise}:{hand}", None) is not None:
            self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def range_percent(amplitude: float, cal: Optional[Calibration]) -> Optional[float]:
    """A repetition's amplitude as a percentage of the calibrated range; None without a calibration."""
    if cal is not None and cal.span > 0:
        return 100.0 * amplitude / cal.span
    return None
