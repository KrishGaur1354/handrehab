"""Landmark smoothing with the One Euro filter (Casiez, Roussel and Vogel, CHI 2012).

A low-pass filter whose cutoff rises with speed: still hands get strong jitter removal, fast taps get little lag.
Speeds are measured in palm lengths per second so the same settings work at any camera distance.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .landmarks import HandFrame, palm_length


def _alpha(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    # Defaults tuned on synthetic tapping at 30 FPS: counts stay exact from 1 to 5 Hz taps while still-hand
    # jitter drops by ~70 %. A 1 Hz derivative cutoff (the paper's default) lagged and lost taps above 2 Hz.
    def __init__(self, min_cutoff: float = 2.0, beta: float = 2.0, d_cutoff: float = 5.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: Optional[np.ndarray] = None
        self._dx: Optional[np.ndarray] = None
        self._t: Optional[float] = None

    def __call__(self, t: float, x: np.ndarray, scale: float = 1.0) -> np.ndarray:
        x = np.asarray(x, np.float64)
        if self._x is None or self._t is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self._t
        if dt <= 0:
            return self._x
        a_d = _alpha(dt, self.d_cutoff)
        dx = a_d * (x - self._x) / dt + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(dx) / max(scale, 1e-6)
        a = 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))
        self._x = a * x + (1 - a) * self._x
        self._dx, self._t = dx, t
        return self._x


class LandmarkSmoother:
    """Applies a One Euro filter to all 21 landmarks; resets after the hand is lost for `gap` seconds."""

    def __init__(self, min_cutoff: float = 2.0, beta: float = 2.0, gap: float = 0.3):
        self.filter = OneEuroFilter(min_cutoff, beta)
        self.gap = gap
        self._last_seen: Optional[float] = None

    def __call__(self, frame: HandFrame) -> HandFrame:
        if frame.points is None:
            return frame
        if self._last_seen is not None and frame.t - self._last_seen > self.gap:
            self.filter.reset()
        self._last_seen = frame.t
        scale = palm_length(frame.points) or 1.0
        smoothed = self.filter(frame.t, frame.points, scale=scale).astype(np.float32)
        return HandFrame(t=frame.t, points=smoothed, score=frame.score, handedness=frame.handedness,
                         timings=frame.timings, detector_ran=frame.detector_ran, roi=frame.roi)

    def reset(self) -> None:
        self.filter.reset()
        self._last_seen = None
