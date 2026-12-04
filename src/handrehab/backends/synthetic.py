"""Synthetic hand: generates landmark sequences for tests, demos and logic benchmarks (no camera)."""
from __future__ import annotations

import math

import numpy as np

from ..landmarks import HandFrame
from .base import HandTracker


def make_hand(tap_open: float = 1.0, openness: float = 1.0, center=(0.5, 0.5), palm: float = 0.2):
    """Build a (21, 3) hand. tap_open in [0, 1]: 0 = thumb touches index, 1 = fully apart (~1.0 palm).
    openness in [0, 1]: 0 = fist, 1 = open hand (fingertips ~2 palms from wrist).
    """
    p = np.zeros((21, 3))
    cx, cy = center
    p[0] = (cx, cy + palm, 0)                    # wrist
    p[9] = (cx, cy, 0)                           # middle MCP -> palm length = `palm`
    reach = palm * (0.6 + 1.5 * openness)        # fingertip distance from wrist
    for tip, dx in ((8, -0.03), (12, 0.0), (16, 0.03), (20, 0.06)):
        p[tip] = (cx + dx, cy + palm - reach, 0)
    p[5], p[13], p[17] = (cx - 0.03, cy, 0), (cx + 0.03, cy, 0), (cx + 0.06, cy, 0)
    p[4] = p[8] + np.array([-palm * (0.1 + 0.9 * tap_open), 0, 0])   # thumb tip
    # Intermediate joints (only used for drawing; the exercise signals use wrist, MCPs and tips).
    for mcp, tip in ((5, 8), (9, 12), (13, 16), (17, 20)):
        p[mcp + 1] = p[mcp] + (p[tip] - p[mcp]) * 0.45
        p[mcp + 2] = p[mcp] + (p[tip] - p[mcp]) * 0.75
    base = p[0] + np.array([-palm * 0.35, -palm * 0.25, 0])
    p[1] = p[0] + (base - p[0]) * 0.6
    p[2] = base
    p[3] = base + (p[4] - base) * 0.55
    return p


class SyntheticTracker(HandTracker):
    """Sinusoidal tapping at `hz`; optional slowing, noise and dropout probability."""
    name = "synthetic"

    def __init__(self, hz: float = 2.0, mode: str = "tap", noise: float = 0.0,
                 dropout: float = 0.0, slowdown: float = 0.0, seed: int = 0):
        self.hz, self.mode, self.noise = hz, mode, noise
        self.dropout, self.slowdown = dropout, slowdown
        self.rng = np.random.default_rng(seed)
        self._phase = 0.0
        self._last_t = None

    def process(self, frame_bgr, t: float) -> HandFrame:
        dt_ = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        hz = self.hz / (1.0 + self.slowdown * t)
        self._phase += 2 * math.pi * hz * dt_
        if self.rng.random() < self.dropout:
            return HandFrame(t=t, points=None, score=0.0)
        v = 0.5 + 0.5 * math.cos(self._phase)        # 1 -> 0 -> 1
        if self.mode == "tap":
            p = make_hand(tap_open=v, openness=1.0)
        else:  # "open_close"
            p = make_hand(tap_open=1.0, openness=v)
        if self.noise:
            p = p + self.rng.normal(0, self.noise, p.shape)
        return HandFrame(t=t, points=p, score=0.95, handedness="right")
