"""Hand landmark indices (MediaPipe 21-point layout) and geometry helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
RING_TIP = 16
LITTLE_TIP = 20
FINGERTIPS = {"index": INDEX_TIP, "middle": MIDDLE_TIP, "ring": RING_TIP, "little": LITTLE_TIP}


@dataclass
class HandFrame:
    """One tracker output. `points` is (21, 3): image-normalised x, y and relative z."""
    t: float                      # timestamp, seconds
    points: Optional[np.ndarray]  # None if no hand found
    score: float = 0.0            # hand presence confidence 0..1
    handedness: str = "unknown"   # "left" / "right" / "unknown"
    # Per-stage latency in ms, e.g. {"detect_ms": .., "landmark_ms": .., "prepost_ms": ..}.
    timings: Dict[str, float] = field(default_factory=dict)
    # True when the palm detector ran on this frame, False when the ROI came from tracking, None if unknown.
    detector_ran: Optional[bool] = None
    # Hand ROI corners (4, 2) in image-normalised coordinates, for overlays; None if unknown.
    roi: Optional[np.ndarray] = None


def palm_length(p: np.ndarray) -> float:
    """Wrist to middle-finger MCP distance; removes hand-size / camera-distance effects."""
    return float(np.linalg.norm(p[MIDDLE_MCP, :2] - p[WRIST, :2]))


def norm_dist(p: np.ndarray, a: int, b: int) -> float:
    """Distance between two landmarks divided by palm length (2D)."""
    pl = palm_length(p)
    if pl < 1e-6:
        return float("nan")
    return float(np.linalg.norm(p[a, :2] - p[b, :2]) / pl)


def tap_signal(p: np.ndarray) -> float:
    """Thumb-tip to index-tip distance, palm-normalised."""
    return norm_dist(p, THUMB_TIP, INDEX_TIP)


def openness(p: np.ndarray) -> float:
    """Mean fingertip-to-wrist distance over palm length: small for a fist, large when open."""
    return float(np.mean([norm_dist(p, t, WRIST) for t in FINGERTIPS.values()]))
