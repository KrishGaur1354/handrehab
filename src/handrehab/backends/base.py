"""Tracker interface: every back-end (CPU, Coral, Hailo, synthetic) implements this."""
from __future__ import annotations

from ..landmarks import HandFrame


class HandTracker:
    name = "base"

    def process(self, frame_bgr, t: float) -> HandFrame:
        """Run palm detection + landmarks on one BGR frame and return a HandFrame."""
        raise NotImplementedError

    def select_hand(self, handedness: str) -> None:
        """Request a preferred hand when the backend can detect more than one."""
        if handedness not in ("left", "right"):
            raise ValueError("handedness must be 'left' or 'right'")

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
