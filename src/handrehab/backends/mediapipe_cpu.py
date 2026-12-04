"""MediaPipe Hand Landmarker (Tasks API) on CPU. Dev back-end on a PC and CPU baseline on Pi 4/5.

Needs models/hand_landmarker.task (see README).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..landmarks import HandFrame
from .base import HandTracker

DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "models" / "hand_landmarker.task"


class MediaPipeCPU(HandTracker):
    name = "mediapipe-cpu"

    def __init__(self, model_path: str = str(DEFAULT_MODEL), min_det: float = 0.5,
                 min_track: float = 0.5, num_hands: int = 2):
        from mediapipe.tasks.python import BaseOptions, vision  # lazy: core package works without it
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} missing; download hand_landmarker.task (see README)")
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_hands=num_hands,
            min_hand_detection_confidence=min_det, min_tracking_confidence=min_track)
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._last_ms = -1
        self._preferred_hand = None

    def select_hand(self, handedness: str) -> None:
        super().select_hand(handedness)
        self._preferred_hand = handedness

    def process(self, frame_bgr, t: float) -> HandFrame:
        import time

        import cv2
        import mediapipe as mp
        start = time.perf_counter()
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))
        ms = max(int(t * 1000), self._last_ms + 1)          # timestamps must increase
        self._last_ms = ms
        res = self._lm.detect_for_video(img, ms)
        # The Tasks graph is opaque: detector and landmark time cannot be separated, only the total.
        timings = {"tracker_ms": (time.perf_counter() - start) * 1000}
        if not res.hand_landmarks:
            return HandFrame(t=t, points=None, timings=timings)
        candidates = []
        for points, categories in zip(res.hand_landmarks, res.handedness):
            cls = categories[0]
            # Tasks API labels map to the subject's hands for an unmirrored input.
            # A horizontally mirrored input reverses these labels.
            label = cls.category_name.lower()
            hand = label if label in ("left", "right") else "unknown"
            candidates.append((hand, points, float(cls.score)))
        selected = next((item for item in candidates if item[0] == self._preferred_hand), None) \
            if self._preferred_hand else None
        # Return the best available hand even when the requested side is absent.
        # The runner suppresses counting for the wrong side but can show it in the UI.
        hand, points, score = selected or candidates[0]
        pts = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)
        return HandFrame(t=t, points=pts, score=score, handedness=hand, timings=timings)

    def close(self) -> None:
        self._lm.close()
