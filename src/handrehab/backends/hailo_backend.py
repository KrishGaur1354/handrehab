"""Hailo-8 (Raspberry Pi 5 + AI HAT+) back-end.

Runs palm_detection_lite.hef and hand_landmark_lite.hef from the Hailo Model Zoo (scripts/get_hailo_models.sh)
through HailoRT's InferModel API, with the same pre/post-processing and ROI tracking as the TFLite back-ends.

Presence and handedness are read as probabilities, as in the .task models. If a HEF build outputs raw logits
instead, pass outputs_are_logits=True (`--logits` on the CLI); `handrehab parity --ref tflite --test hailo`
shows which is right.
"""
from __future__ import annotations

from .. import models
from .blaze import BlazeHandTracker
from .engines import HailoEngine


class HailoTracker(BlazeHandTracker):
    def __init__(self, palm_hef=None, landmark_hef=None, **kw):
        palm_hef = palm_hef or models.HAILO_PALM
        landmark_hef = landmark_hef or models.HAILO_LANDMARK
        self.model_paths = {"palm": str(palm_hef), "landmark": str(landmark_hef)}
        palm = HailoEngine(palm_hef)
        try:
            landmark = HailoEngine(landmark_hef)
        except Exception:
            palm.close()
            raise
        super().__init__(palm, landmark, **kw)
        self.name = "hailo8"
        self.runtime = "hailort"
