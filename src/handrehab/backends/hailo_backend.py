"""Hailo-8 (Raspberry Pi 5 + AI HAT+) back-end.

Runs palm_detection_lite.hef and hand_landmark_lite.hef from the Hailo Model Zoo (scripts/get_hailo_models.sh)
through HailoRT's InferModel API, with the same pre/post-processing and ROI tracking as the TFLite back-ends.

Presence and handedness are read as probabilities, as in the .task models. If a HEF build outputs raw logits
instead, pass outputs_are_logits=True (`--logits` on the CLI); `handrehab parity --ref tflite --test hailo`
shows which is right.
"""
from __future__ import annotations

from pathlib import Path

from .. import models
from .blaze import BlazeHandTracker
from .engines import HailoEngine


class HailoTracker(BlazeHandTracker):
    def __init__(self, palm_hef=None, landmark_hef=None, threads: int = 4, **kw):
        palm_hef = palm_hef or models.HAILO_PALM
        landmark_hef = landmark_hef or models.HAILO_LANDMARK
        if Path(palm_hef).exists():
            self.model_paths = {"palm": str(palm_hef), "landmark": str(landmark_hef)}
            palm = HailoEngine(palm_hef)
            palm_on = "hailo"
        else:
            # The Hailo Model Zoo ships hand_landmark_lite but no palm detector HEF: run the float palm
            # detector on the CPU (it only runs when the hand is lost) and the landmark model on the Hailo.
            from .engines import TFLiteEngine
            cpu_palm = models.ensure_cpu_models()[0]
            self.model_paths = {"palm": str(cpu_palm), "landmark": str(landmark_hef)}
            palm = TFLiteEngine(cpu_palm, threads=threads)
            palm_on = "cpu"
        try:
            landmark = HailoEngine(landmark_hef)
        except Exception:
            palm.close()
            raise
        super().__init__(palm, landmark, **kw)
        self.name = "hailo8"
        self.runtime = "hailort"
        self.placement = {"palm": palm_on, "landmark": "hailo"}
