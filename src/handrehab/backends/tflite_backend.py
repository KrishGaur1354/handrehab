"""TFLite two-model pipeline on CPU (XNNPACK) or on the Coral Edge TPU.

CPU: uses the FP16-weight palm/landmark models extracted from hand_landmarker.task (no conversion needed).
Coral: needs full-INT8, edgetpu_compiler-compiled models; build them with scripts/build_coral_models.sh.
Pre/post-processing is shared with the Hailo back-end in `blaze.py`.
"""
from __future__ import annotations

from .. import models
from .blaze import BlazeHandTracker
from .engines import TFLiteEngine


class TFLiteTracker(BlazeHandTracker):
    def __init__(self, palm_model=None, landmark_model=None, edgetpu: bool = False, threads: int = 4, **kw):
        if edgetpu:
            landmark_model = landmark_model or models.CORAL_LANDMARK
            if palm_model is None:
                # Hybrid: if no Edge TPU palm detector exists, run the float one on the CPU. With the tracking
                # shortcut it only runs when the hand is lost; the per-frame landmark model stays on the TPU.
                palm_model = models.CORAL_PALM if models.CORAL_PALM.exists() else models.ensure_cpu_models()[0]
        elif palm_model is None or landmark_model is None:
            cpu_palm, cpu_landmark = models.ensure_cpu_models()
            palm_model, landmark_model = palm_model or cpu_palm, landmark_model or cpu_landmark
        self.model_paths = {"palm": str(palm_model), "landmark": str(landmark_model)}
        palm = TFLiteEngine(palm_model, threads=threads, edgetpu=edgetpu)
        landmark = TFLiteEngine(landmark_model, threads=threads, edgetpu=edgetpu)
        if landmark.quantized and "min_presence" not in kw:
            # A mis-calibrated INT8 landmark model returns presence ~0.50 with garbage landmarks; real hands
            # score 0.9+ on the float model. Demand more confidence before accepting a quantised result.
            kw["min_presence"] = 0.6
        super().__init__(palm, landmark, **kw)
        if landmark.on_edgetpu:
            # Coral safety net: unreliable INT8 results are re-checked on the float CPU landmark model.
            cpu_landmark = models.ensure_cpu_models()[1]
            self.fallback_landmark = TFLiteEngine(cpu_landmark, threads=threads)
            self.model_paths["landmark_fallback"] = str(cpu_landmark)
        self.name = "coral-edgetpu" if edgetpu else "tflite-cpu"
        self.runtime = palm.runtime
        self.placement = {"palm": "edgetpu" if palm.on_edgetpu else "cpu",
                          "landmark": "edgetpu" if landmark.on_edgetpu else "cpu"}
