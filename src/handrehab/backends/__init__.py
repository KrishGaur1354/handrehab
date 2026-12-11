from .base import HandTracker

BACKENDS = {
    "mediapipe": "MediaPipe Tasks (CPU reference)",
    "tflite": "Two-stage TFLite (CPU, XNNPACK)",
    "coral": "Two-stage on Coral Edge TPU (INT8)",
    "hailo": "Two-stage on Hailo-8 (HEF)",
    "synthetic": "Synthetic hand (no camera, tests)",
}


def create_tracker(name: str, **kw) -> HandTracker:
    """Factory: 'synthetic', 'mediapipe', 'tflite', 'coral', 'hailo'. Unknown keyword arguments that a
    back-end does not take are ignored, so callers can pass one option set for every back-end."""
    kw = {k: v for k, v in kw.items() if v is not None}
    if name == "synthetic":
        from .synthetic import SyntheticTracker
        return SyntheticTracker(**_only(kw, "hz", "mode", "noise", "dropout", "slowdown", "seed"))
    if name == "mediapipe":
        from .mediapipe_cpu import MediaPipeCPU
        return MediaPipeCPU(**_only(kw, "model_path", "min_det", "min_track", "num_hands"))
    if name in ("tflite", "coral"):
        from .tflite_backend import TFLiteTracker
        return TFLiteTracker(edgetpu=(name == "coral"),
                             **_only(kw, "palm_model", "landmark_model", "threads", "outputs_are_logits"))
    if name == "hailo":
        from .hailo_backend import HailoTracker
        return HailoTracker(**_only(kw, "palm_hef", "landmark_hef", "outputs_are_logits", "threads"))
    raise ValueError(f"unknown backend {name!r}")


def _only(kw: dict, *names: str) -> dict:
    return {k: kw[k] for k in names if k in kw}
