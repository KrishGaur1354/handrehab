"""Model files: locations, extraction from the MediaPipe .task bundle, and content hashes.

The MediaPipe `hand_landmarker.task` file is a zip holding the two networks our own pipeline runs:
`hand_detector.tflite` (BlazePalm lite, 192x192) and `hand_landmarks_detector.tflite` (224x224).
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
TASK_PATH = MODELS_DIR / "hand_landmarker.task"

# Default file names per back-end. Override any of them from the command line.
CPU_PALM = MODELS_DIR / "palm_detection_lite.tflite"
CPU_LANDMARK = MODELS_DIR / "hand_landmark_lite.tflite"
CORAL_PALM = MODELS_DIR / "palm_detection_lite_int8_edgetpu.tflite"
CORAL_LANDMARK = MODELS_DIR / "hand_landmark_lite_int8_edgetpu.tflite"
HAILO_PALM = MODELS_DIR / "palm_detection_lite.hef"
HAILO_LANDMARK = MODELS_DIR / "hand_landmark_lite.hef"

_TASK_MEMBERS = {"hand_detector.tflite": CPU_PALM, "hand_landmarks_detector.tflite": CPU_LANDMARK}


def export_task_models(task: Path = TASK_PATH, out_dir: Path = MODELS_DIR, force: bool = False) -> Dict[str, Path]:
    """Extract the palm and landmark TFLite models from the .task bundle (idempotent)."""
    task = Path(task)
    if not task.exists():
        raise FileNotFoundError(f"{task} missing; download hand_landmarker.task first (see README)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    with zipfile.ZipFile(task) as bundle:
        for member, default_path in _TASK_MEMBERS.items():
            target = out_dir / default_path.name
            if force or not target.exists():
                target.write_bytes(bundle.read(member))
            written[member] = target
    return written


def ensure_cpu_models() -> tuple:
    if not (CPU_PALM.exists() and CPU_LANDMARK.exists()):
        export_task_models()
    return CPU_PALM, CPU_LANDMARK


def sha256(path, short: bool = True) -> Optional[str]:
    path = Path(path)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    text = digest.hexdigest()
    return text[:16] if short else text
