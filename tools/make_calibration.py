"""Representative datasets for INT8 post-training quantisation (Coral / Hailo).

Uses the project's own FP pipeline on a video or image folder so the calibration data is exactly what each
model sees at run time:
  palm_calib.npy      (N, 192, 192, 3) letterboxed full frames, float32 in [0, 1]
  landmark_calib.npy  (N, 224, 224, 3) rotated hand crops from the tracking ROI, float32 in [0, 1]

  python tools/make_calibration.py clip.mp4 --out build/coral --count 200
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np

from handrehab.backends import create_tracker
from handrehab.backends.blaze import LANDMARK_SIZE, letterbox
from handrehab.camera import frames


def iterate(source: str):
    if Path(source).is_dir():
        for path in sorted(glob.glob(str(Path(source) / "*"))):
            img = cv2.imread(path)
            if img is not None:
                yield img
        return
    gen = frames(source)
    try:
        for _t, img in gen:
            yield img
    finally:
        gen.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="video file or image folder with hands in the expected setting")
    ap.add_argument("--out", default="build/calibration")
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--stride", type=int, default=3, help="use every Nth frame for variety")
    a = ap.parse_args()

    palms, crops = [], []
    with create_tracker("tflite") as tracker:
        for i, img in enumerate(iterate(a.source)):
            if i % a.stride:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if len(palms) < a.count:
                palms.append(letterbox(rgb)[0])
            tracker.reset()                       # force the detector so every crop comes from a fresh ROI
            hf = tracker.process(img, i / 30.0)
            if hf.roi is not None and len(crops) < a.count:
                h, w = rgb.shape[:2]
                src = (hf.roi[:3] * (w, h)).astype(np.float32)
                dst = np.float32([[0, 0], [LANDMARK_SIZE, 0], [LANDMARK_SIZE, LANDMARK_SIZE]])
                crop = cv2.warpAffine(rgb, cv2.getAffineTransform(src, dst), (LANDMARK_SIZE, LANDMARK_SIZE))
                crops.append(crop.astype(np.float32) / 255.0)
            if len(palms) >= a.count and len(crops) >= a.count:
                break
    if not crops:
        raise SystemExit("no hands found in the calibration source")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "palm_calib.npy", np.stack(palms).astype(np.float32))
    np.save(out / "landmark_calib.npy", np.stack(crops).astype(np.float32))
    print(f"palm: {len(palms)} frames, landmark: {len(crops)} crops -> {out}")


if __name__ == "__main__":
    main()
