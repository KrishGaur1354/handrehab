"""Capture INT8 calibration crops for the Coral hand-landmark model from the real camera and room.

Why: the first Coral build was calibrated on augmented studio photos. In a dim, cluttered room its INT8
landmark model returned presence ~0.50 with landmarks off by ~0.45 palm lengths. Calibrating on crops from
the deployment camera fixes the activation ranges.

Privacy: only the 224x224 rotated hand crops the landmark model sees are kept (as one .npy inside a zip),
never full frames or video. Crops can include whatever is directly behind the hand.

  python tools/capture_coral_calibration.py --source 0 --count 300
  -> build/coral_colab/coral_landmark_inputs.zip   (upload this to tools/coral_colab_v2.ipynb)

While it runs, move the hand slowly through everything the exercises use: open, fist, thumb-index taps,
thumb to each fingertip; near and far from the camera; tilted; palm and back of hand; both hands if both
will be used.
"""
from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handrehab import models  # noqa: E402
from handrehab.backends import create_tracker  # noqa: E402
from handrehab.backends.blaze import LANDMARK_SIZE  # noqa: E402
from handrehab.camera import frames  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index, 'pi', or a video file")
    ap.add_argument("--count", type=int, default=300, help="crops to collect")
    ap.add_argument("--every", type=int, default=3, help="keep every Nth tracked frame (variety)")
    ap.add_argument("--seconds", type=float, default=120.0, help="stop after this long regardless")
    ap.add_argument("--out", default="build/coral_colab/coral_landmark_inputs.zip")
    ap.add_argument("--extra", default="build/coral_colab/coral_inputs.zip",
                    help="earlier inputs zip whose crops are mixed in (skipped if missing)")
    a = ap.parse_args()

    crops, seen = [], 0
    tracker = create_tracker("tflite")          # float reference model: crops come from good ROIs
    gen = frames(a.source)
    start = time.time()
    print("Move your hand slowly through all the exercises (Ctrl+C to stop early)...")
    try:
        for i, (_t, img) in enumerate(gen):
            hf = tracker.process(img, i / 30.0)
            if hf.roi is None or hf.points is None or hf.score < 0.9:
                continue
            seen += 1
            if seen % a.every:
                continue
            h, w = img.shape[:2]
            src = (hf.roi[:3] * (w, h)).astype(np.float32)
            dst = np.float32([[0, 0], [LANDMARK_SIZE, 0], [LANDMARK_SIZE, LANDMARK_SIZE]])
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            crops.append(cv2.warpAffine(rgb, cv2.getAffineTransform(src, dst), (LANDMARK_SIZE, LANDMARK_SIZE)))
            print(f"\r  {len(crops)}/{a.count} hand crops", end="", flush=True)
            if len(crops) >= a.count or time.time() - start > a.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        gen.close()                               # camera off as soon as capture ends
        tracker.close()
    print()
    if len(crops) < 50:
        sys.exit(f"only {len(crops)} crops; keep the hand in view and try again")
    allcrops = np.stack(crops).astype(np.uint8)
    held_out = np.zeros(len(allcrops), bool)
    held_out[::5] = True                          # every 5th crop is kept OUT of calibration, for evaluation
    real, evaluation = allcrops[~held_out], allcrops[held_out]
    mixed = real
    extra = Path(a.extra)
    if extra.exists():
        with zipfile.ZipFile(extra) as z:
            if "landmark_calib_uint8.npy" in z.namelist():
                old = np.load(io.BytesIO(z.read("landmark_calib_uint8.npy")))
                mixed = np.concatenate([real, old[: len(real) // 3]])   # mostly real crops, some variety
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, arr in (("landmark_calib_uint8.npy", mixed), ("landmark_eval_uint8.npy", evaluation)):
            buf = io.BytesIO()
            np.save(buf, arr)
            z.writestr(name, buf.getvalue())
        z.write(models.CPU_LANDMARK if models.CPU_LANDMARK.exists() else models.ensure_cpu_models()[1],
                "hand_landmark_lite.tflite")
    print(f"{len(real)} real crops (+{len(mixed) - len(real)} earlier) -> {out} "
          f"({out.stat().st_size / 2**20:.1f} MB). Camera released.")


if __name__ == "__main__":
    main()
