"""Back-end parity: how far apart two back-ends' landmarks are on identical frames.

Answers the proposal's "INT8 vs FP32 landmark error" and "tracking dropouts per finger" questions, e.g.
  handrehab parity --ref tflite --test coral --source clip.mp4      (INT8 Edge TPU vs FP32 CPU)
  handrehab parity --ref mediapipe --test tflite --source clip.mp4  (our pipeline vs Google's graph)

Error is the normalised mean error (NME): pixel distance divided by the reference palm length, so 0.05 means
5 % of the wrist-to-middle-knuckle distance. The exercise signal error shows what the difference does to counting.
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np

from .backends import create_tracker
from .camera import frames
from .landmarks import FINGERTIPS, openness, tap_signal

FINGERS = {"thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12],
           "ring": [13, 14, 15, 16], "little": [17, 18, 19, 20]}


def _frames(source: str, limit: int) -> Iterator[Tuple[float, np.ndarray]]:
    import cv2
    if any(ch in source for ch in "*?") or Path(source).is_dir():
        pattern = str(Path(source) / "*") if Path(source).is_dir() else source
        files = sorted(p for p in glob.glob(pattern) if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
        for i, path in enumerate(files[:limit]):
            img = cv2.imread(path)
            if img is not None:
                yield i / 30.0, img
        return
    gen = frames(source)
    try:
        for i, item in enumerate(gen):
            if i >= limit:
                break
            yield item
    finally:
        gen.close()


def compare(ref: str, test: str, source: str, limit: int = 600, hand: str = None, ref_kw=None,
            test_kw=None, still_repeats: int = 3) -> Dict:
    """Run both back-ends frame by frame. For a folder of still photos, each photo is fed `still_repeats`
    times with each tracker reset in between, so tracking does not carry over between unrelated images."""
    a = create_tracker(ref, **(ref_kw or {}))
    b = create_tracker(test, **(test_kw or {}))
    if hand:
        a.select_hand(hand)
        b.select_hand(hand)
    still = any(ch in source for ch in "*?") or Path(source).is_dir()
    stats = {"frames": 0, "both": 0, "ref_only": 0, "test_only": 0, "neither": 0, "handedness_agree": 0}
    nme: List[float] = []
    per_finger: Dict[str, List[float]] = {f: [] for f in FINGERS}
    tap_err: List[float] = []
    open_err: List[float] = []
    ref_drop = {f: 0 for f in FINGERTIPS}
    test_drop = {f: 0 for f in FINGERTIPS}
    t = 0.0
    try:
        for _t, img in _frames(source, limit):
            if still:
                for tracker in (a, b):
                    if hasattr(tracker, "reset"):
                        tracker.reset()
            for _ in range(still_repeats if still else 1):
                ra, rb = a.process(img, t), b.process(img, t)
                t += 1 / 30.0
            stats["frames"] += 1
            found = (ra.points is not None, rb.points is not None)
            key = {(True, True): "both", (True, False): "ref_only", (False, True): "test_only",
                   (False, False): "neither"}[found]
            stats[key] += 1
            if not all(found):
                continue
            h, w = img.shape[:2]
            pa, pb = ra.points[:, :2] * (w, h), rb.points[:, :2] * (w, h)
            palm = float(np.linalg.norm(pa[9] - pa[0])) or 1.0
            err = np.linalg.norm(pa - pb, axis=1) / palm
            nme.append(float(err.mean()))
            for finger, idx in FINGERS.items():
                per_finger[finger].append(float(err[idx].mean()))
            tap_err.append(abs(tap_signal(ra.points) - tap_signal(rb.points)))
            open_err.append(abs(openness(ra.points) - openness(rb.points)))
            stats["handedness_agree"] += ra.handedness == rb.handedness
            for name, tip in FINGERTIPS.items():   # a fingertip counts as lost if it leaves the frame
                for res, drop in ((ra, ref_drop), (rb, test_drop)):
                    x, y = res.points[tip, :2]
                    drop[name] += not (0 <= x <= 1 and 0 <= y <= 1)
    finally:
        a.close()
        b.close()
    both = max(stats["both"], 1)
    return {
        "ref": ref, "test": test, "source": source, **stats,
        "detection_agreement": (stats["both"] + stats["neither"]) / max(stats["frames"], 1),
        "handedness_agreement": stats["handedness_agree"] / both if stats["both"] else None,
        "nme_mean": float(np.mean(nme)) if nme else None, "nme_p95": float(np.percentile(nme, 95)) if nme else None,
        "nme_per_finger": {f: float(np.mean(v)) if v else None for f, v in per_finger.items()},
        "tap_signal_abs_err": float(np.mean(tap_err)) if tap_err else None,
        "openness_abs_err": float(np.mean(open_err)) if open_err else None,
        "fingertip_out_of_frame": {"ref": ref_drop, "test": test_drop},
    }
