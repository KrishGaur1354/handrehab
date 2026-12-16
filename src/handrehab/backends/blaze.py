"""Two-stage hand pipeline (BlazePalm detector -> rotated ROI -> hand-landmark model) with a tracking shortcut.

This is the project's own implementation of the pipeline drawn on the Architecture slide. It is runtime-agnostic:
an *engine* turns one float32 HxWx3 RGB image in [0, 1] into the model's raw output tensors. The TFLite CPU,
Coral Edge TPU and Hailo-8 back-ends differ only in their engines, so every accelerator runs identical
pre-processing, anchor decoding, NMS, ROI geometry and post-processing and their results are comparable.

Geometry follows the published MediaPipe Hands graphs (SSD anchors, weighted NMS, palm ROI scale 2.6 /
shift -0.5, landmark ROI scale 2.0 / shift -0.1), re-implemented here in NumPy + OpenCV.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..landmarks import HandFrame
from .base import HandTracker

PALM_SIZE = 192
LANDMARK_SIZE = 224
NUM_KEYPOINTS = 7


# --------------------------------------------------------------------------- anchors and decoding
def ssd_anchors(size: int = PALM_SIZE, strides: Sequence[int] = (8, 16, 16, 16),
                anchors_per_layer: int = 2) -> np.ndarray:
    """Anchor centres (N, 2) for the palm detector. Layers sharing a stride are merged, as in MediaPipe's
    SsdAnchorsCalculator with fixed_anchor_size: 24*24*2 + 12*12*6 = 2016 anchors for a 192 input."""
    out, i = [], 0
    while i < len(strides):
        stride, per_cell = strides[i], 0
        while i < len(strides) and strides[i] == stride:
            per_cell += anchors_per_layer
            i += 1
        grid = math.ceil(size / stride)
        ys, xs = np.meshgrid((np.arange(grid) + 0.5) / grid, (np.arange(grid) + 0.5) / grid, indexing="ij")
        centres = np.stack([xs, ys], -1).reshape(-1, 1, 2)
        out.append(np.repeat(centres, per_cell, axis=1).reshape(-1, 2))
    return np.concatenate(out).astype(np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


def split_palm_outputs(outputs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Return raw boxes (N, 18) and raw scores (N,) from any output layout.

    TFLite gives two tensors (1, 2016, 18) and (1, 2016, 1). A Hailo HEF typically gives four per-scale
    tensors, e.g. (24, 24, 36), (12, 12, 108), (24, 24, 2), (12, 12, 6). Box tensors have a channel count
    divisible by 18; per-scale pieces are ordered from the finest grid (most cells) to the coarsest.
    """
    boxes, scores = [], []
    for out in outputs:
        out = np.asarray(out, dtype=np.float32)
        channels = out.shape[-1]
        cells = out.size // channels
        if channels % 18 == 0:
            boxes.append((cells, out.reshape(-1, 18)))
        else:
            scores.append((cells, out.reshape(-1)))
    if not boxes or not scores:
        raise ValueError(f"unexpected palm outputs: {[np.shape(o) for o in outputs]}")
    boxes.sort(key=lambda item: -item[0])
    scores.sort(key=lambda item: -item[0])
    return (np.concatenate([b for _, b in boxes]), np.concatenate([s for _, s in scores]))


def decode_palms(raw_boxes: np.ndarray, raw_scores: np.ndarray, anchors: np.ndarray,
                 size: int = PALM_SIZE, min_score: float = 0.5):
    """Decode anchor-relative regressions. Returns scores (K,), boxes (K, 4) as xc, yc, w, h and
    keypoints (K, 7, 2); all in letterboxed-input normalised coordinates."""
    if raw_boxes.shape[0] != anchors.shape[0]:
        raise ValueError(f"{raw_boxes.shape[0]} box rows for {anchors.shape[0]} anchors")
    scores = sigmoid(raw_scores.astype(np.float32))
    keep = scores >= min_score
    raw = raw_boxes[keep] / float(size)
    anc = anchors[keep]
    boxes = np.empty((raw.shape[0], 4), np.float32)
    boxes[:, :2] = raw[:, :2] + anc
    boxes[:, 2:] = raw[:, 2:4]
    kps = raw[:, 4:4 + 2 * NUM_KEYPOINTS].reshape(-1, NUM_KEYPOINTS, 2) + anc[:, None, :]
    return scores[keep], boxes, kps


def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    def corners(b):
        return b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2, b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2
    ax0, ay0, ax1, ay1 = corners(box)
    bx0, by0, bx1, by1 = corners(others)
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    union = box[2] * box[3] + others[:, 2] * others[:, 3] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def weighted_nms(scores, boxes, kps, iou_thresh: float = 0.3, max_out: int = 2):
    """MediaPipe-style weighted NMS: overlapping candidates are blended by score instead of discarded."""
    order = np.argsort(-scores)
    scores, boxes, kps = scores[order], boxes[order], kps[order]
    remaining = np.arange(len(scores))
    out = []
    while remaining.size and len(out) < max_out:
        best = remaining[0]
        overlap = _iou(boxes[best], boxes[remaining]) > iou_thresh
        group = remaining[overlap]
        w = scores[group][:, None]
        out.append((float(scores[best]), (boxes[group] * w).sum(0) / w.sum(),
                    (kps[group] * w[:, :, None]).sum(0) / w.sum()))
        remaining = remaining[~overlap]
    return out


# --------------------------------------------------------------------------- ROI geometry
@dataclass
class Roi:
    """Square, rotated hand region in image pixels. rotation in radians (image y axis points down)."""
    cx: float
    cy: float
    size: float
    rotation: float

    def crop_to_image(self, out: int) -> np.ndarray:
        """2x3 affine mapping crop pixel (u, v) -> image pixel (x, y)."""
        c, s, a = math.cos(self.rotation), math.sin(self.rotation), self.size
        return np.array([[a * c / out, -a * s / out, self.cx - a / 2 * c + a / 2 * s],
                         [a * s / out, a * c / out, self.cy - a / 2 * s - a / 2 * c]], np.float64)

    def corners(self) -> np.ndarray:
        m = self.crop_to_image(1)
        unit = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], np.float64)
        return unit @ m.T


def _normalize_radians(angle: float) -> float:
    return angle - 2 * math.pi * math.floor((angle + math.pi) / (2 * math.pi))


def _rotation(p0, p1, target: float = math.pi / 2) -> float:
    return _normalize_radians(target - math.atan2(-(p1[1] - p0[1]), p1[0] - p0[0]))


def _transform(cx, cy, w, h, rotation, scale: float, shift_y: float) -> Roi:
    """RectTransformation with shift_x = 0 and square_long = True, in pixel units."""
    cx += -h * shift_y * math.sin(rotation)
    cy += h * shift_y * math.cos(rotation)
    return Roi(cx, cy, max(w, h) * scale, rotation)


def palm_to_roi(box, kps, width: int, height: int) -> Roi:
    """Palm box + keypoints (image-normalised) -> hand ROI. Keypoint 0 = wrist, 2 = middle-finger MCP."""
    xy = np.asarray(kps) * (width, height)
    rotation = _rotation(xy[0], xy[2])
    return _transform(box[0] * width, box[1] * height, box[2] * width, box[3] * height, rotation,
                      scale=2.6, shift_y=-0.5)


_PARTIAL = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]


def landmarks_to_roi(points_px: np.ndarray) -> Roi:
    """Next-frame ROI from the current landmarks (the tracking shortcut). points_px: (21, >=2) in pixels."""
    pts = np.asarray(points_px, np.float64)[:, :2]
    p1 = ((pts[5] + pts[13]) / 2 + pts[9]) / 2
    rotation = _rotation(pts[0], p1)
    part = pts[_PARTIAL]
    centre = (part.min(0) + part.max(0)) / 2
    c, s = math.cos(-rotation), math.sin(-rotation)
    d = part - centre
    proj = np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], 1)
    lo, hi = proj.min(0), proj.max(0)
    pc = (lo + hi) / 2
    cr, sr = math.cos(rotation), math.sin(rotation)
    cx = pc[0] * cr - pc[1] * sr + centre[0]
    cy = pc[0] * sr + pc[1] * cr + centre[1]
    w, h = hi - lo
    return _transform(cx, cy, w, h, rotation, scale=2.0, shift_y=-0.1)


# --------------------------------------------------------------------------- image ops
def letterbox(rgb: np.ndarray, size: int = PALM_SIZE):
    """Resize keeping aspect ratio and zero-pad to size x size. Returns float image in [0, 1] and the
    (pad_x, pad_y, scale_x, scale_y) needed to map normalised outputs back to the original frame."""
    import cv2
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = np.zeros((size, size, 3), np.float32)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR) / 255.0
    return canvas, (px / size, py / size, nw / size, nh / size)


def crop_roi(rgb: np.ndarray, roi: Roi, size: int = LANDMARK_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    import cv2
    m = roi.crop_to_image(size)
    inv = cv2.invertAffineTransform(m)
    crop = cv2.warpAffine(rgb, inv, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return crop.astype(np.float32) / 255.0, m


def split_landmark_outputs(outputs: Sequence[np.ndarray]):
    """Return (screen landmarks (21, 3) in crop pixels, presence raw, handedness raw).

    Two 63-value outputs exist: screen landmarks (crop pixels, values ~0-224) and world landmarks (metres,
    values ~0.1); the larger-magnitude one is the screen set. Scalars keep the engine's (name-sorted) order:
    presence first, handedness second, which matches both the TFLite and Hailo Model Zoo exports."""
    vectors = [np.asarray(o, np.float32).reshape(-1) for o in outputs if np.size(o) == 63]
    scalars = [float(np.asarray(o).reshape(-1)[0]) for o in outputs if np.size(o) == 1]
    if not vectors or len(scalars) < 2:
        raise ValueError(f"unexpected landmark outputs: {[np.shape(o) for o in outputs]}")
    screen = max(vectors, key=lambda v: float(np.abs(v).mean()))
    return screen.reshape(21, 3), scalars[0], scalars[1]


# --------------------------------------------------------------------------- tracker
class BlazeHandTracker(HandTracker):
    """HandTracker that runs the two-stage pipeline on any pair of engines.

    An engine is any object with `run(image_float01_hwc) -> list[np.ndarray]` and optional `close()`.
    """
    name = "blaze"

    def __init__(self, palm_engine, landmark_engine, min_detection: float = 0.5, min_presence: float = 0.5,
                 max_hands: int = 2, outputs_are_logits: bool = False, handedness_flip: bool = False):
        self.palm, self.landmark = palm_engine, landmark_engine
        self.min_detection, self.min_presence, self.max_hands = min_detection, min_presence, max_hands
        self.outputs_are_logits = outputs_are_logits
        self.handedness_flip = handedness_flip
        self.anchors = ssd_anchors()
        self._roi: Optional[Roi] = None
        self._preferred: Optional[str] = None
        self.frames = self.detector_runs = 0
        self.tracking = True   # False = run the palm detector on every frame (ablation / worst case)
        # Handedness hysteresis: while a hand is tracked its label only changes after FLIP_FRAMES consecutive,
        # confident disagreements. A quantised (INT8) handedness head flickers; without this, one bad frame
        # dropped tracking and re-ran the palm detector (12-19 % of frames on the Pi 4 + Coral).
        self.flip_frames, self.flip_confidence = 8, 0.8
        # Optional safety net for an unreliable (INT8 / Edge TPU) landmark model: when its result for a ROI is
        # not trustworthy, the same crop is re-run on a float CPU landmark engine for that frame only.
        self.fallback_landmark = None
        self.fallback_below = 0.8
        self.fallback_frames = 0
        self._retired_landmark = None
        self._side: Optional[str] = None
        self._flip_count = 0
        self.handedness_flips_suppressed = 0

    def use_precise_landmarks(self) -> None:
        """Run the float fallback model on every frame, for exercises that compare neighbouring fingertips.

        Switching between the INT8 and float models from frame to frame moves the fingertips enough to change
        which one is nearest to the thumb. No effect when there is no fallback model (CPU, Hailo)."""
        if self.fallback_landmark is None:
            return
        self._retired_landmark = self.landmark
        self.landmark, self.fallback_landmark = self.fallback_landmark, None
        self.min_presence = 0.5
        placement = getattr(self, "placement", None)
        if placement:
            self.placement = dict(placement, landmark="cpu")

    def select_hand(self, handedness: str) -> None:
        super().select_hand(handedness)
        self._preferred = handedness
        self._roi = None

    def reset(self) -> None:
        self._roi = None
        self._side, self._flip_count = None, 0

    # -- stages
    def _detect(self, rgb) -> List[Roi]:
        h, w = rgb.shape[:2]
        inp, (px, py, sx, sy) = letterbox(rgb)
        t0 = time.perf_counter()
        raw = self.palm.run(inp)
        self._t["detect_ms"] += (time.perf_counter() - t0) * 1000
        boxes_raw, scores_raw = split_palm_outputs(raw)
        scores, boxes, kps = decode_palms(boxes_raw, scores_raw, self.anchors, min_score=self.min_detection)
        rois = []
        for _score, box, kp in weighted_nms(scores, boxes, kps, max_out=self.max_hands):
            box = np.array([(box[0] - px) / sx, (box[1] - py) / sy, box[2] / sx, box[3] / sy])
            kp = np.stack([(kp[:, 0] - px) / sx, (kp[:, 1] - py) / sy], 1)
            rois.append(palm_to_roi(box, kp, w, h))
        return rois

    def _landmarks(self, rgb, roi: Roi, engine=None):
        crop, m = crop_roi(rgb, roi)
        t0 = time.perf_counter()
        raw = (engine or self.landmark).run(crop)
        self._t["landmark_ms"] += (time.perf_counter() - t0) * 1000
        lm, presence, handed = split_landmark_outputs(raw)
        if self.outputs_are_logits:
            presence, handed = float(sigmoid(presence)), float(sigmoid(handed))
        # The handedness head scores "right" in MediaPipe Tasks' label convention: with this mapping our labels
        # match MediaPipe's on the same unmirrored frame (verified with `handrehab parity` on sample images).
        is_left = (handed <= 0.5) != self.handedness_flip
        xy = np.c_[lm[:, :2], np.ones(21)] @ m.T
        h, w = rgb.shape[:2]
        pts = np.empty((21, 3), np.float32)
        pts[:, 0], pts[:, 1] = xy[:, 0] / w, xy[:, 1] / h
        pts[:, 2] = lm[:, 2] * roi.size / LANDMARK_SIZE / w
        return pts, xy, presence, "left" if is_left else "right", roi, float(handed)

    def process(self, frame_bgr, t: float) -> HandFrame:
        import cv2
        start = time.perf_counter()
        self._t = {"detect_ms": 0.0, "landmark_ms": 0.0}
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self.frames += 1
        detector_ran = self._roi is None or not self.tracking
        rois = self._detect(rgb) if detector_ran else [self._roi]
        if detector_ran:
            self.detector_runs += 1
        hands = []
        for roi in rois:
            pts, xy, presence, side, used, p_right = self._landmarks(rgb, roi)
            if self.fallback_landmark is not None and presence < self.fallback_below:
                # untrustworthy primary result: ask the float model about the same crop
                alt = self._landmarks(rgb, roi, self.fallback_landmark)
                if alt[2] > presence:
                    pts, xy, presence, side, used, p_right = alt
                    self.fallback_frames += 1
                    self._t["fallback"] = 1.0
            if presence >= self.min_presence:
                hands.append([pts, xy, presence, side, used, p_right])
        chosen = None
        if hands:
            preferred = [hnd for hnd in hands if hnd[3] == self._preferred]
            chosen = max(preferred or hands, key=lambda hnd: hnd[2])
        if chosen is None:
            self._side, self._flip_count = None, 0
        elif detector_ran or self._side is None:
            self._side, self._flip_count = chosen[3], 0          # fresh detection: take the label as given
        elif chosen[3] != self._side:
            p_right = chosen[5] if not self.handedness_flip else 1.0 - chosen[5]
            confident = p_right >= self.flip_confidence if chosen[3] == "right" else p_right <= 1 - self.flip_confidence
            self._flip_count = self._flip_count + 1 if confident else self._flip_count
            if self._flip_count >= self.flip_frames:
                self._side, self._flip_count = chosen[3], 0      # sustained, confident change: accept it
            else:
                chosen[3] = self._side                            # a flicker: keep the tracked hand's label
                self.handedness_flips_suppressed += 1
        else:
            self._flip_count = 0
        # Keep tracking only the hand we want; otherwise force the detector on the next frame.
        if chosen is not None and (self._preferred is None or chosen[3] == self._preferred):
            self._roi = landmarks_to_roi(chosen[1])
        else:
            self._roi = None
        total = (time.perf_counter() - start) * 1000
        self._t.setdefault("fallback", 0.0)
        timings = dict(self._t, prepost_ms=max(total - self._t["detect_ms"] - self._t["landmark_ms"], 0.0),
                       tracker_ms=total)
        if chosen is None:
            return HandFrame(t=t, points=None, score=0.0, timings=timings, detector_ran=detector_ran)
        pts, _xy, presence, side, used, _p = chosen
        corners = used.corners() / (w, h)
        return HandFrame(t=t, points=pts, score=presence, handedness=side, timings=timings,
                         detector_ran=detector_ran, roi=corners.astype(np.float32))

    def accelerator_telemetry(self) -> dict:
        probe = getattr(self.palm, "telemetry", None)
        return probe() if probe else {}

    def close(self) -> None:
        for engine in (self.palm, self.landmark, self.fallback_landmark, self._retired_landmark):
            closer = getattr(engine, "close", None)
            if closer:
                closer()
