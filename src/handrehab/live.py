"""Live session engine: capture, hand tracking and exercise logic on a worker thread.

The UI only polls `snapshot()` and draws; it never blocks the vision loop, so the measured FPS is the
pipeline's, not the GUI's. The same engine drives practice, calibration and the live system monitor.
"""
from __future__ import annotations

import collections
import statistics
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .backends import create_tracker
from .camera import frames
from .exercises import make_exercise
from .filters import LandmarkSmoother
from .landmarks import HandFrame

_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
TIPS = (4, 8, 12, 16, 20)


def draw_overlay(cv2, img, hf: HandFrame, highlight=(4, 8)) -> None:
    """Skeleton, fingertips and the tracking ROI (amber = palm detector ran, teal = tracked from last frame)."""
    h, w = img.shape[:2]
    if hf.roi is not None:
        poly = (hf.roi * (w, h)).astype(np.int32).reshape(-1, 1, 2)
        color = (66, 185, 245) if hf.detector_ran else (180, 216, 79)
        cv2.polylines(img, [poly], True, color, 1, cv2.LINE_AA)
    if hf.points is None:
        return
    xy = [(int(p[0] * w), int(p[1] * h)) for p in hf.points]
    for a, b in _HAND_CONNECTIONS:
        cv2.line(img, xy[a], xy[b], (235, 235, 235), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(xy):
        r = 6 if i in TIPS else 3
        color = (180, 216, 79) if i in highlight else (255, 182, 108) if i in TIPS else (200, 200, 200)
        cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)
    if highlight and len(highlight) == 2:
        cv2.line(img, xy[highlight[0]], xy[highlight[1]], (180, 216, 79), 2, cv2.LINE_AA)


class LiveSession:
    """States: starting -> preview -> counting <-> paused -> finished (or error)."""

    def __init__(self, backend: str, source: str, exercise: str, hand: str, calibration=None,
                 smoothing: bool = True, backend_kw: Optional[Dict] = None, min_score: float = 0.5):
        self.backend, self.source, self.hand = backend, source, hand
        self.exercise_name, self.calibration = exercise, calibration
        self.backend_kw = backend_kw or {}
        self.smoother = LandmarkSmoother() if smoothing else None
        self.exercise = make_exercise(exercise, calibration)
        self.exercise.min_score = min_score
        self.state = "starting"
        self.error: Optional[str] = None
        self.tracker_name = backend
        self.placement = None          # e.g. {"palm": "cpu", "landmark": "edgetpu"} once the tracker loads
        self.model_paths: Dict = {}
        self.runtime: Optional[str] = None
        self.started_at = time.time()
        # Full per-frame log while counting: turns a practice session into a benchmark result ("demo" mode).
        self.frame_log: Dict[str, List] = {k: [] for k in (
            "t", "tracker_ms", "detect_ms", "landmark_ms", "prepost_ms", "logic_ms", "capture_ms",
            "detector_ran", "hand", "score")}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._counting = False
        self._paused = False
        self._active = 0.0            # counted seconds, excluding pauses
        self._last_tick: Optional[float] = None
        self.quality = {"no_hand_frames": 0, "wrong_hand_frames": 0, "low_confidence_frames": 0,
                        "accepted_frames": 0}
        self.signal = collections.deque(maxlen=480)     # (active t, value or None)
        self.perf = collections.deque(maxlen=900)       # per-frame performance records (~30 s at 30 FPS)
        self.recording: Optional[List[float]] = None    # calibration samples
        self._frame = None
        self._frame_id = 0
        self._captured_at = 0.0
        self._last_hf: Optional[HandFrame] = None
        self._status = ("info", "Starting camera and hand tracker...")
        self._accel = {}
        self._missing_since: Optional[float] = None   # debounce short tracking dropouts in the status line

    # ------------------------------------------------------------------ control
    def start(self) -> "LiveSession":
        self._thread = threading.Thread(target=self._run, name="live-session", daemon=True)
        self._thread.start()
        return self

    def begin_counting(self) -> None:
        with self._lock:
            self._counting, self._paused, self._last_tick = True, False, time.perf_counter()
            self.state = "counting"

    def pause(self, paused: bool) -> None:
        with self._lock:
            if self.state not in ("counting", "paused"):
                return
            self._tick_clock()
            if paused:
                # Movement during the pause is not observed; never complete a rep across it.
                self.exercise.cancel_partial()
            self._paused = paused
            self.state = "paused" if paused else "counting"

    def start_recording(self) -> None:
        with self._lock:
            self.recording = []

    def stop_recording(self) -> List[float]:
        with self._lock:
            values, self.recording = self.recording or [], None
        return values

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._tick_clock()
            self._counting = False
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout)
        if self.state != "error":
            self.state = "finished"

    def _tick_clock(self) -> None:
        now = time.perf_counter()
        if self._counting and not self._paused and self._last_tick is not None:
            self._active += now - self._last_tick
        self._last_tick = now

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        import cv2
        tracker = gen = None
        try:
            tracker = create_tracker(self.backend, **self.backend_kw)
            if self.exercise_name == "finger_sequence":
                precise = getattr(tracker, "use_precise_landmarks", None)
                if precise:
                    precise()
            self.tracker_name = tracker.name
            self.placement = getattr(tracker, "placement", None)
            self.model_paths = dict(getattr(tracker, "model_paths", {}) or {})
            self.runtime = getattr(tracker, "runtime", None)
            tracker.select_hand(self.hand)
            gen = frames(self.source)
            probe = getattr(tracker, "accelerator_telemetry", None)
            pace = not (self.source.isdigit() or self.source in ("pi", "synthetic"))   # play files at 30 FPS
            started, n = time.perf_counter(), 0
            with self._lock:
                self.state = "preview"
            last_probe = 0.0
            while not self._stop.is_set():
                c0 = time.perf_counter()
                try:
                    _src_t, img = next(gen)
                except StopIteration:
                    with self._lock:
                        self._status = ("warn", "The video ended.")
                        self.state = "ended"
                    break
                if pace:
                    n += 1
                    delay = started + n / 30.0 - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                captured = time.perf_counter()
                with self._lock:
                    self._tick_clock()
                    t = self._active
                    counting = self._counting and not self._paused
                    recording = self.recording is not None
                hf = tracker.process(img, captured - started)
                raw = hf
                hf = HandFrame(t=t, points=hf.points, score=hf.score, handedness=hf.handedness,
                               timings=hf.timings, detector_ran=hf.detector_ran, roi=hf.roi)
                if self.smoother is not None:
                    hf = self.smoother(hf)
                l0 = time.perf_counter()
                level, text = self._classify(hf, counting)
                value = None
                if hf.points is not None and level != "wrong":
                    value = self.exercise.signal(hf.points)
                if counting:
                    feed = hf if level in ("ok", "low") else HandFrame(t=t, points=None, score=hf.score)
                    with self._lock:
                        if self._counting and not self._paused:   # a pause may have landed mid-frame
                            self.exercise.update(feed)
                logic_ms = (time.perf_counter() - l0) * 1000
                draw_overlay(cv2, img, raw if self.smoother is None else hf,
                             highlight=(4, 8) if self.exercise_name == "finger_tap" else ())
                now = time.perf_counter()
                if probe and now - last_probe > 2.0:
                    last_probe = now
                    try:
                        self._accel = probe() or {}
                    except Exception:
                        self._accel = {}
                with self._lock:
                    self._frame, self._frame_id, self._captured_at = img, self._frame_id + 1, captured
                    self._last_hf = hf
                    self._status = (level, text)
                    if counting or self.state == "preview":
                        self.signal.append((t if counting else None, value))
                    if recording and value is not None:
                        self.recording.append(value)
                    rec = {"wall": now, "capture_ms": (captured - c0) * 1000,
                           "tracker_ms": hf.timings.get("tracker_ms", 0.0),
                           "detect_ms": hf.timings.get("detect_ms"),
                           "landmark_ms": hf.timings.get("landmark_ms"),
                           "prepost_ms": hf.timings.get("prepost_ms"),
                           "logic_ms": logic_ms, "detector_ran": hf.detector_ran}
                    self.perf.append(rec)
                    if counting:
                        log = self.frame_log
                        log["t"].append(round(t, 4))
                        for key in ("tracker_ms", "detect_ms", "landmark_ms", "prepost_ms", "logic_ms",
                                    "capture_ms"):
                            log[key].append(None if rec[key] is None else round(rec[key], 3))
                        log["detector_ran"].append(hf.detector_ran)
                        log["hand"].append(hf.points is not None)
                        log["score"].append(round(float(hf.score), 3))
        except Exception as exc:   # surfaced to the UI, which shows a friendly message
            with self._lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.state = "error"
        finally:
            if gen is not None:
                gen.close()
            if tracker is not None:
                tracker.close()

    def _classify(self, hf: HandFrame, counting: bool):
        hand = self.hand
        if hf.points is not None and hf.handedness in ("left", "right") and hf.handedness != hand:
            if counting:
                self.quality["wrong_hand_frames"] += 1
            return "wrong", f"I see your {hf.handedness} hand. Show your {hand} hand, or change the hand setting."
        if hf.points is None:
            if counting:
                self.quality["no_hand_frames"] += 1
            now = time.perf_counter()
            if self._missing_since is None:
                self._missing_since = now
            if now - self._missing_since < 0.3:       # a single dropped frame is normal; don't alarm the patient
                return "ok", f"Tracking your {hand} hand. Keep going at your own pace."
            return "none", f"I can't see your {hand} hand yet. Hold it fully inside the camera view."
        self._missing_since = None
        if hf.score < self.exercise.min_score:
            if counting:
                self.quality["low_confidence_frames"] += 1
            return "low", "Your hand is visible but hard to track. Move a little closer and hold steady."
        if counting:
            self.quality["accepted_frames"] += 1
        return "ok", f"Tracking your {hand} hand. Keep going at your own pace."

    # ------------------------------------------------------------------ reading
    def snapshot(self, since_frame: int = -1) -> Dict:
        with self._lock:
            self._tick_clock()
            ex = self.exercise
            snap = {"state": self.state, "error": self.error, "status": self._status, "count": ex.count,
                    "elapsed": self._active, "quality": dict(self.quality), "signal": list(self.signal),
                    "thresholds": ex.thresholds, "frame_id": self._frame_id, "captured_at": self._captured_at,
                    "tracker": self.tracker_name, "accel": dict(self._accel),
                    "last_cycle": ex.last_cycle, "hand": self._last_hf, "perf": self._perf_summary(),
                    "expected_finger": getattr(ex, "expected_finger", None),
                    "recording": None if self.recording is None else len(self.recording)}
            snap["frame"] = self._frame if self._frame_id != since_frame else None
        return snap

    def window_stats(self, seconds: float = 10.0) -> Dict:
        """Performance over the last `seconds` (for evidence captures; the live readout uses 2 s)."""
        with self._lock:
            return self._perf_summary(seconds)

    def _perf_summary(self, window_s: float = 2.0) -> Dict:
        recent = list(self.perf)
        if len(recent) < 2:
            return {}
        now = recent[-1]["wall"]
        window = [r for r in recent if now - r["wall"] <= window_s] or recent[-2:]
        span = window[-1]["wall"] - window[0]["wall"]

        def mean(key, rows=window):
            vals = [r[key] for r in rows if r.get(key) is not None]
            return statistics.fmean(vals) if vals else None

        ran = [r["detector_ran"] for r in window if r["detector_ran"] is not None]
        lat = sorted(r["tracker_ms"] for r in window)
        return {"window_s": round(span, 2), "frames": len(window),
                "fps": (len(window) - 1) / span if span > 0 else None, "tracker_ms": mean("tracker_ms"),
                "tracker_p95": lat[int(0.95 * (len(lat) - 1))] if lat else None,
                "detect_ms": mean("detect_ms", [r for r in window if r["detector_ran"]]),
                "landmark_ms": mean("landmark_ms"), "prepost_ms": mean("prepost_ms"),
                "logic_ms": mean("logic_ms"), "capture_ms": mean("capture_ms"),
                "detector_rate": statistics.fmean(map(bool, ran)) if ran else None}

    def result(self) -> Dict:
        m = self.exercise.metrics()
        m.update(self.quality)
        m["count"] = self.exercise.count
        m["backend"] = self.tracker_name
        m["active_s"] = self._active
        m["calibrated"] = self.calibration is not None
        m["smoothing"] = self.smoother is not None
        cycles = getattr(getattr(self.exercise, "counter", None), "cycles", None)
        if self.calibration is not None and cycles:
            # A repetition counts as full-range when it covers at least 70 % of the calibrated range.
            target = 0.7 * self.calibration.span
            in_range = sum(1 for c in cycles if c.amplitude >= target)
            m["in_range_reps"] = in_range
            m["in_range_pct"] = in_range / len(cycles)
        perf = self._perf_summary()
        m["fps"] = perf.get("fps")
        return m
