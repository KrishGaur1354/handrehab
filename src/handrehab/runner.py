"""Main loop shared by the live app and the benchmark."""
from __future__ import annotations

import statistics
import subprocess
import time
from typing import Dict, Optional

from .backends.base import HandTracker
from .camera import frames
from .exercises import Exercise
from .landmarks import HandFrame, openness, tap_signal

_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
    (9, 10), (10, 11), (11, 12), (9, 13),
    (13, 14), (14, 15), (15, 16), (13, 17),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


def _draw_hand(cv2, img, points) -> None:
    """Draw the 21 normalized hand landmarks for live detection feedback."""
    height, width = img.shape[:2]
    xy = [(int(p[0] * width), int(p[1] * height)) for p in points]
    for a, b in _HAND_CONNECTIONS:
        cv2.line(img, xy[a], xy[b], (70, 210, 90), 2, cv2.LINE_AA)
    for x, y in xy:
        cv2.circle(img, (x, y), 4, (40, 80, 255), -1, cv2.LINE_AA)


def cpu_temp_c() -> Optional[float]:
    """Pi SoC temperature via vcgencmd; None elsewhere."""
    try:
        out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, timeout=1).stdout
        return float(out.split("=")[1].split("'")[0])
    except Exception:
        return None


def peak_rss_mb() -> Optional[float]:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**20   # peak on Windows, current elsewhere
    except Exception:
        return None


def limit_cores(n: int) -> None:
    """Pin this process to the first n logical cores (Pi 4/5 have 4)."""
    import psutil
    p = psutil.Process()
    p.cpu_affinity(p.cpu_affinity()[:n])


def pi_estimate(m: Dict, slowdown: float, cores: int = 4, fps_target: float = 25.0,
                ram_mb: float = 1024.0) -> Dict:
    """Rough Pi projection: assumes per-frame CPU cost scales by `slowdown` (laptop core vs Pi core).
    Calibrate `slowdown` once by running the same command on the Pi. Not a measurement."""
    cost_ms = m["cpu_ms_per_frame"] * slowdown
    est_fps = min(fps_target, 1000.0 / cost_ms) if cost_ms else fps_target
    util = cost_ms * fps_target / 1000.0 / cores * 100           # % of all cores at the target FPS
    return {"est_pi_cpu_ms_per_frame": cost_ms, "est_pi_max_fps": 1000.0 / cost_ms if cost_ms else None,
            "est_pi_cpu_util_pct_at_target": util,
            "fits_fps_target": est_fps >= fps_target,
            "fits_ram": (m["peak_rss_mb"] or 0) <= ram_mb}


def throttled_flags() -> Optional[str]:
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True,
                              timeout=1).stdout.strip().split("=")[1]
    except Exception:
        return None


def run(tracker: HandTracker, exercise: Exercise, source: str, duration: float,
        show: bool = False, hand: Optional[str] = None) -> Dict:
    """Run `exercise` for `duration` seconds of source time. Returns metrics plus performance stats."""
    if duration <= 0:
        raise ValueError("duration must be greater than zero")
    if hand is not None:
        if hand not in ("left", "right"):
            raise ValueError("hand must be 'left' or 'right'")
        tracker.select_hand(hand)
    lat = []
    stages = {"detect_ms": [], "landmark_ms": [], "prepost_ms": []}
    detector_runs = 0
    n = 0
    frame_quality = {"no_hand_frames": 0, "wrong_hand_frames": 0,
                     "low_confidence_frames": 0, "accepted_frames": 0}
    cpu0 = time.process_time()
    start_wall = time.perf_counter()
    temp0 = cpu_temp_c()
    cv2 = None
    if show:
        import cv2  # noqa: F811
    try:
        for t, img in frames(source):
            t0 = time.perf_counter()
            hf = tracker.process(img, t)
            lat.append((time.perf_counter() - t0) * 1000)
            for key, values in stages.items():
                if key in hf.timings and (key != "detect_ms" or hf.detector_ran):
                    values.append(hf.timings[key])
            detector_runs += bool(hf.detector_ran)
            detected = hf
            mismatch = hand and hf.handedness in ("left", "right") and hf.handedness != hand
            if mismatch:
                frame_quality["wrong_hand_frames"] += 1
                hf = HandFrame(t=t, points=None, score=hf.score, handedness=detected.handedness)
            elif detected.points is None:
                frame_quality["no_hand_frames"] += 1
            elif detected.score < exercise.min_score:
                frame_quality["low_confidence_frames"] += 1
            else:
                frame_quality["accepted_frames"] += 1
            exercise.update(hf)
            n += 1
            if show:
                elapsed = max(t - (exercise.t0 or 0.0), 1e-6)
                rate = exercise.count / elapsed
                status = f"{exercise.name.replace('_', ' ').title()}  |  {hand or hf.handedness} hand"
                detail = f"Count: {exercise.count}  |  Rate: {rate:.2f}/s"
                if mismatch:
                    presence = f"Detected {detected.handedness} hand; selected {hand}"
                elif detected.points is None:
                    presence = "No hand detected"
                elif detected.score < exercise.min_score:
                    presence = f"Low confidence: {detected.score:.2f} (need {exercise.min_score:.2f})"
                else:
                    presence = f"{detected.handedness.title()} hand  |  confidence {detected.score:.2f}"
                if detected.points is not None:
                    _draw_hand(cv2, img, detected.points)
                    if exercise.name == "finger_tap":
                        measure = f"Thumb-index distance: {tap_signal(detected.points):.2f}  (open >= 0.60, tap <= 0.25)"
                    elif exercise.name == "open_close":
                        measure = f"Hand openness: {openness(detected.points):.2f}"
                    else:
                        measure = "Landmarks detected"
                    cv2.putText(img, measure, (12, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                                (255, 255, 255), 1)
                cv2.putText(img, status, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)
                cv2.putText(img, detail, (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
                cv2.putText(img, presence, (12, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                            (0, 220, 255) if mismatch or detected.points is None
                            or detected.score < exercise.min_score else (255, 255, 255), 1)
                cv2.imshow("handrehab", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if t >= duration:
                break
    finally:
        if show:
            cv2.destroyAllWindows()
    wall = time.perf_counter() - start_wall
    cpu = time.process_time() - cpu0
    m = exercise.metrics()
    m.update(cpu_ms_per_frame=1000 * cpu / n if n else 0.0, peak_rss_mb=peak_rss_mb())
    m.update(frame_quality)
    m.update(backend=tracker.name, fps=n / wall if wall else 0.0,
             latency_mean_ms=statistics.fmean(lat) if lat else 0.0,
             latency_p95_ms=sorted(lat)[int(0.95 * (len(lat) - 1))] if lat else 0.0,
             temp_start_c=temp0, temp_end_c=cpu_temp_c(), throttled=throttled_flags())
    for key, values in stages.items():
        m[f"{key}_mean"] = statistics.fmean(values) if values else None
    m["detector_rate"] = detector_runs / n if n and stages["landmark_ms"] else None
    return m
