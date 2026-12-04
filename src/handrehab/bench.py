"""Benchmark harness: one reproducible measurement of one hardware configuration.

Modes
  live     frames come from the camera (or a video at its native pace); includes capture, as a patient sees it.
  offline  a clip is decoded into RAM first and replayed as fast as possible; isolates the vision pipeline so
           Pi 4 / Pi 5 / Coral / Hailo are compared on identical pixels (the protocol's "same scene" rule).

Each run writes one JSON file (device fingerprint, model hashes, settings, per-frame timings, telemetry,
summary) to data/bench/. `handrehab report` turns a folder of these into the comparison tables and charts.
"""
from __future__ import annotations

import datetime as dt
import json
import statistics
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from . import device, models
from .backends import create_tracker
from .camera import frames
from .exercises import EXERCISES
from .landmarks import HandFrame
from .telemetry import TelemetrySampler, read_once, summarize_samples

SCHEMA = 2
TARGET_FPS = 25.0


@dataclass
class BenchConfig:
    backend: str = "tflite"
    source: str = "0"
    mode: str = "live"                 # "live" | "offline"
    duration_s: float = 60.0
    warmup_frames: int = 30
    idle_s: float = 5.0                # telemetry baseline before load
    offline_frames: int = 300          # frames decoded into RAM for offline mode
    exercise: str = "finger_tap"
    hand: Optional[str] = None
    threads: int = 4
    tracking: bool = True              # False: detector on every frame (ablation)
    truth_count: Optional[int] = None  # manual repetition count from the video (ground truth)
    wall_watts: Optional[float] = None       # inline USB-C meter reading under load
    idle_wall_watts: Optional[float] = None  # same meter, idle
    label: Optional[str] = None
    notes: str = ""
    show: bool = False                 # draw + display each frame; measures latency to on-screen feedback
    tracker_kw: Dict = field(default_factory=dict)


def _pct(values: List[float], q: float) -> Optional[float]:
    return float(np.percentile(values, q)) if values else None


def _stats(prefix: str, values: List[float]) -> Dict:
    return {f"{prefix}_mean": statistics.fmean(values) if values else None,
            f"{prefix}_p50": _pct(values, 50), f"{prefix}_p95": _pct(values, 95),
            f"{prefix}_p99": _pct(values, 99), f"{prefix}_max": max(values) if values else None}


def _preload(source: str, n: int) -> List[np.ndarray]:
    path = Path(source)
    if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        import cv2
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"cannot read image {source!r}")
        return [img]
    clip, gen = [], frames(source)
    try:
        for _t, img in gen:
            clip.append(img.copy())
            if len(clip) >= n:
                break
    finally:
        gen.close()   # release the camera / file now
    if not clip:
        raise RuntimeError(f"no frames from {source!r}")
    return clip


def run_benchmark(cfg: BenchConfig, progress: Optional[Callable[[float, str], None]] = None,
                  stop: Optional[threading.Event] = None) -> Dict:
    """Run one benchmark and return the result dictionary (not yet saved)."""
    progress = progress or (lambda _f, _m: None)
    stop = stop or threading.Event()
    fp = device.fingerprint()
    label = cfg.label or device.config_label(cfg.backend, fp) + ("" if cfg.tracking else "-notrack")

    clip = None
    if cfg.mode == "offline":
        progress(0.0, "Decoding clip into memory")
        clip = _preload(cfg.source, cfg.offline_frames)

    progress(0.0, "Loading models")
    tracker = create_tracker(cfg.backend, threads=cfg.threads, **cfg.tracker_kw)
    if hasattr(tracker, "tracking"):
        tracker.tracking = cfg.tracking
    if cfg.hand:
        tracker.select_hand(cfg.hand)

    extra = [tracker.accelerator_telemetry] if hasattr(tracker, "accelerator_telemetry") else []
    idle = []
    if cfg.idle_s > 0:
        progress(0.0, f"Measuring idle baseline ({cfg.idle_s:.0f} s)")
        with TelemetrySampler(interval=0.5, extra=extra) as sampler:
            stop.wait(cfg.idle_s)
        idle = sampler.snapshot() or [read_once()]

    exercise = EXERCISES[cfg.exercise]()
    rec = {k: [] for k in ("t", "tracker_ms", "detect_ms", "landmark_ms", "prepost_ms", "logic_ms",
                           "capture_ms", "display_ms", "detector_ran", "hand", "score")}
    cv2 = None
    if cfg.show:
        import cv2  # noqa: F811
        from .live import draw_overlay
    sampler = TelemetrySampler(interval=1.0, extra=extra).start()
    cpu0 = time.process_time()
    it = None
    try:
        def source_iter():
            if clip is not None:
                start, i = time.perf_counter(), 0
                while True:
                    yield time.perf_counter() - start, clip[i % len(clip)]
                    i += 1
            else:
                yield from frames(cfg.source)

        it = source_iter()
        progress(0.0, "Warming up")
        for _ in range(cfg.warmup_frames):        # first invocations allocate and JIT; not measured
            _t, img = next(it)
            tracker.process(img, _t)
        if hasattr(tracker, "reset"):
            tracker.reset()
        sampler.clear()
        cpu0 = time.process_time()
        start = time.perf_counter()
        last_progress = 0.0
        while not stop.is_set():
            c0 = time.perf_counter()
            try:
                _t, img = next(it)
            except StopIteration:
                break
            c1 = time.perf_counter()
            t = c1 - start
            hf: HandFrame = tracker.process(img, t)
            c2 = time.perf_counter()
            exercise.update(hf)
            c3 = time.perf_counter()
            if cfg.show:
                draw_overlay(cv2, img, hf)
                try:
                    cv2.imshow("handrehab bench", img)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error:            # headless OpenCV or no display (e.g. over SSH): measure without it
                    cfg.show = False
                    progress(0.0, "No display available; continuing without on-screen latency")
                    key = None
                if key == ord("q"):
                    break
                if cfg.show:
                    rec["display_ms"].append(round((time.perf_counter() - c1) * 1000, 3))
            tm = hf.timings
            rec["t"].append(round(t, 4))
            rec["tracker_ms"].append(round(tm.get("tracker_ms", (c2 - c1) * 1000), 3))
            rec["detect_ms"].append(round(tm["detect_ms"], 3) if "detect_ms" in tm else None)
            rec["landmark_ms"].append(round(tm["landmark_ms"], 3) if "landmark_ms" in tm else None)
            rec["prepost_ms"].append(round(tm["prepost_ms"], 3) if "prepost_ms" in tm else None)
            rec["logic_ms"].append(round((c3 - c2) * 1000, 3))
            rec["capture_ms"].append(round((c1 - c0) * 1000, 3))
            rec["detector_ran"].append(hf.detector_ran)
            rec["hand"].append(hf.points is not None)
            rec["score"].append(round(float(hf.score), 3))
            if t - last_progress >= 0.5:
                last_progress = t
                progress(min(t / cfg.duration_s, 1.0), f"{len(rec['t'])} frames, {len(rec['t']) / t:.1f} FPS")
            if t >= cfg.duration_s:
                break
        wall = time.perf_counter() - start
        cpu = time.process_time() - cpu0
    finally:
        if it is not None:
            it.close()
        if cfg.show:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        samples = sampler.stop()
        tracker.close()

    n = len(rec["t"])
    det = [d for d, ran in zip(rec["detect_ms"], rec["detector_ran"]) if ran and d is not None]
    lmk = [x for x in rec["landmark_ms"] if x is not None]
    summary = {"frames": n, "wall_s": wall, "fps": n / wall if wall else 0.0,
               "cpu_ms_per_frame": 1000 * cpu / n if n else None,
               "cpu_cores_busy": cpu / wall if wall else None,
               "detector_rate": (statistics.fmean(map(bool, known)) if (known := [d for d in rec["detector_ran"]
                                                                                     if d is not None]) else None),
               "hand_found_rate": sum(rec["hand"]) / n if n else None}
    summary.update(_stats("latency_ms", rec["tracker_ms"]))
    summary.update(_stats("detect_ms", det))
    summary.update(_stats("landmark_ms", lmk))
    summary.update(_stats("logic_ms", rec["logic_ms"]))
    summary["e2e_ms_mean"] = (statistics.fmean([a + b for a, b in zip(rec["tracker_ms"], rec["logic_ms"])])
                              if n else None)
    if cfg.mode == "live":
        summary.update(_stats("capture_ms", rec["capture_ms"]))
    if rec["display_ms"]:
        summary.update(_stats("display_ms", rec["display_ms"]))
    summary.update(summarize_samples(samples))
    idle_summary = summarize_samples(idle)
    summary["idle_soc_temp_c"] = idle_summary.get("soc_temp_c_mean")
    summary["idle_pmic_power_w"] = idle_summary.get("pmic_power_w_mean")
    summary["idle_cpu_pct"] = idle_summary.get("cpu_pct_mean")

    # Power: prefer the external meter (whole system); fall back to the Pi 5 PMIC rails.
    watts, source = (cfg.wall_watts, "usb-meter") if cfg.wall_watts else (summary.get("pmic_power_w_mean"), "pmic")
    idle_w = cfg.idle_wall_watts if cfg.wall_watts else summary["idle_pmic_power_w"]
    summary["power_w"], summary["power_source"] = watts, (source if watts else None)
    summary["power_delta_w"] = watts - idle_w if watts and idle_w else None
    summary["fps_per_w"] = summary["fps"] / watts if watts else None
    summary["energy_mj_per_frame"] = 1000 * watts / summary["fps"] if watts and summary["fps"] else None

    ex = exercise.metrics()
    summary["count"] = ex.get("count")
    if cfg.truth_count is not None:
        err = abs((ex.get("count") or 0) - cfg.truth_count)
        trials = max(ex["duration_s"] / 10.0, 1e-9)
        summary.update(truth_count=cfg.truth_count, count_error=err, count_error_per_10s=err / trials,
                       rate_error_hz=abs((ex.get("rate_hz") or 0) - cfg.truth_count / max(ex["duration_s"], 1e-9)))

    has_flags = any(smp.get("throttled") is not None for smp in samples)
    checks = {"fps_target": summary["fps"] >= TARGET_FPS,
              "no_throttling": summary["throttle_samples"] == 0 if has_flags else None}
    if "count_error_per_10s" in summary:
        checks["count_error_target"] = summary["count_error_per_10s"] <= 1.0

    paths = getattr(tracker, "model_paths", {"task": str(models.TASK_PATH)})
    return {"schema": SCHEMA, "label": label, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "backend": cfg.backend, "tracker": tracker.name, "runtime": getattr(tracker, "runtime", None),
            "placement": getattr(tracker, "placement", None),
            "config": asdict(cfg), "device": fp,
            "models": {k: {"path": v, "sha256": models.sha256(v)} for k, v in paths.items()},
            "summary": summary, "checks": checks, "exercise": ex, "telemetry": samples, "idle_telemetry": idle,
            "frames": rec}


def save(result: Dict, out_dir="data/bench") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = result["created"].replace(":", "").replace("-", "")
    path = out_dir / f"{result['label']}_{result['config']['mode']}_{stamp}.json"
    path.write_text(json.dumps(result, default=str), encoding="utf-8")
    return path


def load_results(paths) -> List[Dict]:
    out = []
    for p in paths:
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("schema") == SCHEMA:
            data["_path"] = str(p)
            out.append(data)
    return out


def headline(result: Dict) -> str:
    s = result["summary"]

    def f(key, fmt="{:.1f}", none="n/a"):
        value = s.get(key)
        return fmt.format(value) if isinstance(value, (int, float)) else none

    return (f"{result['label']} [{result['config']['mode']}]  {f('fps')} FPS  latency p50 {f('latency_ms_p50')} / "
            f"p95 {f('latency_ms_p95')} ms  detector {f('detect_ms_mean')} ms  landmarks {f('landmark_ms_mean')} ms  "
            f"detector-rate {f('detector_rate', '{:.0%}')}  CPU {f('cpu_pct_mean', '{:.0f}%')}  "
            f"temp max {f('soc_temp_c_max', '{:.1f} C')}  power {f('power_w', '{:.2f} W')}  "
            f"FPS/W {f('fps_per_w')}")


def result_from_live(session, telemetry: List[Dict], display_ms: List[float],
                     evidence: Optional[List[Dict]] = None) -> Optional[Dict]:
    """Turn a finished practice session (a real person doing the exercise live) into a benchmark result with
    mode "demo". Same schema as `run_benchmark`, so it appears in the report next to the clip-based runs."""
    rec = session.frame_log
    n = len(rec["t"])
    active = session._active
    if n < 10 or active <= 0:
        return None
    fp = device.fingerprint()
    det = [d for d, ran in zip(rec["detect_ms"], rec["detector_ran"]) if ran and d is not None]
    known = [d for d in rec["detector_ran"] if d is not None]
    summary = {"frames": n, "wall_s": active, "fps": n / active,
               "detector_rate": statistics.fmean(map(bool, known)) if known else None,
               "hand_found_rate": sum(rec["hand"]) / n}
    summary.update(_stats("latency_ms", [x for x in rec["tracker_ms"] if x is not None]))
    summary.update(_stats("detect_ms", det))
    summary.update(_stats("landmark_ms", [x for x in rec["landmark_ms"] if x is not None]))
    summary.update(_stats("logic_ms", [x for x in rec["logic_ms"] if x is not None]))
    summary.update(_stats("capture_ms", [x for x in rec["capture_ms"] if x is not None]))
    if display_ms:
        summary.update(_stats("display_ms", list(display_ms)))
    window = [s for s in telemetry if s.get("t", 0) >= session.started_at]
    summary.update(summarize_samples(window))
    watts = summary.get("pmic_power_w_mean")
    summary.update(power_w=watts, power_source="pmic" if watts else None, power_delta_w=None,
                   fps_per_w=summary["fps"] / watts if watts else None,
                   energy_mj_per_frame=1000 * watts / summary["fps"] if watts else None)
    ex = session.exercise.metrics()
    summary["count"] = session.exercise.count
    has_flags = any(s.get("throttled") is not None for s in window)
    checks = {"fps_target": summary["fps"] >= TARGET_FPS,
              "no_throttling": summary["throttle_samples"] == 0 if has_flags else None}
    cfg = BenchConfig(backend=session.backend, source=session.source, mode="demo", duration_s=active,
                      warmup_frames=0, idle_s=0, exercise=session.exercise_name, hand=session.hand,
                      label=device.config_label(session.backend, fp),
                      notes="live practice session with a real person (evidence capture)")
    return {"schema": SCHEMA, "label": cfg.label, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "backend": session.backend, "tracker": session.tracker_name, "runtime": session.runtime,
            "placement": session.placement, "config": asdict(cfg), "device": fp,
            "models": {k: {"path": v, "sha256": models.sha256(v)} for k, v in (session.model_paths or {}).items()},
            "summary": summary, "checks": checks, "exercise": ex, "telemetry": window, "idle_telemetry": [],
            "frames": rec, "evidence": evidence or []}
