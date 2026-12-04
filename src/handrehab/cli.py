"""Command line.

  handrehab doctor                         what this device is and which back-ends can run
  handrehab ui                             patient practice app + system monitor + benchmark runner
  handrehab run      --backend tflite      one practice session, logged to sessions/sessions.csv
  handrehab calibrate --exercise finger_tap personal range-of-motion thresholds
  handrehab bench    --backend hailo       one benchmark -> data/bench/<config>_<mode>_<time>.json
  handrehab suite    --source clip.mp4     the full protocol for every engine ready on this board
  handrehab report                         compare all benchmark runs -> data/bench/report.html
  handrehab parity   --ref tflite --test coral   landmark error between two back-ends
  handrehab export-models                  extract the palm / landmark TFLite models from the .task bundle
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

from .backends import BACKENDS, create_tracker
from .exercises import EXERCISES

BACKEND_CHOICES = ["synthetic", "mediapipe", "tflite", "coral", "hailo"]


def _backend_args(p) -> None:
    p.add_argument("--backend", default="tflite", choices=BACKEND_CHOICES)
    p.add_argument("--palm-model", help="palm detector .tflite (tflite/coral)")
    p.add_argument("--landmark-model", help="hand landmark .tflite (tflite/coral)")
    p.add_argument("--palm-hef", help="palm detector .hef (hailo)")
    p.add_argument("--landmark-hef", help="hand landmark .hef (hailo)")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for TFLite (Pi 4/5 have 4 cores)")
    p.add_argument("--logits", action="store_true",
                   help="model score heads output logits (apply sigmoid); default: probabilities")


def _backend_kw(a) -> dict:
    return {"palm_model": a.palm_model, "landmark_model": a.landmark_model, "palm_hef": a.palm_hef,
            "landmark_hef": a.landmark_hef, "threads": a.threads,
            "outputs_are_logits": True if a.logits else None}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="handrehab", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="device fingerprint and back-end readiness")

    ui = sub.add_parser("ui", help="open the desktop app")
    ui.add_argument("--source", default="0", help="'pi', webcam index, video path or 'synthetic'")
    ui.add_argument("--log", default="sessions/sessions.csv")
    ui.add_argument("--backend", choices=BACKEND_CHOICES, help="initial processing engine")
    ui.add_argument("--fullscreen", action="store_true", help="kiosk mode for a Pi touchscreen")

    run = sub.add_parser("run", help="one practice session from the command line")
    _backend_args(run)
    run.add_argument("--exercise", default="finger_tap", choices=list(EXERCISES))
    run.add_argument("--source", default="0")
    run.add_argument("--duration", type=float, default=10.0, help="seconds")
    run.add_argument("--hand", default="right", choices=["left", "right"])
    run.add_argument("--log", default="sessions/sessions.csv")
    run.add_argument("--show", action="store_true")
    run.add_argument("--cores", type=int, help="pin to N cores")

    cal = sub.add_parser("calibrate", help="fit personal thresholds from a few full-range movements")
    _backend_args(cal)
    cal.add_argument("--exercise", default="finger_tap", choices=["finger_tap", "open_close"])
    cal.add_argument("--hand", default="right", choices=["left", "right"])
    cal.add_argument("--source", default="0")
    cal.add_argument("--seconds", type=float, default=8.0)
    cal.add_argument("--profile", default="sessions/profile.json")

    b = sub.add_parser("bench", help="benchmark one configuration")
    _backend_args(b)
    b.add_argument("--source", default="0", help="camera, 'pi', video or image; use the SAME clip on every device")
    b.add_argument("--mode", default="offline", choices=["offline", "live"])
    b.add_argument("--duration", type=float, default=60.0, help="measured seconds (600 for the thermal run)")
    b.add_argument("--warmup", type=int, default=30, help="unmeasured warm-up frames")
    b.add_argument("--idle", type=float, default=10.0, help="idle telemetry baseline seconds")
    b.add_argument("--offline-frames", type=int, default=300)
    b.add_argument("--exercise", default="finger_tap", choices=list(EXERCISES))
    b.add_argument("--hand", choices=["left", "right"])
    b.add_argument("--no-tracking", action="store_true", help="run the palm detector on every frame (ablation)")
    b.add_argument("--truth", type=int, help="manual repetition count of the clip (ground truth)")
    b.add_argument("--wall-watts", type=float, help="inline USB-C meter reading under load")
    b.add_argument("--idle-wall-watts", type=float, help="same meter, idle")
    b.add_argument("--label", help="config name (default: <board>-<backend>, e.g. pi5-hailo)")
    b.add_argument("--notes", default="")
    b.add_argument("--show", action="store_true", help="display frames; measures latency to on-screen feedback")
    b.add_argument("--cores", type=int)
    b.add_argument("--out-dir", default="data/bench")

    su = sub.add_parser("suite", help="run the benchmark protocol for every engine ready on this board")
    su.add_argument("--source", required=True, help="the shared benchmark clip (same file on every board)")
    su.add_argument("--camera", default="pi", help="camera for the live runs ('pi' or an index)")
    su.add_argument("--duration", type=float, default=60.0)
    su.add_argument("--thermal", type=float, default=0.0, help="extra sustained live run, seconds (600 = 10 min)")
    su.add_argument("--truth", type=int, help="manual repetition count of the clip")
    su.add_argument("--engines", nargs="*", default=["tflite", "coral", "hailo"], choices=BACKEND_CHOICES)
    su.add_argument("--reference", action="store_true", help="also run MediaPipe Tasks as a reference")
    su.add_argument("--no-camera", action="store_true",
                    help="never open the camera: skip live runs; the thermal run replays the clip instead")
    su.add_argument("--out-dir", default="data/bench")

    r = sub.add_parser("report", help="compare benchmark runs")
    r.add_argument("inputs", nargs="*", help="result JSON files (default: data/bench/*.json)")
    r.add_argument("-o", "--out", default="data/bench/report.html")
    r.add_argument("--all", action="store_true", help="include every run, not only the latest per config")
    r.add_argument("--open", action="store_true", help="open the report in a browser")
    r.add_argument("--png", action="store_true", help="also export PPT-ready PNG charts (needs matplotlib)")

    par = sub.add_parser("parity", help="landmark error between two back-ends on the same frames")
    par.add_argument("--ref", default="tflite", choices=BACKEND_CHOICES)
    par.add_argument("--test", default="coral", choices=BACKEND_CHOICES)
    par.add_argument("--source", required=True, help="video, camera index, image folder or glob")
    par.add_argument("--frames", type=int, default=600)
    par.add_argument("--hand", choices=["left", "right"])
    par.add_argument("--out", help="write the result JSON here")

    ex = sub.add_parser("export-models", help="extract TFLite models from hand_landmarker.task")
    ex.add_argument("--force", action="store_true")

    a = ap.parse_args(argv)
    {"doctor": cmd_doctor, "ui": cmd_ui, "run": cmd_run, "calibrate": cmd_calibrate, "bench": cmd_bench,
     "report": cmd_report, "parity": cmd_parity, "export-models": cmd_export, "suite": cmd_suite}[a.cmd](a)


def cmd_doctor(_a) -> None:
    from . import device
    fp = device.fingerprint()
    print(f"Board        {fp['board']}  ({fp['board_short']})")
    print(f"OS / kernel  {fp['os']} / {fp['kernel']}  [{fp['machine']}, {fp['cpu_count']} cores]")
    acc = fp["accelerators"]
    speed = acc.get("coral_usb_speed_mbps")
    print(f"Coral USB    {'found' if acc['coral_usb'] else 'not found'}"
          + (f" (link {speed} Mb/s{'' if speed == '5000' else ' - plug into a blue USB 3 port'})" if speed else ""))
    print(f"Hailo        {'found' if acc['hailo'] else 'not found'}")
    print("Runtimes     " + ", ".join(f"{k} {v}" for k, v in fp["runtimes"].items() if v))
    print("\nBack-ends")
    for name, (ok, why) in device.backend_status(fp).items():
        print(f"  {'OK ' if ok else '-- '} {name:<10} {BACKENDS[name]:<38} {why}")
    from .telemetry import decode_throttled, read_once
    s = read_once()
    print("\nTelemetry    "
          f"SoC {s.get('soc_temp_c') or 'n/a'} C, clock {s.get('arm_clock_mhz') or 'n/a'} MHz, "
          f"PMIC power {round(s['pmic_power_w'], 2) if s.get('pmic_power_w') else 'n/a'} W, "
          f"throttled {decode_throttled(s.get('throttled')) if s.get('throttled') is not None else 'n/a'}")


def cmd_ui(a) -> None:
    from .ui import launch
    launch(source=a.source, log_path=a.log, backend=a.backend, fullscreen=a.fullscreen)


def cmd_run(a) -> None:
    from .runner import limit_cores, run
    from .session import log_session
    if a.cores:
        limit_cores(a.cores)
    with create_tracker(a.backend, **_backend_kw(a)) as tracker:
        m = run(tracker, EXERCISES[a.exercise](), a.source, a.duration, show=a.show, hand=a.hand)
    print(json.dumps(m, indent=2, default=str))
    log_session(a.log, m, a.hand, m["backend"])


def cmd_calibrate(a) -> None:
    import time

    from .calibration import CalibrationError, ProfileStore, fit
    from .live import LiveSession
    session = LiveSession(a.backend, a.source, a.exercise, a.hand, backend_kw=_backend_kw(a)).start()
    print(f"Calibrating {a.exercise} ({a.hand} hand): open and close as fully as is comfortable "
          f"for {a.seconds:.0f} s...")
    while session.state == "starting":
        time.sleep(0.1)
    session.start_recording()
    time.sleep(a.seconds)
    values = session.stop_recording()
    session.stop()
    if session.error:
        sys.exit(session.error)
    try:
        cal = fit(a.exercise, a.hand, values)
    except CalibrationError as exc:
        sys.exit(str(exc))
    ProfileStore(a.profile).save(cal)
    print(f"Saved: low {cal.lo:.3f}, high {cal.hi:.3f} (range {cal.range_min:.3f}-{cal.range_max:.3f}, "
          f"{cal.samples} samples) -> {a.profile}")


def cmd_bench(a) -> None:
    from .bench import BenchConfig, headline, run_benchmark, save
    if a.cores:
        from .runner import limit_cores
        limit_cores(a.cores)
    kw = {k: v for k, v in _backend_kw(a).items() if v is not None and k != "threads"}
    cfg = BenchConfig(backend=a.backend, source=a.source, mode=a.mode, duration_s=a.duration,
                      warmup_frames=a.warmup, idle_s=a.idle, offline_frames=a.offline_frames,
                      exercise=a.exercise, hand=a.hand, threads=a.threads, tracking=not a.no_tracking,
                      truth_count=a.truth, wall_watts=a.wall_watts, idle_wall_watts=a.idle_wall_watts,
                      label=a.label, notes=a.notes, show=a.show, tracker_kw=kw)

    def progress(frac, msg):
        print(f"\r  [{'#' * int(frac * 30):<30}] {msg:<60}", end="", flush=True)

    result = run_benchmark(cfg, progress)
    path = save(result, a.out_dir)
    print("\n" + headline(result))
    print("checks:", ", ".join(f"{k}={'n/a' if v is None else ('pass' if v else 'FAIL')}"
                               for k, v in result["checks"].items()))
    print(f"saved {path}")


def cmd_suite(a) -> None:
    """The protocol from the Evaluation slide, for each engine this board can run:
    offline throughput on the shared clip, the same with the detector on every frame (ablation), a live
    camera run with on-screen display, an optional sustained thermal run, and INT8-vs-FP32 parity."""
    from . import device
    from .bench import BenchConfig, headline, run_benchmark, save
    from .parity import compare
    status = device.backend_status()
    engines = list(a.engines) + (["mediapipe"] if a.reference else [])
    runnable = [e for e in engines if status.get(e, (False,))[0]]
    for e in engines:
        if e not in runnable:
            print(f"skip {e}: {status.get(e, (False, 'unknown'))[1]}")
    if not runnable:
        sys.exit("no engine is ready on this board; see `handrehab doctor`")
    plan = []
    for e in runnable:
        plan.append(BenchConfig(backend=e, source=a.source, mode="offline", duration_s=a.duration,
                                truth_count=a.truth))
        if e != "mediapipe":
            plan.append(BenchConfig(backend=e, source=a.source, mode="offline", duration_s=a.duration / 2,
                                    tracking=False, idle_s=0))
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.name == "nt")
        if not a.no_camera:
            plan.append(BenchConfig(backend=e, source=a.camera, mode="live", duration_s=a.duration, show=has_display))
        if a.thermal:
            plan.append(BenchConfig(backend=e, source=a.source if a.no_camera else a.camera,
                                    mode="offline" if a.no_camera else "live", duration_s=a.thermal,
                                    label=device.config_label(e) + "-thermal"))
    for i, cfg in enumerate(plan, 1):
        print(f"\n[{i}/{len(plan)}] {cfg.backend} {cfg.mode}{'' if cfg.tracking else ' no-tracking'} "
              f"{cfg.duration_s:.0f} s on {cfg.source}")
        try:
            result = run_benchmark(cfg, lambda f, m: print(f"\r  {f:4.0%} {m:<60}", end="", flush=True))
        except Exception as exc:          # one failing engine must not stop the rest of the suite
            print(f"\n  FAILED: {type(exc).__name__}: {exc}")
            continue
        print(f"\n  {headline(result)}\n  saved {save(result, a.out_dir)}")
    if "tflite" in runnable:
        for e in (x for x in runnable if x in ("coral", "hailo")):
            print(f"\nparity: tflite (FP32/FP16) vs {e} (INT8) on {a.source}")
            try:
                res = compare("tflite", e, a.source, limit=300)
                out = Path(a.out_dir) / f"parity_{device.config_label(e)}.json"
                out.write_text(json.dumps(res, indent=2), encoding="utf-8")
                print(f"  NME {res['nme_mean']}, handedness agreement {res['handedness_agreement']} -> {out}")
            except Exception as exc:
                print(f"  FAILED: {type(exc).__name__}: {exc}")
    print("\nDone. Copy data/bench/*.json from every board into one folder and run `handrehab report --png`.")


def cmd_report(a) -> None:
    from .report import write_report
    inputs = a.inputs or sorted(glob.glob("data/bench/*.json"))
    if not inputs:
        sys.exit("no benchmark results found; run `handrehab bench` first")
    out = write_report(inputs, a.out, latest_only=not a.all, png=a.png)
    print(out["markdown"])
    print(f"\n{out['runs']} run(s) -> {out['html']}\nCSV for slides -> {out['csv']}")
    for png in out.get("png", []):
        print(f"chart -> {png}")
    if a.open:
        import webbrowser
        webbrowser.open(Path(out["html"]).resolve().as_uri())


def cmd_parity(a) -> None:
    from .parity import compare
    res = compare(a.ref, a.test, a.source, a.frames, a.hand)
    text = json.dumps(res, indent=2)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")


def cmd_export(a) -> None:
    from .models import export_task_models
    for member, path in export_task_models(force=a.force).items():
        print(f"{member} -> {path}")


if __name__ == "__main__":
    main()
