# HandRehab: On-Device Hand Rehabilitation Tracker

[![tests](https://github.com/KrishGaur1354/handrehab/actions/workflows/tests.yml/badge.svg)](https://github.com/KrishGaur1354/handrehab/actions/workflows/tests.yml)

Finger-tap, open/close and finger-to-thumb counting for post-stroke home practice. It runs on a Raspberry Pi 4 or 5
on the CPU, a Coral Edge TPU, or a Hailo-8. Only landmarks and metrics are kept; no video is stored or uploaded.
This is a prototype, not a medical device. The proposal is in `M11502801_M11402822(1).pdf`.

## What is in it

- **Our own two-stage hand pipeline** (`backends/blaze.py`): BlazePalm detector → SSD anchor decode → weighted
  NMS → rotated ROI → landmark model → un-projection, with a tracking shortcut that skips the detector while
  the hand stays in view. One implementation serves three engines:
  - TFLite/LiteRT on the CPU (XNNPACK)
  - Coral Edge TPU (INT8, `edgetpu_compiler`)
  - Hailo-8 (HEF, HailoRT InferModel API)

  On sample images it matches MediaPipe Tasks to 1.1 % of palm length, with 100 % handedness agreement.
  On a laptop it runs about 3× faster than MediaPipe's packaged graph.
- **Personal range-of-motion calibration** (`calibration.py`): hysteresis thresholds fitted to each patient's own
  comfortable range. Fixed thresholds can miss every repetition when a stroke has reduced range of motion.
- **One Euro landmark smoothing** (`filters.py`), tuned so counts stay exact for 1–5 Hz tapping while
  still-hand jitter drops by about 70 %.
- **Hardware telemetry** (`telemetry.py`, `device.py`): SoC temperature, decoded throttle flags, ARM clock, CPU load,
  Pi 5 PMIC power, Hailo die temperature, Coral USB link speed, and a full device and model fingerprint.
- **Benchmark harness and report** (`bench.py`, `report.py`, `parity.py`): the five benchmark configurations,
  per-stage latency (p50/p95/p99), display latency, FPS/W, thermals, count error vs manual count, INT8-vs-FP32
  landmark error, and a tracking ablation. Output is an HTML report, a CSV and 16:9 PNG charts for the slides.
- **Desktop app** (`ui.py`, `live.py`): vision runs on a worker thread. The app has four tabs:
  - **Practice:** live overlay, movement-signal plot with the thresholds, goal, calibration, session summary.
    Setup is locked while counting; a pause banner, per-repetition range feedback, a goal celebration and a
    "Practice again" button keep the session usable on a touchscreen.
  - **My progress:** trends, active days and streaks, and CSV/HTML export for the care team.
  - **System monitor:** live FPS, stage latency, temperature, clock, power, throttling.
  - **Benchmarks:** run the protocol and view the five-configuration matrix.
- **Care-team progress report** (`report.py`, `progress.py`): a printable self-contained HTML page with headline
  stats, per-session and per-week repetition charts, an exercise breakdown and the full session table.

## Quick start (laptop)

```
python -m venv .venv && .venv\Scripts\activate            # source .venv/bin/activate on Linux / Pi
pip install -e ".[cv,ui,tflite,report,dev]"
curl -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
handrehab export-models        # palm + landmark .tflite extracted from the .task bundle
pytest

handrehab doctor               # board, accelerators, runtimes, which back-ends are ready
handrehab ui                   # the app (try engine "Demo · synthetic hand" without a camera)
handrehab run --backend tflite --source 0 --exercise finger_tap --hand right --show
```

## Raspberry Pi

```
bash scripts/setup_pi.sh                    # Pi 4: CPU          (add --coral with a Coral attached)
bash scripts/setup_pi.sh --coral --hailo    # Pi 5: CPU + Coral + Hailo-8
handrehab ui --source pi                    # CSI camera; --fullscreen for a touchscreen kiosk
```

Run the UI from the Pi desktop (monitor, VNC or RDP), not from a plain SSH shell.

## Measuring the five configurations

| Pi 4 | Pi 5 |
|---|---|
| `pi4-cpu`, `pi4-coral` | `pi5-cpu`, `pi5-coral`, `pi5-hailo` |

```
bash scripts/build_coral_models.sh clip.mp4               # once, on x86-64 Linux / Colab -> models/*_edgetpu.tflite
bash scripts/run_benchmarks.sh data/clips/benchmark.mp4 <manual tap count>   # on each Pi
handrehab report --png --open                             # all results together -> HTML, CSV, PNG charts
```

The full protocol, the metric definitions and how power is measured are in
[docs/benchmarking.md](docs/benchmarking.md).

## Commands

| Command | Purpose |
|---|---|
| `handrehab doctor` | device fingerprint, accelerators, back-end readiness, live telemetry |
| `handrehab ui` | the desktop app |
| `handrehab run` | one practice session from the terminal, logged to `sessions/sessions.csv` |
| `handrehab calibrate` | fit personal thresholds (saved in `sessions/profile.json`) |
| `handrehab bench` | one benchmark → `data/bench/<config>_<mode>_<time>.json` |
| `handrehab suite` | the full protocol for every back-end ready on this board |
| `handrehab report` | HTML report, `five_configs.csv`, `--png` slide charts |
| `handrehab parity` | landmark error between two back-ends (e.g. INT8 Coral vs FP CPU) |
| `handrehab export-models` | extract the TFLite models from `hand_landmarker.task` |
| app: **F12 / 📸 Capture** | window screenshot + slide-ready evidence card + metrics JSON (`data/evidence/<config>/`); a finished practice is also saved as a live `demo` benchmark |

## Layout

| Path | Purpose |
|---|---|
| `src/handrehab/backends/blaze.py` | two-stage pipeline: anchors, decode, NMS, ROI geometry, tracking |
| `src/handrehab/backends/engines.py` | LiteRT/TFLite (+ Edge TPU delegate) and HailoRT engines |
| `src/handrehab/backends/{tflite,hailo}_backend.py`, `mediapipe_cpu.py`, `synthetic.py` | back-ends |
| `src/handrehab/landmarks.py`, `signal.py`, `exercises.py` | geometry, hysteresis counting, exercises |
| `src/handrehab/calibration.py`, `filters.py` | personal thresholds, One Euro smoothing |
| `src/handrehab/telemetry.py`, `device.py` | sensors, throttling, PMIC power, fingerprint |
| `src/handrehab/bench.py`, `report.py`, `parity.py` | benchmark harness, comparison report, back-end parity |
| `src/handrehab/live.py`, `ui.py` | threaded live session, desktop app |
| `scripts/`, `tools/` | Pi setup, Hailo HEF download, Coral INT8 build, calibration sets, benchmark runner |
| `tests/` | 41 tests on synthetic hands and fake engines; no hardware needed |

## Status and known gaps

- Implemented and verified on a laptop and Raspberry Pi 4: TFLite CPU pipeline (parity with MediaPipe), telemetry
  readers, harness, report, app, and the Coral engine. Coral runs **hybrid**: INT8 landmarks on the Edge TPU, the
  palm detector on the CPU (the compiler does not accept that graph).
- Implemented but **not yet run on hardware**: the Hailo engine (HailoRT ≥ 4.18 InferModel API). Hailo Model Zoo
  HEFs differ in output layout and activation;
  `split_palm_outputs` / `split_landmark_outputs` handle per-scale outputs. Presence and handedness are read as
  probabilities (as in the `.task` models); if a HEF outputs raw logits instead, pass `--logits`. Check with
  `handrehab parity --ref tflite --test hailo`.
- Thresholds and calibration percentiles are engineering choices that still need validation on labelled data.
  Tap features follow Parkinson's finger-tapping work, not stroke-validated measures.
- The custom temporal movement model (`docs/architecture-and-technology.md`) is still future work; the HUBU-FIS
  finger-tapping dataset is the planned first benchmark.
