# Benchmarking the five configurations

This is the measurement protocol behind the proposal's Evaluation slide. It produces one comparable result
per configuration, and a report with the tables and charts for the slides.

| Config | Board | Back-end | Deployment path |
|---|---|---|---|
| `pi4-cpu` | Pi 4 | CPU | TFLite + XNNPACK, 4 threads |
| `pi4-coral` | Pi 4 | Coral USB (4 TOPS, INT8) | full INT8 quantisation, then `edgetpu_compiler` |
| `pi5-cpu` | Pi 5 | CPU | TFLite + XNNPACK, 4 threads |
| `pi5-coral` | Pi 5 | Coral USB (USB 3.0) | same Edge TPU models as the Pi 4 |
| `pi5-hailo` | Pi 5 | Hailo-8 AI HAT+ (26 TOPS) | Hailo Model Zoo HEFs (`palm_detection_lite`, `hand_landmark_lite`) |

All three back-ends run the **same pipeline code** (`src/handrehab/backends/blaze.py`): letterbox → palm
detector → anchor decode → weighted NMS → rotated ROI → landmark model → un-projection → tracking shortcut.
Only the inference engine changes (`engines.py`: LiteRT/TFLite, the Edge TPU delegate, or HailoRT). Any
difference in the results therefore comes from the hardware and quantisation, not from different
pre- or post-processing. MediaPipe Tasks can be added as a reference (`--reference`), but it is not one of the five.

## What is measured

| Evaluation-slide metric | Field in each result JSON | How |
|---|---|---|
| End-to-end FPS | `fps` | frames / wall time over the measured window (warm-up excluded) |
| Latency per stage | `detect_ms_*`, `landmark_ms_*`, `prepost_ms_*`, `logic_ms_*` (mean, p50, p95, p99, max) | `perf_counter` around each engine call |
| Latency to on-screen feedback | `display_ms_*` | live run with `--show`: capture → overlay drawn and shown |
| CPU utilisation | `cpu_pct_mean/max`, `cpu_ms_per_frame`, `cpu_cores_busy` | psutil (system) and process CPU time |
| Power, FPS per watt | `power_w`, `power_delta_w`, `fps_per_w`, `energy_mj_per_frame` | inline USB-C meter (`--wall-watts`), else Pi 5 PMIC rails |
| Temperature, throttle events | `soc_temp_c_*`, `accel_temp_c_max`, `arm_clock_mhz_min`, `throttle_events` | `vcgencmd` once per second, `get_throttled` bits decoded |
| Count vs manual count | `count`, `truth_count`, `count_error_per_10s` | `--truth N` = your manual count of the clip |
| Rate error | `rate_error_hz` | measured rate vs truth / duration |
| INT8 vs FP32 landmark error | `parity_<config>.json`: `nme_mean`, `nme_per_finger` | `handrehab parity --ref tflite --test coral|hailo` |
| Tracking dropouts per finger | `hand_found_rate`; parity `fingertip_out_of_frame` | per frame |
| Tracking-shortcut saving (ablation) | `*-notrack` runs: `detector_rate` = 100 % | `--no-tracking` |

Every result also stores the device fingerprint (board, OS, kernel, runtime versions, Coral USB link speed)
and a SHA-256 of each model file. Each number in the report can therefore be traced to its hardware and model.

## Before measuring

1. **One clip for every board.** Record about 20 s of a consenting team member doing finger taps in the
   intended setup (e.g. `rpicam-vid -t 20000 --width 640 --height 480 -o benchmark.h264`, then convert to
   mp4), and count the taps by hand. Copy the same file to every board as `data/clips/benchmark.mp4`. This
   is benchmark data, not patient data; the app itself never records video.
2. **Same conditions.** Same power supply (official 27 W for the Pi 5, 15 W for the Pi 4), the same fan or
   case, and the board idle for a minute first. Close the desktop apps you don't need. The Coral must be in a
   blue USB 3 port: `handrehab doctor` warns if the link is slower than 5000 Mb/s.
3. **Set up each board:**
   ```bash
   bash scripts/setup_pi.sh                 # Pi 4: CPU (add --coral when the Coral is attached)
   bash scripts/setup_pi.sh --coral --hailo # Pi 5: all three back-ends
   ```
4. **Coral models** are built once on an x86-64 Linux PC or Colab (`edgetpu_compiler` has no ARM build):
   ```bash
   bash scripts/build_coral_models.sh data/clips/benchmark.mp4
   ```
   The calibration set is built by our own pipeline (`tools/make_calibration.py`), so the INT8 ranges match
   the letterboxed frames and rotated hand crops the models actually see. Copy `models/*_edgetpu.tflite` to
   each Pi. The compiler log reports how many operations were mapped to the Edge TPU; include that number
   in the slides.

   **No x86 Linux PC?** Use Google Colab. Upload `tools/coral_colab.ipynb`, run it, and give it
   `build/coral_colab/coral_inputs.zip` when cell 3 asks. Google's Coral apt repository now returns HTTP 403,
   so the notebook takes the self-contained compiler from the archived `google-coral/edgetpu` GitHub repository
   (version 14.1). It also works around an onnx2tf sample-image download that no longer loads
   (`tools/onnx2tf_offline.py`).

   **What compiled (Dec 2026):** compiler 14.1 mapped **all 63 operations** of the hand-landmark model to the
   Edge TPU (3.43 MiB of parameters cached on-chip). It crashes on the palm detector with an internal
   `std::length_error`, both as converted and with its 31 PReLU layers rewritten (`-rtpo PReLU`) or the TPU
   segment cut before the anchor reshape. The Coral configurations therefore run **hybrid**: landmarks on the
   Edge TPU and the palm detector (FP16 weights) on the Pi CPU. Because of the tracking shortcut, the detector
   only runs when the hand is lost. Every result records this in its `placement` field. Present it as
   "Coral: landmark model on the Edge TPU, detector on the CPU".

## Running

On each board:

```bash
bash scripts/run_benchmarks.sh data/clips/benchmark.mp4 <manual count>
```

This runs `handrehab suite` for every back-end that `doctor` reports as ready. For each back-end it runs:

- **offline**, 60 s: the clip decoded into RAM and replayed. This is pure pipeline throughput on identical pixels.
- **offline, no tracking**, 30 s: the palm detector runs on every frame. This shows what the tracking shortcut saves.
- **live**, 60 s: the CSI camera with on-screen display. This is what a patient experiences, including display latency.
- **thermal**, 600 s live: the "no throttling in a 10-minute run with a fan" target.
- **parity** (Coral, Hailo): landmark error against the FP CPU pipeline on the same clip.

**Whole-system power:** the Pi 5 PMIC reading covers the SoC and memory rails only. It does not include USB
devices (the Coral) or the HAT. For FPS per watt in the slides, read an inline USB-C meter during a run and
record it:

```bash
handrehab bench --backend coral --source data/clips/benchmark.mp4 --wall-watts 6.4 --idle-wall-watts 3.1
```

You can also run single benchmarks from the app's **Benchmarks** tab, which has the same options.

## Report

Copy `data/bench/*.json` from both boards into one folder, then run:

```bash
handrehab report --png --open
```

- `data/bench/report.html`: the five-configuration matrix, throughput, the stage-latency breakdown,
  FPS/W, temperature over time, full tables, and provenance.
- `data/bench/five_configs.csv`: one row per configuration, to paste into a PowerPoint table.
- `data/bench/slides/*.png`: 16:9 charts (FPS with the 25 FPS target, p95 latency, FPS/W, peak temperature,
  temperature over time).
- The Markdown table printed in the terminal (also copied by the app's **Copy table** button).

## Targets (from the proposal)

- ≥ 25 FPS end-to-end (`checks.fps_target`)
- count error ≤ 1 per 10-second trial (`checks.count_error_target`, needs `--truth`)
- no throttling in a 10-minute run with a fan (`checks.no_throttling` on the thermal run)

A check reads `n/a` when the device cannot measure it (for example, throttling on a laptop). Nothing is estimated.

## Laptop sanity check

The harness runs on any PC, but those results are labelled `x86_64-*` and are not part of the five
configurations. On the development laptop (AMD Ryzen, Windows, LiteRT 2.4), the offline run on a 640×480
test clip gave:

| | FPS | p95 latency | detector rate |
|---|---|---|---|
| Two-stage CPU pipeline (ours), tracking on | 77.0 | 16.4 ms | ~0 % |
| Same, detector every frame | 29.4 | 49.2 ms | 100 % |
| MediaPipe Tasks (reference) | 23.7 | 45.8 ms | n/a (closed graph) |

On the sample images, our pipeline agreed with MediaPipe Tasks on handedness in every case, and the
landmark error was 1.1 % of palm length (`handrehab parity --ref mediapipe --test tflite`).
