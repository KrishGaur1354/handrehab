#!/usr/bin/env bash
# Set up HandRehab on a Raspberry Pi 4 or 5 (64-bit Raspberry Pi OS Bookworm).
#
#   bash scripts/setup_pi.sh            CPU back-end (TFLite + XNNPACK) and the desktop app
#   bash scripts/setup_pi.sh --coral    + Coral USB Edge TPU runtime (Pi 4 or Pi 5, USB 3 port)
#   bash scripts/setup_pi.sh --hailo    + Hailo-8 AI HAT+ runtime and HEF models (Pi 5 only)
#
# Re-runnable. Finishes with `handrehab doctor`, which lists the back-ends that are ready.
set -euo pipefail
cd "$(dirname "$0")/.."

CORAL=0; HAILO=0
for arg in "$@"; do
  case "$arg" in
    --coral) CORAL=1 ;;
    --hailo) HAILO=1 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

MODEL=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)
echo "Board: $MODEL"

sudo apt-get update
sudo apt-get install -y python3-venv python3-tk python3-pil.imagetk python3-picamera2 rpicam-apps \
                        libopenblas0 usbutils curl unzip

if [ "$HAILO" = 1 ]; then
  case "$MODEL" in *"Raspberry Pi 5"*) ;; *) echo "Hailo-8 needs a Raspberry Pi 5"; exit 1 ;; esac
  # HailoRT driver, firmware and Python bindings (installed into the system Python).
  sudo apt-get install -y hailo-all
fi

if [ "$CORAL" = 1 ]; then
  # libedgetpu runtime ("std" clock; "max" runs faster but hotter). Google's Coral apt repository is shut down (HTTP 403). Use the community builds that track current
  # TensorFlow Lite: download libedgetpu1-std_*_<debian release>_arm64.deb from
  # github.com/feranick/libedgetpu/releases into this folder or ~, then re-run.
  if ! dpkg -s libedgetpu1-std >/dev/null 2>&1; then
    DEB=$(ls ./libedgetpu1-std_*_arm64.deb ~/libedgetpu1-std_*_arm64.deb 2>/dev/null | head -1 || true)
    if [ -n "$DEB" ]; then
      sudo apt-get install -y "$DEB"
    else
      echo "!! libedgetpu1-std missing: download it from github.com/feranick/libedgetpu/releases, then re-run"
    fi
  fi
fi

# The venv sees system packages so picamera2 and (on Pi 5) hailo_platform are importable.
if [ ! -d .venv ]; then
  python3 -m venv --system-site-packages .venv
fi
. .venv/bin/activate
pip install --upgrade pip
pip install -e ".[ui,dev]" "opencv-python-headless>=4.9,<4.11" psutil matplotlib

if [ "$CORAL" = 1 ]; then
  # The Edge TPU delegate must match the TFLite runtime it is loaded into. Google stopped publishing
  # tflite-runtime wheels after Python 3.9; the community builds below pair libedgetpu with a matching
  # tflite_runtime for Python 3.11 (Bookworm). See docs/benchmarking.md if the delegate fails to load.
  pip install tflite-runtime || echo "!! install a tflite_runtime wheel matching libedgetpu (see docs/benchmarking.md)"
else
  pip install ai-edge-litert || pip install tflite-runtime
fi

# Reference back-end (optional). MediaPipe 1.x wheels need AES instructions the Pi 4 lacks.
case "$MODEL" in
  *"Raspberry Pi 4"*) pip install "mediapipe==0.10.18" "numpy<2" || echo "mediapipe skipped (optional)";;
  *) pip install mediapipe || echo "mediapipe skipped (optional)";;
esac

mkdir -p models
if [ ! -f models/hand_landmarker.task ]; then
  curl -L -o models/hand_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
fi
handrehab export-models

if [ "$HAILO" = 1 ]; then bash scripts/get_hailo_models.sh; fi
if [ "$CORAL" = 1 ] && [ ! -f models/palm_detection_lite_int8_edgetpu.tflite ]; then
  echo
  echo "Coral runtime installed. Build the INT8 Edge TPU models on an x86-64 Linux PC (or Colab) with"
  echo "  bash scripts/build_coral_models.sh <calibration video>"
  echo "and copy models/*_edgetpu.tflite to this Pi's models/ folder."
fi

echo
handrehab doctor
