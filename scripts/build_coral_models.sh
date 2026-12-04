#!/usr/bin/env bash
# Build full-INT8, Edge-TPU-compiled palm detector and hand-landmark models for the Coral USB Accelerator.
#
# Run on x86-64 Linux (edgetpu_compiler has no ARM or Windows build). No Linux PC? Use tools/coral_colab.ipynb
# in Google Colab with build/coral_colab/coral_inputs.zip; it does the same steps in a pinned environment.
#   bash scripts/build_coral_models.sh path/to/calibration_video.mp4
#
# Pipeline (proposal slide "Deployment back-ends": full INT8 quantisation, then edgetpu_compiler):
#   1. extract the float models from hand_landmarker.task
#   2. build calibration sets with OUR pipeline: letterboxed 192x192 frames for the palm detector and the
#      rotated 224x224 hand crops it actually produces for the landmark model (tools/make_calibration.py)
#   3. TFLite -> ONNX (tf2onnx) -> full-integer TFLite with per-tensor INT8 (onnx2tf, calibrated)
#   4. co-compile both models with edgetpu_compiler so they share the Edge TPU's parameter cache
# Afterwards, measure what INT8 costs in accuracy:  handrehab parity --ref tflite --test coral --source <clip>
set -euo pipefail
cd "$(dirname "$0")/.."
CLIP="${1:?usage: build_coral_models.sh <calibration video or image folder>}"
WORK=build/coral
mkdir -p "$WORK" models

# Known-good combination (Python 3.11): newer TF/numpy/onnx releases break tf2onnx's TFLite reader.
python -m pip install -q "tensorflow==2.19.0" "tf_keras==2.19.0" "numpy<2" "tf2onnx==1.16.1" "onnx==1.16.2" \
       "onnxsim==0.4.36" "onnxruntime==1.18.1" "onnx2tf==1.26.3" onnx_graphsurgeon sng4onnx psutil "protobuf<5" \
       ai-edge-litert opencv-python-headless
python -m pip install -q -e .

# Google's Coral apt repository now answers 403. The archived google-coral/edgetpu GitHub repository still hosts
# the self-contained x86-64 compiler (bundled libc/libc++), so fetch it from there.
COMPILER="$(command -v edgetpu_compiler || true)"
if [ -z "$COMPILER" ]; then
  if [ ! -x "$WORK/edgetpu/compiler/x86_64/edgetpu_compiler" ]; then
    git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-coral/edgetpu.git "$WORK/edgetpu"
    (cd "$WORK/edgetpu" && git sparse-checkout set compiler/x86_64)
    chmod +x "$WORK/edgetpu/compiler/x86_64/edgetpu_compiler" "$WORK"/edgetpu/compiler/x86_64/edgetpu_compiler_bin/*
  fi
  COMPILER="$WORK/edgetpu/compiler/x86_64/edgetpu_compiler"
fi
"$COMPILER" --version

handrehab export-models
python tools/make_calibration.py "$CLIP" --out "$WORK" --count 200

for pair in "palm_detection_lite:palm_calib.npy" "hand_landmark_lite:landmark_calib.npy"; do
  name="${pair%%:*}"; calib="$WORK/${pair##*:}"
  # tf2onnx makes the ONNX input NCHW; onnx2tf converts back to an NHWC TFLite input (its standard path).
  python -m tf2onnx.convert --tflite "models/${name}.tflite" --output "$WORK/${name}.onnx" --opset 13 \
         --inputs-as-nchw input_1
  # Inputs are float RGB in [0, 1]: mean 0, std 1. -oiqt writes *_full_integer_quant.tflite.
  python tools/onnx2tf_offline.py "$calib" -i "$WORK/${name}.onnx" -o "$WORK/${name}_tf" -oiqt -qt per-tensor \
          -cind input_1 "$calib" "[[[[0.0,0.0,0.0]]]]" "[[[[1.0,1.0,1.0]]]]"
  cp "$(ls "$WORK/${name}_tf/"*_full_integer_quant.tflite | head -1)" "$WORK/${name}_int8.tflite"
done

"$COMPILER" -s -o "$WORK" "$WORK/palm_detection_lite_int8.tflite" "$WORK/hand_landmark_lite_int8.tflite" \
  | tee "$WORK/edgetpu_compiler.log"
cp "$WORK/palm_detection_lite_int8_edgetpu.tflite" "$WORK/hand_landmark_lite_int8_edgetpu.tflite" models/
cp "$WORK/palm_detection_lite_int8.tflite" "$WORK/hand_landmark_lite_int8.tflite" models/

echo
echo "Operations mapped to the Edge TPU (anything not mapped runs on the Pi CPU):"
grep -E "Number of operations that will run on Edge TPU|Number of operations that will run on CPU" \
     "$WORK/edgetpu_compiler.log" || true
echo
echo "Copy models/*_edgetpu.tflite to each Pi's models/ folder, then on the Pi:"
echo "  handrehab parity --ref tflite --test coral --source <clip>    # INT8 vs FP32 landmark error"
