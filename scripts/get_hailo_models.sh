#!/usr/bin/env bash
# Fetch palm_detection_lite.hef and hand_landmark_lite.hef compiled for Hailo-8 (Raspberry Pi AI HAT+ 26 TOPS).
#
# Tries the Hailo Model Zoo's compiled-model bucket for several releases, newest first. A HEF must be
# compiled for the chip on your HAT (hailo8 for the 26 TOPS HAT+, hailo8l for the 13 TOPS AI Kit); set
# ARCH=hailo8l for the latter. If no URL works, compile the models yourself with the Hailo Dataflow Compiler
# (hailomz compile palm_detection_lite / hand_landmark_lite) or take the HEFs from AlbertaBeef's
# blaze_app_python project, and place them in models/.
set -uo pipefail
cd "$(dirname "$0")/.."
ARCH="${ARCH:-hailo8}"
BASE="https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled"
mkdir -p models

for name in palm_detection_lite hand_landmark_lite; do
  target="models/${name}.hef"
  if [ -s "$target" ]; then echo "have $target"; continue; fi
  ok=0
  for ver in v2.16.0 v2.15.0 v2.14.0 v2.13.0 v2.12.0 v2.11.0; do
    url="$BASE/$ver/$ARCH/${name}.hef"
    if curl -fsSL -o "$target.part" "$url"; then
      mv "$target.part" "$target"; echo "got $target ($ver, $ARCH)"; ok=1; break
    fi
  done
  rm -f "$target.part"
  if [ "$ok" = 0 ]; then
    echo "!! could not download ${name}.hef for $ARCH; see the comment at the top of this script"
  fi
done

if command -v hailortcli >/dev/null; then
  for f in models/*.hef; do [ -f "$f" ] && hailortcli parse-hef "$f" | head -20; done
fi
