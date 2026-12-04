#!/usr/bin/env bash
# Run the evaluation protocol on THIS board for every engine that is ready (see `handrehab doctor`).
#
#   bash scripts/run_benchmarks.sh data/clips/benchmark.mp4 [manual_count]
#
# Pi 4 produces pi4-cpu and pi4-coral; Pi 5 produces pi5-cpu, pi5-coral and pi5-hailo.
# Use the SAME clip file on both boards. Fit the fan, close other apps, and let the board idle a minute first.
# For whole-system power, read an inline USB-C meter during a run and re-run that config with
#   handrehab bench --backend <engine> --source <clip> --wall-watts <W> --idle-wall-watts <W idle>
set -euo pipefail
cd "$(dirname "$0")/.."
CLIP="${1:?usage: run_benchmarks.sh <clip> [manual_count]}"
TRUTH="${2:-}"
. .venv/bin/activate 2>/dev/null || true

handrehab doctor
ARGS=(--source "$CLIP" --camera pi --duration 60 --thermal 600)
[ -n "$TRUTH" ] && ARGS+=(--truth "$TRUTH")
handrehab suite "${ARGS[@]}"
handrehab report --png
echo "Results: data/bench/  (copy them to one machine and run 'handrehab report --png' for all five configs)"
