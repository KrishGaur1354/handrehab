# Screenshot session: live demo on the five configurations

Goal: for each configuration, screenshots of you doing the exercises in front of the camera, with the app's
own readout visible. The readout in the top-left of the preview names the configuration (the same name the
benchmark report uses) and where each model runs, so every screenshot labels itself, for example:

```
pi4-coral · detector on CPU, landmarks on Coral TPU · 31 FPS · 12.4 ms · detector runs 2% · 61 °C
```

Run the app on the Pi's own desktop (monitor, or VNC/RDP), not over plain SSH.

## Start the app

```bash
cd ~/handrehab && . .venv-edge/bin/activate
handrehab ui --source 0          # USB webcam; use --source pi for a CSI camera module
```

## For each configuration

| Config | Board | Engine to pick in the app |
|---|---|---|
| `pi4-cpu` | Pi 4 | CPU · two-stage TFLite |
| `pi4-coral` | Pi 4 | Coral Edge TPU |
| `pi5-cpu` | Pi 5 | CPU · two-stage TFLite |
| `pi5-coral` | Pi 5 | Coral Edge TPU (move the Coral to a blue USB 3 port) |
| `pi5-hailo` | Pi 5 | Hailo-8 |

1. **Practice tab:** choose the engine and your hand. Optionally press *Calibrate my range* first.
2. Press **Start practice** and do about 20 seconds of finger tapping. Mid-exercise, press **F12** (or the
   **📸 Capture** button at the top right).
3. **System monitor tab** (while the practice is still running): press **F12** again.
4. **Finish and save.** The app then captures the practice screen and the summary automatically, and saves the
   whole practice as a live benchmark run (`data/bench/<config>_demo_<time>.json`).
5. Optional: repeat with *Open and close* and *Finger sequence*.

Every capture writes three files to `data/evidence/<config>/`:

- `*_window.png`: the window exactly as on screen. The app raises itself first, and discards the grab if another
  window covers it.
- `*_card.png`: a 16:9 slide-ready card with the camera frame and the configuration and benchmark numbers at that
  moment (FPS, latency p95, detector and landmark time, CPU, temperature, throttling).
- `*.json`: the same numbers, machine-readable.

`handrehab report` then shows a **Live demo evidence** gallery for each configuration. The live practice also fills
the "FPS live" column of the five-configuration table. Evidence stills contain your face and stay on the device;
`data/` is not committed to git. Turn off auto-capture under *More options* if you don't want it.

## Before the Pi 5 session

- Deploy the project and run `bash scripts/setup_pi.sh --coral --hailo`, then `handrehab doctor` (all of CPU,
  Coral and Hailo should be ready).
- Copy the Coral models (`models/hand_landmark_lite_int8_edgetpu.tflite`) from the Pi 4 or the laptop.
- Hailo HEFs: `bash scripts/get_hailo_models.sh`, then check that handedness agrees with
  `handrehab parity --ref tflite --test hailo --source data/clips/sample_hand_640x480.avi`.

## Notes for the slides

- Coral runs **hybrid**: compiler 14.1 maps all 63 landmark-model operations to the Edge TPU but crashes on the
  palm detector, so the detector runs on the CPU. It only runs when the hand is lost (see "detector runs" in the
  readout). Say this on the slide.
- The screenshots show that the system works live. The numbers in the tables come from `handrehab report`,
  measured on the same clip on every board.
