"""Record short demo GIFs of you doing each exercise, with the hand skeleton and rep count drawn on.

  python tools/record_gifs.py                 # webcam: finger tap, open/close, finger sequence
  python tools/record_gifs.py --only open_close

For each exercise a preview window opens with a countdown, then records 8 seconds. Press Esc to cancel.
GIFs are saved to data/gifs/. Nothing else is recorded, and the camera is released after each clip.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handrehab.exercises import LABELS  # noqa: E402
from handrehab.live import LiveSession  # noqa: E402

WIN = "HandRehab GIF recorder (Esc to cancel)"


def banner(img, text, color=(180, 216, 79)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 44), (27, 20, 14), -1)
    cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)


def record(exercise, a) -> bool:
    session = LiveSession("tflite", a.source, exercise, a.hand).start()
    frames, seen, started, begun = [], -1, None, False
    countdown_from = None
    try:
        while True:
            snap = session.snapshot(seen)
            if snap["state"] == "error":
                print("  error:", snap["error"])
                return False
            if snap["state"] == "ended":
                break
            if snap["frame"] is None:
                time.sleep(0.005)
                continue
            seen = snap["frame_id"]
            img = cv2.flip(snap["frame"], 1)
            now = time.time()
            countdown_from = countdown_from or now
            if not begun and now - countdown_from >= a.countdown:
                session.begin_counting()
                begun, started = True, now
            if begun:
                banner(img, f"{LABELS[exercise]}: {snap['count']}")
                if now - started >= len(frames) / a.fps:
                    small = cv2.resize(img, (480, int(img.shape[0] * 480 / img.shape[1])))
                    frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
                if now - started >= a.seconds:
                    break
            else:
                banner(img, f"{LABELS[exercise]}: starts in {a.countdown - (now - countdown_from):.0f}",
                       (66, 185, 245))
            if not a.no_window:
                cv2.imshow(WIN, img)
                if cv2.waitKey(1) & 0xFF == 27:
                    return False
    finally:
        session.stop()
        if not a.no_window:
            cv2.destroyAllWindows()
    if len(frames) < 5:
        print("  too few frames, nothing saved")
        return True
    out = Path(a.out) / f"{exercise}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    print(f"  saved {out}  ({len(frames)} frames, {out.stat().st_size / 2**20:.1f} MB, "
          f"{session.exercise.count} repetitions)")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--hand", default="right", choices=["left", "right"])
    ap.add_argument("--only", choices=list(LABELS))
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--countdown", type=float, default=4)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--out", default="data/gifs")
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()
    for exercise in ([a.only] if a.only else ["finger_tap", "open_close", "finger_sequence"]):
        print(f"{LABELS[exercise]}: get your {a.hand} hand ready...")
        if not record(exercise, a):
            break


if __name__ == "__main__":
    main()
