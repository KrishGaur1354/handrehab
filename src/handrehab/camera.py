"""Frame sources: Pi CSI camera (picamera2), OpenCV webcam / video file, or a blank synthetic feed."""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from typing import Iterator, Tuple

import numpy as np

SIZE = (640, 480)


def _rpicam_frames(size: Tuple[int, int]) -> Iterator[Tuple[float, np.ndarray]]:
    """Pi CSI camera through the rpicam-vid tool (works from any Python, e.g. one without picamera2).

    A reader thread keeps only the newest frame so a slow consumer sees live video, not a backlog."""
    import cv2
    exe = shutil.which("rpicam-vid") or shutil.which("libcamera-vid")
    if exe is None:
        raise RuntimeError("Pi camera needs picamera2 or rpicam-vid (sudo apt install rpicam-apps)")
    w, h = size
    proc = subprocess.Popen([exe, "-t", "0", "--nopreview", "--width", str(w), "--height", str(h),
                             "--framerate", "30", "--codec", "yuv420", "-o", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    nbytes = w * h * 3 // 2
    cond = threading.Condition()
    state = {"frame": None, "n": 0, "done": False}

    def reader() -> None:
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            bgr = cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)
            with cond:
                state["frame"], state["n"] = bgr, state["n"] + 1
                cond.notify_all()
        with cond:
            state["done"] = True
            cond.notify_all()

    threading.Thread(target=reader, daemon=True).start()
    t0, seen = time.perf_counter(), 0
    try:
        while True:
            with cond:
                if not cond.wait_for(lambda: state["n"] > seen or state["done"], timeout=10):
                    raise RuntimeError("Pi camera produced no frames for 10 s")
                if state["n"] <= seen:
                    return
                seen, frame = state["n"], state["frame"]
            yield time.perf_counter() - t0, frame
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


class GeneratorCapture:
    """cv2.VideoCapture-style wrapper (isOpened/read/release) around a frame generator."""

    def __init__(self, gen: Iterator[Tuple[float, np.ndarray]]):
        self._gen = gen

    def isOpened(self) -> bool:
        return True

    def read(self):
        try:
            return True, next(self._gen)[1]
        except StopIteration:
            return False, None

    def release(self) -> None:
        self._gen.close()


def frames(source: str = "0", size: Tuple[int, int] = SIZE) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield (timestamp_s, BGR frame). source: 'pi' (CSI), 'synthetic', a webcam index, or a video path."""
    if source == "synthetic":
        blank = np.zeros((size[1], size[0], 3), np.uint8)
        t0 = time.perf_counter()
        while True:
            time.sleep(1 / 30)
            yield time.perf_counter() - t0, blank
    elif source == "pi":
        try:
            from picamera2 import Picamera2
        except ImportError:
            yield from _rpicam_frames(size)
            return
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(main={"size": size, "format": "BGR888"}))
        cam.start()
        t0 = time.perf_counter()
        try:
            while True:
                yield time.perf_counter() - t0, cam.capture_array()
        finally:
            cam.stop()
    else:
        import cv2
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        t0 = time.perf_counter()
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    return
                yield time.perf_counter() - t0, img
        finally:
            cap.release()
