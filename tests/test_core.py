import numpy as np

from handrehab.backends.synthetic import SyntheticTracker, make_hand
from handrehab.exercises import FingerSequence, FingerTap, OpenClose
from handrehab.landmarks import HandFrame, openness, tap_signal
from handrehab.session import log_session
from handrehab.signal import HysteresisCounter


def drive(ex, tracker, seconds=10.0, fps=30):
    for i in range(int(seconds * fps)):
        ex.update(tracker.process(None, i / fps))
    return ex


def test_hysteresis_ignores_jitter():
    c = HysteresisCounter(lo=0.25, hi=0.6)
    for i, v in enumerate([0.1, 0.7, 0.45, 0.5, 0.4, 0.1, 0.7, 0.2]):
        c.update(i, v)
    assert c.count == 2  # wobble between 0.4 and 0.5 is not a cycle


def test_geometry_is_scale_invariant():
    a, b = make_hand(0.5, palm=0.1), make_hand(0.5, palm=0.3)
    assert abs(tap_signal(a) - tap_signal(b)) < 1e-6


def test_finger_tap_count_matches_rate():
    ex = drive(FingerTap(), SyntheticTracker(hz=2.0))
    assert abs(ex.count - 20) <= 1


def test_open_close_count():
    ex = drive(OpenClose(), SyntheticTracker(hz=1.0, mode="open_close"))
    assert abs(ex.count - 10) <= 1


def test_noise_and_dropout_tolerated():
    ex = drive(FingerTap(), SyntheticTracker(hz=2.0, noise=0.002, dropout=0.1, seed=1))
    assert abs(ex.count - 20) <= 2
    assert ex.metrics()["dropout_frames"] > 0


def test_slowing_detected():
    m = drive(FingerTap(), SyntheticTracker(hz=3.0, slowdown=0.15), seconds=20).metrics()
    assert m["slowing"] > 0.1


def test_finger_sequence():
    ex = FingerSequence()
    t = 0.0
    for name in ["index", "middle", "ring", "little"] * 2:
        p = make_hand(1.0)
        tip = {"index": 8, "middle": 12, "ring": 16, "little": 20}[name]
        for pos in (p[tip], p[tip] + [0.5, 0, 0]):   # touch, then release
            q = p.copy()
            q[4] = pos
            ex.update(HandFrame(t=t, points=q, score=0.9))
            t += 0.1
    assert ex.sequences == 2 and ex.correct == 8


def test_low_confidence_frames_skipped():
    ex = FingerTap()
    ex.update(HandFrame(t=0, points=make_hand(1.0), score=0.1))
    assert ex.dropped == 1


def test_session_log(tmp_path):
    p = tmp_path / "s.csv"
    log_session(p, {"exercise": "finger_tap", "count": 5}, "right", "synthetic")
    log_session(p, {"exercise": "finger_tap", "count": 6}, "right", "synthetic")
    assert len(p.read_text().strip().splitlines()) == 3
