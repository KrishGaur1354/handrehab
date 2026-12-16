import csv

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


def test_reset_partial_cancels_cycle_without_losing_completed_ones():
    c = HysteresisCounter(lo=0.25, hi=0.6)
    c.update(0.0, 0.7)
    c.reset_partial()
    c.update(0.2, 0.1)
    assert c.count == 0
    c.update(0.3, 0.7)
    c.update(0.4, 0.1)
    assert c.count == 1


def tap_hand(value):
    """A 21-point hand whose thumb-index signal is exactly `value` palm lengths."""
    p = np.zeros((21, 3), np.float32)
    p[:, :2] = 0.5
    p[0] = (0.5, 0.6, 0)            # wrist
    p[9] = (0.5, 0.5, 0)            # middle MCP: palm length 0.1
    p[4] = (0.3, 0.5, 0)            # thumb tip
    p[8] = (0.3 + value * 0.1, 0.5, 0)
    return p


def test_long_gap_cancels_partial_repetition():
    ex = FingerTap()
    ex.update(HandFrame(t=0.0, points=tap_hand(0.8), score=0.9))
    ex.update(HandFrame(t=1.5, points=tap_hand(0.1), score=0.9))   # hand was away for 1.5 s
    assert ex.count == 0 and ex.partial_resets == 1
    ex.update(HandFrame(t=2.0, points=tap_hand(0.8), score=0.9))
    ex.update(HandFrame(t=2.2, points=tap_hand(0.1), score=0.9))
    assert ex.count == 1


def test_short_tracking_dropout_keeps_a_repetition():
    ex = FingerTap()
    ex.update(HandFrame(t=0.0, points=tap_hand(0.8), score=0.9))
    ex.update(HandFrame(t=0.1, points=None, score=0.0))
    ex.update(HandFrame(t=0.2, points=tap_hand(0.1), score=0.9))
    assert ex.count == 1 and ex.partial_resets == 0


def test_pause_cancels_the_rep_in_progress():
    ex = FingerTap()
    ex.update(HandFrame(t=0.0, points=tap_hand(0.8), score=0.9))
    ex.cancel_partial()                     # what LiveSession.pause() does
    ex.update(HandFrame(t=0.2, points=tap_hand(0.1), score=0.9))
    assert ex.count == 0 and ex.partial_resets == 1
    ex.update(HandFrame(t=0.3, points=tap_hand(0.8), score=0.9))
    ex.update(HandFrame(t=0.5, points=tap_hand(0.1), score=0.9))
    assert ex.count == 1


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
        for pos in (p[tip], p[tip], p[tip] + [0.5, 0, 0]):   # touch for two frames, then release
            q = p.copy()
            q[4] = pos
            ex.update(HandFrame(t=t, points=q, score=0.9))
            t += 0.07
    assert ex.sequences == 2 and ex.correct == 8


def sequence_hand(finger):
    """Fingertips 0.3 palm lengths apart; the thumb on `finger`, or well away from all of them for None."""
    p = np.zeros((21, 3), np.float32)
    p[:, :2] = 0.5
    p[0] = (0.5, 0.6, 0)
    p[9] = (0.5, 0.5, 0)            # palm length 0.1
    tips = {"index": 8, "middle": 12, "ring": 16, "little": 20}
    for k, i in enumerate(tips.values()):
        p[i] = (0.40 + 0.03 * k, 0.30, 0)
    p[4] = p[tips[finger]] if finger else (0.45, 0.42, 0)
    return p


def feed_sequence(ex, fingers):
    for i, finger in enumerate(fingers):
        ex.update(HandFrame(t=i * 0.07, points=sequence_hand(finger), score=0.9))
    return ex


def test_finger_sequence_ignores_a_one_frame_glitch():
    ex = feed_sequence(FingerSequence(), [None, "index", "index", None, None, "little", None, None,
                                          "middle", "middle", None, "ring", "ring", None, "little", "little", None])
    assert ex.touches == ["index", "middle", "ring", "little"] and ex.sequences == 1


def test_finger_sequence_counts_a_slide_to_the_next_finger():
    ex = feed_sequence(FingerSequence(), [None] + [f for f in FingerSequence.ORDER for _ in range(3)] + [None])
    assert ex.touches == FingerSequence.ORDER and ex.sequences == 1


def test_finger_sequence_held_touch_counts_once():
    ex = feed_sequence(FingerSequence(), [None] + ["index"] * 30)
    assert ex.touches == ["index"]


def test_low_confidence_frames_skipped():
    ex = FingerTap()
    ex.update(HandFrame(t=0, points=make_hand(1.0), score=0.1))
    assert ex.dropped == 1


def test_session_log(tmp_path):
    p = tmp_path / "s.csv"
    log_session(p, {"exercise": "finger_tap", "count": 5}, "right", "synthetic")
    log_session(p, {"exercise": "finger_tap", "count": 6, "partial_resets": 2,
                    "in_range_reps": 4, "in_range_pct": 0.8}, "right", "synthetic")
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    with p.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[-1]["partial_resets"] == "2" and rows[-1]["in_range_reps"] == "4"
    assert float(rows[-1]["in_range_pct"]) == 0.8
    assert "in_range_pct" in lines[0]


def test_precise_landmarks_replaces_the_int8_model_with_the_float_one():
    from handrehab.backends.blaze import BlazeHandTracker
    palm, int8, float32 = object(), object(), object()
    tracker = BlazeHandTracker(palm, int8, min_presence=0.6)
    tracker.fallback_landmark = float32
    tracker.placement = {"palm": "cpu", "landmark": "edgetpu"}
    tracker.use_precise_landmarks()
    assert tracker.landmark is float32 and tracker.fallback_landmark is None
    assert tracker.placement == {"palm": "cpu", "landmark": "cpu"} and tracker.min_presence == 0.5
    tracker.use_precise_landmarks()   # idempotent
    assert tracker.landmark is float32
