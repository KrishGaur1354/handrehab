"""Two-stage pipeline, telemetry, calibration, smoothing and benchmark/report tests (no hardware needed)."""
import math

import numpy as np
import pytest

from handrehab.backends.blaze import (BlazeHandTracker, Roi, decode_palms, landmarks_to_roi, palm_to_roi,
                                      split_landmark_outputs, split_palm_outputs, ssd_anchors, weighted_nms)
from handrehab.backends.synthetic import SyntheticTracker, make_hand
from handrehab.calibration import CalibrationError, ProfileStore, fit, range_percent
from handrehab.exercises import FingerTap, make_exercise
from handrehab.filters import LandmarkSmoother, OneEuroFilter
from handrehab.telemetry import decode_throttled, parse_pmic, summarize_samples


# ---------------------------------------------------------------- anchors / decoding
def test_anchor_layout_matches_blazepalm_lite():
    a = ssd_anchors()
    assert a.shape == (2016, 2)
    assert np.allclose(a[0], [0.5 / 24, 0.5 / 24]) and np.allclose(a[1], a[0])   # 2 anchors per 24x24 cell
    assert np.allclose(a[1152], [0.5 / 12, 0.5 / 12])                           # then 6 per 12x12 cell
    assert np.allclose(a[1152:1158], a[1152])


def test_hailo_split_outputs_equal_tflite_layout():
    rng = np.random.default_rng(0)
    boxes, scores = rng.normal(size=(2016, 18)), rng.normal(size=(2016,))
    tflite = [boxes[None], scores[None, :, None]]
    hailo = [scores[1152:].reshape(12, 12, 6), boxes[:1152].reshape(24, 24, 36),
             boxes[1152:].reshape(12, 12, 108), scores[:1152].reshape(24, 24, 2)]
    for outs in (tflite, hailo):
        b, s = split_palm_outputs(outs)
        assert np.allclose(b, boxes) and np.allclose(s, scores)


def test_decode_and_weighted_nms():
    anchors = ssd_anchors()
    raw = np.zeros((2016, 18), np.float32)
    logits = np.full(2016, -10.0, np.float32)
    for i, offset in ((300, 0.0), (301, 1.0)):            # two overlapping detections on one palm
        logits[i] = 4.0
        raw[i, :4] = (offset, 0, 40, 40)                    # +offset px, 40x40 px box
        raw[i, 4:] = 0.0
    scores, boxes, kps = decode_palms(raw, logits, anchors)
    assert len(scores) == 2 and np.allclose(boxes[0, 2:], 40 / 192)
    merged = weighted_nms(scores, boxes, kps)
    assert len(merged) == 1
    assert merged[0][1][0] == pytest.approx(anchors[300, 0] + 0.5 / 192, abs=1e-6)


# ---------------------------------------------------------------- ROI geometry
def test_roi_affine_maps_crop_corners_to_rotated_square():
    roi = Roi(cx=320, cy=240, size=100, rotation=math.pi / 2)
    corners = roi.corners()
    assert np.allclose(corners.mean(0), [320, 240])
    assert np.allclose(np.linalg.norm(corners[1] - corners[0]), 100)
    # crop "up" (top edge midpoint) must point along +x for a 90 degree hand
    top_mid = (corners[0] + corners[1]) / 2
    assert top_mid[0] > 320 + 40 and abs(top_mid[1] - 240) < 1e-6


def test_palm_roi_rotation_follows_hand_direction():
    upright = palm_to_roi(np.array([0.5, 0.5, 0.2, 0.2]), np.array([[0.5, 0.6], [0, 0], [0.5, 0.4]] + [[0, 0]] * 4),
                          640, 480)
    right = palm_to_roi(np.array([0.5, 0.5, 0.2, 0.2]), np.array([[0.4, 0.5], [0, 0], [0.6, 0.5]] + [[0, 0]] * 4),
                        640, 480)
    assert upright.rotation == pytest.approx(0.0, abs=1e-6)
    assert right.rotation == pytest.approx(math.pi / 2, abs=1e-6)
    assert upright.cy < 240                      # ROI shifted towards the fingers
    assert upright.size == pytest.approx(0.2 * 640 * 2.6)


def test_tracking_roi_from_landmarks():
    pts = make_hand(1.0, palm=0.2)[:, :2] * (640, 480)
    roi = landmarks_to_roi(pts)
    assert abs(roi.rotation) < 0.2               # upright synthetic hand
    assert roi.size > np.ptp(pts[:, 1])          # crop covers the whole hand


# ---------------------------------------------------------------- tracker with fake engines
class _FakePalm:
    def __init__(self):
        self.calls = 0

    def run(self, image):
        self.calls += 1
        raw = np.zeros((2016, 18), np.float32)
        logits = np.full(2016, -10.0, np.float32)
        logits[1152 + 6 * (6 * 12 + 6)] = 5.0     # a palm in the middle of the frame
        raw[1152 + 6 * (6 * 12 + 6), 2:4] = 48
        raw[1152 + 6 * (6 * 12 + 6), 4:6] = (0, 20)    # wrist below
        raw[1152 + 6 * (6 * 12 + 6), 8:10] = (0, -20)  # middle MCP above
        return [raw[None], logits[None, :, None]]


class _FakeLandmarks:
    def run(self, image):
        hand = make_hand(0.5, palm=0.25, center=(0.5, 0.55))
        lm = np.c_[hand[:, :2] * 224, np.zeros(21)].reshape(1, 63).astype(np.float32)
        return [lm, np.array([[0.97]]), np.array([[0.9]]), lm / 1000]


def test_blaze_tracker_detects_then_tracks():
    palm = _FakePalm()
    tracker = BlazeHandTracker(palm, _FakeLandmarks())
    frame = np.zeros((480, 640, 3), np.uint8)
    first = tracker.process(frame, 0.0)
    second = tracker.process(frame, 0.033)
    assert first.points is not None and first.detector_ran is True
    assert second.detector_ran is False and palm.calls == 1          # tracking shortcut skipped the detector
    assert first.handedness == "right" and first.score == pytest.approx(0.97)
    assert np.all((first.points[:, :2] > 0) & (first.points[:, :2] < 1))
    assert {"detect_ms", "landmark_ms", "prepost_ms", "tracker_ms"} <= set(first.timings)
    tracker.tracking = False
    tracker.process(frame, 0.066)
    assert palm.calls == 2


def test_landmark_output_split_prefers_screen_coordinates():
    screen = np.arange(63, dtype=np.float32) + 50
    lm, presence, handed = split_landmark_outputs([screen[None], np.array([[0.8]]), np.array([[0.1]]),
                                                   screen[None] / 1000])
    assert lm.shape == (21, 3) and lm[0, 0] == 50 and presence == 0.8 and handed == 0.1


# ---------------------------------------------------------------- telemetry
def test_throttle_flags_decode():
    flags = decode_throttled(0x50005)
    assert flags["now"] == ["under-voltage", "throttled"]
    assert flags["since_boot"] == ["under-voltage", "throttled"]


def test_pi5_pmic_power_parse():
    text = """     VDD_CORE_A current(7)=2.00000000A
     VDD_CORE_V volt(15)=0.80000000V
     3V3_SYS_A current(1)=0.10000000A
     3V3_SYS_V volt(9)=3.30000000V
     EXT5V_V volt(24)=5.10000000V"""
    assert parse_pmic(text) == pytest.approx(2.0 * 0.8 + 0.1 * 3.3)


def test_telemetry_summary_counts_throttle_samples():
    s = summarize_samples([{"soc_temp_c": 60, "throttled": 0}, {"soc_temp_c": 82, "throttled": 0x8}])
    assert s["soc_temp_c_max"] == 82 and s["throttle_samples"] == 1
    assert s["throttle_events"] == ["soft temperature limit"]


# ---------------------------------------------------------------- calibration / smoothing
def test_calibration_fits_personal_range(tmp_path):
    values = 0.45 + 0.2 * (0.5 + 0.5 * np.cos(np.linspace(0, 20 * np.pi, 300)))  # 10 cycles, 0.45-0.65 only
    cal = fit("finger_tap", "right", values)
    assert 0.45 < cal.lo < cal.hi < 0.65
    ex = make_exercise("finger_tap", cal)
    for i, v in enumerate(values):                   # default thresholds (0.25/0.60) would count ~0
        ex.counter.update(i / 30, float(v))
    assert ex.count >= 9
    assert range_percent(cal.span, cal) == pytest.approx(100)
    store = ProfileStore(tmp_path / "p.json")
    store.save(cal)
    assert store.get("finger_tap", "right").lo == pytest.approx(cal.lo)


def test_calibration_rejects_tiny_movement():
    with pytest.raises(CalibrationError):
        fit("finger_tap", "right", [0.5 + 0.01 * np.sin(i) for i in range(200)])


def test_one_euro_reduces_jitter():
    rng = np.random.default_rng(3)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    noisy = 1 + rng.normal(0, 0.02, 300)
    out = [f(i / 30, np.array([v]))[0] for i, v in enumerate(noisy)]
    assert np.std(out[50:]) < 0.5 * np.std(noisy[50:])


@pytest.mark.parametrize("hz", [1, 2, 3, 4, 5])
def test_smoothing_keeps_tap_count(hz):
    tracker, ex, smooth = SyntheticTracker(hz=hz, noise=0.004, seed=2), FingerTap(), LandmarkSmoother()
    for i in range(300):
        ex.update(smooth(tracker.process(None, i / 30)))
    assert abs(ex.count - 10 * hz) <= 1


# ---------------------------------------------------------------- benchmark -> report
def test_benchmark_and_report_roundtrip(tmp_path):
    from handrehab.bench import BenchConfig, load_results, run_benchmark, save
    from handrehab.report import matrix_rows, write_report
    res = run_benchmark(BenchConfig(backend="synthetic", source="synthetic", mode="offline", duration_s=1.5,
                                    warmup_frames=3, idle_s=0, offline_frames=5, truth_count=4, label="pi5-hailo"))
    assert res["summary"]["frames"] > 10 and res["summary"]["fps"] > 0
    assert "count_error_per_10s" in res["summary"] and "rate_error_hz" in res["summary"]
    path = save(res, tmp_path)
    loaded = load_results([path])
    assert loaded[0]["label"] == "pi5-hailo"
    rows = {m["config"]: m for m in matrix_rows(loaded)}
    assert rows["pi5-hailo"]["measured"] and not rows["pi4-cpu"]["measured"]
    out = write_report([path], tmp_path / "report.html")
    text = out["html"].read_text(encoding="utf-8")
    assert "five benchmark configurations" in text.lower() and "pi5-hailo" in text
    assert out["csv"].exists()


def test_tflite_cpu_backend_runs_if_available():
    pytest.importorskip("cv2")
    try:
        from handrehab.backends.engines import tflite_runtime
        tflite_runtime()
    except ImportError:
        pytest.skip("no TFLite runtime")
    from handrehab import models
    if not models.TASK_PATH.exists() and not models.CPU_PALM.exists():
        pytest.skip("models/hand_landmarker.task missing")
    from handrehab.backends import create_tracker
    with create_tracker("tflite") as tracker:
        hf = tracker.process(np.zeros((480, 640, 3), np.uint8), 0.0)
    assert hf.points is None and hf.detector_ran is True and "detect_ms" in hf.timings


# ---------------------------------------------------------------- evidence captures
def test_evidence_card_and_demo_benchmark(tmp_path):
    import time
    from handrehab.bench import load_results, result_from_live, save
    from handrehab.evidence import compose_card
    from handrehab.live import LiveSession
    from handrehab.report import matrix_rows, write_report
    s = LiveSession("synthetic", "synthetic", "finger_tap", "right").start()
    t0 = time.time()
    while s.state == "starting" and time.time() - t0 < 10:
        time.sleep(0.05)
    s.begin_counting()
    time.sleep(2.0)
    frame = s.snapshot()["frame"]
    info = {"config": "pi4-coral", "board": "test board", "placement_text": "landmarks on Coral TPU",
            "exercise_label": "Finger tapping", "hand": "right", "count": s.exercise.count, "elapsed_s": 2.0,
            "perf": s.window_stats(10), "telemetry": {}, "throttling": "n/a", "time": "now", "version": "test"}
    card = compose_card(frame, info, tmp_path / "card.png")
    from PIL import Image
    with Image.open(card) as img:
        assert img.size == (1600, 900)
    s.stop()
    res = result_from_live(s, [], [12.0, 15.0], [{"card": str(card)}])
    assert res is not None and res["config"]["mode"] == "demo" and res["summary"]["frames"] >= 10
    assert res["summary"]["count"] == s.exercise.count and "display_ms_mean" in res["summary"]
    res["label"] = "pi4-coral"
    path = save(res, tmp_path)
    rows = {m["config"]: m for m in matrix_rows(load_results([path]))}
    assert rows["pi4-coral"]["measured"] and rows["pi4-coral"]["fps_live"] > 0
    text = write_report([path], tmp_path / "report.html")["html"].read_text(encoding="utf-8")
    assert "card.png" in text and "Live demo evidence" in text


def test_handedness_flicker_does_not_break_tracking():
    """An INT8 handedness head that flickers must not drop tracking or re-run the palm detector."""
    class Flicker(_FakeLandmarks):
        def __init__(self):
            self.p_right = 0.9

        def run(self, image):
            lm, presence, _hand, world = super().run(image)
            return [lm, presence, np.array([[self.p_right]]), world]

    palm, lmk = _FakePalm(), Flicker()
    tracker = BlazeHandTracker(palm, lmk)
    tracker.select_hand("right")
    frame = np.zeros((480, 640, 3), np.uint8)
    assert tracker.process(frame, 0.0).handedness == "right"
    lmk.p_right = 0.1                                   # 3 frames of a confident "left" flicker
    for i in range(3):
        hf = tracker.process(frame, 0.03 * (i + 1))
        assert hf.handedness == "right" and hf.detector_ran is False
    assert palm.calls == 1 and tracker.handedness_flips_suppressed == 3
    lmk.p_right = 0.45                                  # unsure: never flips the label
    for i in range(20):
        assert tracker.process(frame, 0.2 + 0.03 * i).handedness == "right"
    lmk.p_right = 0.05                                  # a sustained, confident change is accepted
    sides = [tracker.process(frame, 1.0 + 0.03 * i).handedness for i in range(12)]
    assert sides[-1] == "left"


def test_quantised_landmark_model_needs_more_confidence():
    from handrehab.backends.tflite_backend import TFLiteTracker
    import handrehab.backends.tflite_backend as tb

    class Q:
        quantized, runtime, on_edgetpu = True, "fake", False

        def __init__(self, *a, **k):
            pass

        def run(self, image):
            return []

    orig = tb.TFLiteEngine
    tb.TFLiteEngine = Q
    try:
        t = TFLiteTracker(palm_model="p.tflite", landmark_model="l.tflite")
        assert t.min_presence == 0.6
    finally:
        tb.TFLiteEngine = orig


def test_unreliable_primary_landmarks_fall_back_to_float_model():
    class Bad(_FakeLandmarks):                       # an INT8 model stuck at "no idea": presence 0.50
        def run(self, image):
            lm, _p, hand, world = super().run(image)
            return [lm * 0, np.array([[0.50]]), hand, world]

    palm, good = _FakePalm(), _FakeLandmarks()
    tracker = BlazeHandTracker(palm, Bad())
    tracker.fallback_landmark = good
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(5):
        hf = tracker.process(frame, i * 0.03)
        assert hf.points is not None and hf.score == pytest.approx(0.97)
    assert tracker.fallback_frames == 5 and palm.calls == 1      # hand never lost, detector ran once
    plain = BlazeHandTracker(_FakePalm(), Bad(), min_presence=0.6)   # no safety net: the hand is dropped
    assert plain.process(frame, 0.0).points is None
