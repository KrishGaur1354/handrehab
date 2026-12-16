"""Exercise logic: turns HandFrames into counts and metrics."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .landmarks import FINGERTIPS, THUMB_TIP, HandFrame, norm_dist, openness, tap_signal
from .signal import Cycle, HysteresisCounter, summarize


class Exercise:
    name = "base"
    signal_label = ""

    def __init__(self, min_score: float = 0.5, max_gap_s: float = 0.75):
        self.min_score = min_score
        # A longer gap means the hand left view (or practice was paused): a movement that spans it was
        # not observed, so it must not be completed into a repetition when tracking resumes.
        self.max_gap_s = max_gap_s
        self.t0: Optional[float] = None
        self.t_last = 0.0
        self.frames = 0
        self.dropped = 0
        self.last_value: Optional[float] = None
        self.partial_resets = 0
        self._last_valid_t: Optional[float] = None

    def _valid(self, f: HandFrame) -> bool:
        self.frames += 1
        if self.t0 is None:
            self.t0 = f.t
        self.t_last = f.t
        ok = f.points is not None and f.score >= self.min_score
        if not ok:
            self.dropped += 1
            self.last_value = None
            return False
        if self._last_valid_t is not None and f.t - self._last_valid_t > self.max_gap_s:
            self._on_gap()
        self._last_valid_t = f.t
        return True

    def _on_gap(self) -> None:
        """Called when tracking resumes after a gap longer than `max_gap_s`."""

    def cancel_partial(self) -> None:
        """Drop a movement in progress without touching completed repetitions (pause or hand loss)."""
        self._on_gap()
        self._last_valid_t = None

    def update(self, f: HandFrame) -> None:
        raise NotImplementedError

    def signal(self, points) -> Optional[float]:
        """The 1-D movement signal this exercise counts on (for live plots and calibration)."""
        return None

    @property
    def thresholds(self) -> Optional[Tuple[float, float]]:
        return None

    @property
    def count(self) -> int:
        raise NotImplementedError

    @property
    def last_cycle(self) -> Optional[Cycle]:
        return None

    def metrics(self) -> Dict:
        dur = (self.t_last - self.t0) if self.t0 is not None else 0.0
        return {"exercise": self.name, "duration_s": dur, "frames": self.frames,
                "dropout_frames": self.dropped, "partial_resets": self.partial_resets}


class _CycleExercise(Exercise):
    def __init__(self, lo: float, hi: float, **kw):
        super().__init__(**kw)
        if not lo < hi:
            raise ValueError(f"low threshold {lo} must be below high threshold {hi}")
        self.counter = HysteresisCounter(lo=lo, hi=hi)

    def signal(self, points) -> Optional[float]:
        raise NotImplementedError

    def update(self, f: HandFrame) -> None:
        if self._valid(f):
            self.last_value = self.signal(f.points)
            self.counter.update(f.t, self.last_value)

    def _on_gap(self) -> None:
        if self.counter.mid_cycle:
            self.partial_resets += 1
        self.counter.reset_partial()

    @property
    def thresholds(self) -> Tuple[float, float]:
        return self.counter.lo, self.counter.hi

    @property
    def count(self) -> int:
        return self.counter.count

    @property
    def last_cycle(self) -> Optional[Cycle]:
        return self.counter.cycles[-1] if self.counter.cycles else None

    def metrics(self) -> Dict:
        m = super().metrics()
        m.update(summarize(self.counter.cycles, m["duration_s"]))
        m.update(threshold_lo=self.counter.lo, threshold_hi=self.counter.hi)
        return m


class FingerTap(_CycleExercise):
    """Thumb-index tapping. One tap = fingers apart (>= hi) then touching (<= lo), palm-normalised."""
    name = "finger_tap"
    signal_label = "Thumb-index gap (palm lengths)"

    def __init__(self, lo: float = 0.25, hi: float = 0.60, **kw):
        super().__init__(lo, hi, **kw)

    def signal(self, points):
        return tap_signal(points)


class OpenClose(_CycleExercise):
    """Open/close hand. One cycle = open (>= hi) then closed (<= lo)."""
    name = "open_close"
    signal_label = "Hand openness (palm lengths)"

    def __init__(self, lo: float = 1.0, hi: float = 1.6, **kw):
        super().__init__(lo, hi, **kw)

    def signal(self, points):
        return openness(points)


class FingerSequence(Exercise):
    """Thumb touches index, middle, ring, little in order. Counts ordered touches and full sequences."""
    name = "finger_sequence"
    signal_label = "Thumb to nearest fingertip (palm lengths)"
    ORDER = ["index", "middle", "ring", "little"]

    def __init__(self, touch: float = 0.30, release: float = 0.50, confirm: int = 2,
                 switch_margin: float = 0.10, **kw):
        super().__init__(**kw)
        self.touch, self.release = touch, release
        # A touch needs `confirm` consecutive frames on the same finger, so one bad landmark frame is not a touch.
        # Fingertips sit closer together than `release`, so a thumb sliding to the next finger never releases the
        # previous one: another finger takes over once it is nearer by `switch_margin` palm lengths.
        self.confirm, self.switch_margin = confirm, switch_margin
        self._candidate: Optional[str] = None
        self._candidate_frames = 0
        self.touching: Optional[str] = None
        self.touches: List[str] = []
        self.correct = 0
        self.sequences = 0
        self._expected = 0
        self._suppress_until_release = False

    @property
    def expected_finger(self) -> str:
        return self.ORDER[self._expected]

    @property
    def thresholds(self) -> Tuple[float, float]:
        return self.touch, self.release

    def signal(self, points):
        return min(norm_dist(points, THUMB_TIP, i) for i in FINGERTIPS.values())

    def _on_gap(self) -> None:
        # Do not count the same held touch twice if the hand disappears and comes back still touching.
        if self.touching is not None:
            self.partial_resets += 1
        self.touching = None
        self._candidate = None
        self._suppress_until_release = True

    def update(self, f: HandFrame) -> None:
        if not self._valid(f):
            return
        d = {n: norm_dist(f.points, THUMB_TIP, i) for n, i in FINGERTIPS.items()}
        self.last_value = min(d.values())
        if self._suppress_until_release:
            if self.last_value >= self.release:
                self._suppress_until_release = False
            return
        name = min(d, key=d.get)
        if self.touching is not None:
            if d[self.touching] >= self.release:
                self.touching = None
            elif not (name != self.touching and d[name] <= self.touch
                      and d[self.touching] - d[name] >= self.switch_margin):
                self._candidate = None
                return
        if d[name] > self.touch:
            self._candidate = None
            return
        if name != self._candidate:
            self._candidate, self._candidate_frames = name, 0
        self._candidate_frames += 1
        if self._candidate_frames >= self.confirm:
            self._candidate = None
            self.touching = name
            self.touches.append(name)
            if name == self.ORDER[self._expected]:
                self.correct += 1
                self._expected += 1
                if self._expected == len(self.ORDER):
                    self.sequences += 1
                    self._expected = 0
            else:
                self._expected = 1 if name == self.ORDER[0] else 0

    @property
    def count(self) -> int:
        return self.sequences

    def metrics(self) -> Dict:
        m = super().metrics()
        m.update({"count": self.sequences, "touches": len(self.touches), "correct_touches": self.correct,
                  "sequences": self.sequences,
                  "touch_accuracy": self.correct / len(self.touches) if self.touches else 0.0})
        return m


EXERCISES = {c.name: c for c in (FingerTap, OpenClose, FingerSequence)}
LABELS = {"finger_tap": "Finger tapping", "open_close": "Open and close", "finger_sequence": "Finger sequence"}


def make_exercise(name: str, calibration=None) -> Exercise:
    """Create an exercise, using personal thresholds when a calibration is supplied."""
    cls = EXERCISES[name]
    if calibration is not None and issubclass(cls, _CycleExercise):
        return cls(lo=calibration.lo, hi=calibration.hi)
    return cls()
