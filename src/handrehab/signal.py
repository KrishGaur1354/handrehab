"""Cycle counting with hysteresis (no hardware dependencies)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Cycle:
    t_start: float
    t_end: float
    amplitude: float  # max - min of the signal during the cycle


@dataclass
class HysteresisCounter:
    """Counts one cycle each time the signal goes high (>= hi) and then back low (<= lo).

    hi > lo gives noise immunity. A cycle is stamped when the signal returns low.
    """
    lo: float
    hi: float
    cycles: List[Cycle] = field(default_factory=list)
    _state: str = "init"          # "init" | "low" | "high"
    _t_start: float = 0.0
    _vmin: float = float("inf")
    _vmax: float = float("-inf")

    def update(self, t: float, v: float) -> bool:
        """Feed one sample. Returns True if a cycle just completed. NaN is ignored."""
        if v != v:
            return False
        self._vmin = min(self._vmin, v)
        self._vmax = max(self._vmax, v)
        done = False
        if self._state in ("init", "low"):
            if v >= self.hi:
                self._state, self._t_start = "high", t
            elif self._state == "init" and v <= self.lo:
                self._state = "low"
                self._vmin, self._vmax = v, v
        elif self._state == "high" and v <= self.lo:
            self.cycles.append(Cycle(self._t_start, t, self._vmax - self._vmin))
            self._state = "low"
            self._vmin, self._vmax = v, v
            done = True
        return done

    def reset_partial(self) -> None:
        """Cancel a cycle in progress without discarding already completed cycles.

        Used after a long tracking gap or a pause: the movement may have continued while the hand was
        not observed, so completing it on return would add a repetition that never happened in view.
        """
        if self._state == "high":
            self._state = "init"
        self._t_start = 0.0
        self._vmin = float("inf")
        self._vmax = float("-inf")

    @property
    def mid_cycle(self) -> bool:
        """True between crossing `hi` and returning below `lo`."""
        return self._state == "high"

    @property
    def count(self) -> int:
        return len(self.cycles)


def summarize(cycles: List[Cycle], duration: float) -> dict:
    """Rate, amplitude, slowing and pauses from completed cycles."""
    n = len(cycles)
    out = {"count": n, "rate_hz": n / duration if duration > 0 else 0.0,
           "mean_amplitude": 0.0, "amplitude_decay": 0.0, "slowing": 0.0, "pauses": 0}
    if n == 0:
        return out
    amps = [c.amplitude for c in cycles]
    out["mean_amplitude"] = sum(amps) / n
    if n >= 4:
        h = n // 2
        a1, a2 = sum(amps[:h]) / h, sum(amps[h:]) / (n - h)
        out["amplitude_decay"] = (a1 - a2) / a1 if a1 > 0 else 0.0  # >0: amplitude shrinks
        d = [cycles[i].t_end - cycles[i - 1].t_end for i in range(1, n)]
        k = len(d) // 2
        d1, d2 = sum(d[:k]) / k, sum(d[k:]) / (len(d) - k)
        out["slowing"] = (d2 - d1) / d1 if d1 > 0 else 0.0          # >0: getting slower
    if n >= 3:
        d = sorted(cycles[i].t_end - cycles[i - 1].t_end for i in range(1, n))
        med = d[len(d) // 2]
        out["pauses"] = sum(1 for x in d if x > 2.0 * med)
    return out
