"""Hardware telemetry: SoC temperature, throttling, ARM clock, CPU load, memory and (Pi 5) PMIC power.

A background `TelemetrySampler` polls once per second, so the measurement does not slow the vision loop.
Every reader returns None when a sensor is unavailable (e.g. on a laptop), never raising.
"""
from __future__ import annotations

import re
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

THROTTLE_FLAGS = {0: "under-voltage", 1: "arm frequency capped", 2: "throttled", 3: "soft temperature limit"}
_VCGENCMD = shutil.which("vcgencmd")


def _vcgencmd(*args: str) -> Optional[str]:
    if not _VCGENCMD:
        return None
    try:
        return subprocess.run([_VCGENCMD, *args], capture_output=True, text=True, timeout=1).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def soc_temp_c() -> Optional[float]:
    out = _vcgencmd("measure_temp")
    if out and "=" in out:
        try:
            return float(out.split("=")[1].split("'")[0])
        except ValueError:
            pass
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
    except (OSError, ValueError):
        return None


def arm_clock_mhz() -> Optional[float]:
    try:
        return int(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read_text()) / 1000.0
    except (OSError, ValueError):
        pass
    out = _vcgencmd("measure_clock", "arm")
    if out and "=" in out:
        try:
            return int(out.split("=")[1]) / 1e6
        except ValueError:
            pass
    return None


def throttled_raw() -> Optional[int]:
    out = _vcgencmd("get_throttled")
    if out and "=" in out:
        try:
            return int(out.split("=")[1], 16)
        except ValueError:
            pass
    return None


def decode_throttled(value: Optional[int]) -> Dict[str, List[str]]:
    """vcgencmd get_throttled bits: 0-3 are active now, 16-19 have occurred since boot."""
    if value is None:
        return {"now": [], "since_boot": []}
    return {"now": [name for bit, name in THROTTLE_FLAGS.items() if value & (1 << bit)],
            "since_boot": [name for bit, name in THROTTLE_FLAGS.items() if value & (1 << (bit + 16))]}


_PMIC_LINE = re.compile(r"^\s*(\S+)_(A|V)\s+(?:current|volt)\(\d+\)=([\d.]+)[AV]\s*$")


def parse_pmic(text: str) -> Optional[float]:
    """Sum V x I over the Pi 5 PMIC rails reported by `vcgencmd pmic_read_adc`."""
    amps, volts = {}, {}
    for line in text.splitlines():
        m = _PMIC_LINE.match(line)
        if m:
            (amps if m.group(2) == "A" else volts)[m.group(1)] = float(m.group(3))
    rails = set(amps) & set(volts)
    if not rails:
        return None
    return sum(amps[r] * volts[r] for r in rails)


def pmic_power_w() -> Optional[float]:
    """Raspberry Pi 5 only. Covers the SoC/RAM/IO rails, not USB devices or a HAT on its own supply,
    so use an inline USB-C meter for whole-system power (pass it to the benchmark as --wall-watts)."""
    out = _vcgencmd("pmic_read_adc")
    return parse_pmic(out) if out else None


def read_once() -> Dict:
    sample = {"t": time.time(), "soc_temp_c": soc_temp_c(), "arm_clock_mhz": arm_clock_mhz(),
              "throttled": throttled_raw(), "pmic_power_w": pmic_power_w()}
    try:
        import psutil
        sample["cpu_pct"] = psutil.cpu_percent(interval=None)
        sample["cpu_per_core"] = psutil.cpu_percent(interval=None, percpu=True)
        vm = psutil.virtual_memory()
        sample["mem_used_mb"] = (vm.total - vm.available) / 2 ** 20
        sample["proc_rss_mb"] = psutil.Process().memory_info().rss / 2 ** 20
    except Exception:
        pass
    return sample


class TelemetrySampler:
    """Polls `read_once` (plus optional extra probes, e.g. the Hailo die temperature) every `interval` s."""

    def __init__(self, interval: float = 1.0, extra: Optional[List[Callable[[], Dict]]] = None):
        self.interval = interval
        self.extra = list(extra or [])
        self.samples: List[Dict] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def start(self) -> "TelemetrySampler":
        try:
            import psutil
            psutil.cpu_percent(interval=None, percpu=True)   # prime the counters
        except Exception:
            pass
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="telemetry", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            sample = read_once()
            for probe in self.extra:
                try:
                    sample.update(probe() or {})
                except Exception:
                    pass
            with self._lock:
                self.samples.append(sample)

    def stop(self) -> List[Dict]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        return self.snapshot()

    def snapshot(self) -> List[Dict]:
        with self._lock:
            return list(self.samples)

    def latest(self) -> Dict:
        with self._lock:
            return dict(self.samples[-1]) if self.samples else {}

    def clear(self) -> None:
        with self._lock:
            self.samples.clear()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


def summarize_samples(samples: List[Dict]) -> Dict:
    """Mean / max of each telemetry channel plus throttle events over a run."""
    def values(key):
        return [s[key] for s in samples if isinstance(s.get(key), (int, float))]

    out: Dict = {"telemetry_samples": len(samples)}
    for key in ("soc_temp_c", "arm_clock_mhz", "pmic_power_w", "cpu_pct", "mem_used_mb", "proc_rss_mb",
                "accel_temp_c"):
        v = values(key)
        out[f"{key}_mean"] = statistics.fmean(v) if v else None
        out[f"{key}_max"] = max(v) if v else None
    clock = values("arm_clock_mhz")
    out["arm_clock_mhz_min"] = min(clock) if clock else None
    flags = [s.get("throttled") for s in samples if s.get("throttled") is not None]
    active = [f for f in flags if f & 0xF]
    out["throttle_samples"] = len(active)
    out["throttle_events"] = sorted({n for f in active for n in decode_throttled(f)["now"]})
    out["throttled_raw_end"] = hex(flags[-1]) if flags else None
    return out
