"""Device fingerprint: which board, OS, accelerators and runtime versions a measurement came from.

Every benchmark result embeds this, so a number in the report can always be traced to its hardware.
"""
from __future__ import annotations

import glob
import importlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

from . import models

CORAL_USB_IDS = {("1a6e", "089a"), ("18d1", "9302")}   # before / after firmware load


def board_model() -> str:
    for path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            return Path(path).read_bytes().rstrip(b"\x00").decode(errors="replace").strip()
        except OSError:
            continue
    return f"{platform.system()} {platform.machine()} ({platform.processor() or 'unknown CPU'})"


def board_short(model: Optional[str] = None) -> str:
    model = model or board_model()
    for key, short in (("Raspberry Pi 5", "pi5"), ("Raspberry Pi 4", "pi4"), ("Raspberry Pi 3", "pi3"),
                       ("Compute Module 5", "cm5"), ("Compute Module 4", "cm4")):
        if key in model:
            return short
    return (platform.machine() or "pc").lower().replace("amd64", "x86_64")


def coral_usb_present() -> bool:
    for vendor_file in glob.glob("/sys/bus/usb/devices/*/idVendor"):
        try:
            vendor = Path(vendor_file).read_text().strip()
            product = (Path(vendor_file).parent / "idProduct").read_text().strip()
        except OSError:
            continue
        if (vendor, product) in CORAL_USB_IDS:
            return True
    lsusb = shutil.which("lsusb")
    if lsusb:
        try:
            out = subprocess.run([lsusb], capture_output=True, text=True, timeout=2).stdout.lower()
            return any(f"{v}:{p}" in out for v, p in CORAL_USB_IDS)
        except (OSError, subprocess.SubprocessError):
            pass
    return False


def coral_usb_speed() -> Optional[str]:
    """USB link speed of the Coral in Mb/s ("5000" = USB 3). A USB 2 port cuts Coral throughput sharply."""
    for vendor_file in glob.glob("/sys/bus/usb/devices/*/idVendor"):
        try:
            vendor = Path(vendor_file).read_text().strip()
            product = (Path(vendor_file).parent / "idProduct").read_text().strip()
            if (vendor, product) in CORAL_USB_IDS:
                return (Path(vendor_file).parent / "speed").read_text().strip()
        except OSError:
            continue
    return None


def hailo_present() -> bool:
    return bool(glob.glob("/dev/hailo*"))


def _version(module: str) -> Optional[str]:
    try:
        mod = importlib.import_module(module)
    except Exception:
        return None
    return getattr(mod, "__version__", "installed")


def runtime_versions() -> Dict[str, Optional[str]]:
    versions = {"python": platform.python_version()}
    for name, module in (("numpy", "numpy"), ("opencv", "cv2"), ("mediapipe", "mediapipe"),
                         ("tflite_runtime", "tflite_runtime"), ("ai_edge_litert", "ai_edge_litert"),
                         ("hailort", "hailo_platform"), ("picamera2", "picamera2"), ("psutil", "psutil")):
        versions[name] = _version(module)
    return versions


def os_release() -> str:
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip('"')
    except OSError:
        pass
    return f"{platform.system()} {platform.release()}"


def edgetpu_library() -> bool:
    return any(Path(p).exists() for p in ("/usr/lib/aarch64-linux-gnu/libedgetpu.so.1",
                                          "/usr/lib/x86_64-linux-gnu/libedgetpu.so.1",
                                          "/usr/lib/libedgetpu.so.1"))


def fingerprint() -> Dict:
    model = board_model()
    return {
        "board": model, "board_short": board_short(model), "os": os_release(),
        "kernel": platform.release(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
        "accelerators": {"coral_usb": coral_usb_present(), "coral_usb_speed_mbps": coral_usb_speed(),
                         "coral_pcie": bool(glob.glob("/dev/apex_*")), "hailo": hailo_present(),
                         "libedgetpu": edgetpu_library()},
        "runtimes": runtime_versions(),
    }


# Names used on the slides: "CPU" is the TFLite + XNNPACK (4 threads) two-stage pipeline.
CONFIG_NAMES = {"tflite": "cpu", "coral": "coral", "hailo": "hailo", "mediapipe": "mediapipe", "synthetic": "synthetic"}
# The proposal's five benchmark configurations.
PROPOSAL_CONFIGS = [("pi4-cpu", "Pi 4", "CPU (TFLite + XNNPACK, 4 threads)"),
                    ("pi4-coral", "Pi 4", "Coral USB Edge TPU (INT8)"),
                    ("pi5-cpu", "Pi 5", "CPU (TFLite + XNNPACK, 4 threads)"),
                    ("pi5-coral", "Pi 5", "Coral USB Edge TPU (INT8)"),
                    ("pi5-hailo", "Pi 5", "Hailo-8 AI HAT+ (HEF)")]


def config_label(backend: str, fp: Optional[Dict] = None) -> str:
    """Short config name used in reports, e.g. 'pi5-hailo', 'pi4-coral', 'pi5-cpu', 'x86_64-cpu'."""
    fp = fp or fingerprint()
    return f"{fp['board_short']}-{CONFIG_NAMES.get(backend, backend)}"


def backend_status(fp: Optional[Dict] = None) -> Dict[str, Tuple[bool, str]]:
    """Which back-ends can run here, with a one-line reason for each."""
    fp = fp or fingerprint()
    rt, acc = fp["runtimes"], fp["accelerators"]
    has_tflite = bool(rt.get("tflite_runtime") or rt.get("ai_edge_litert"))
    out = {"mediapipe": (bool(rt.get("mediapipe")) and models.TASK_PATH.exists(),
                         "ready" if rt.get("mediapipe") and models.TASK_PATH.exists()
                         else "needs mediapipe and models/hand_landmarker.task")}
    out["tflite"] = (has_tflite and (models.TASK_PATH.exists() or models.CPU_PALM.exists()),
                     "ready" if has_tflite else "needs ai-edge-litert or tflite-runtime")
    coral_models = models.CORAL_LANDMARK.exists()
    coral_hw = acc["coral_usb"] or acc["coral_pcie"]
    if not coral_hw:
        coral_reason = "no Coral device found"
    elif not coral_models:
        coral_reason = "Coral found; build the INT8 models (scripts/build_coral_models.sh)"
    elif not has_tflite:
        coral_reason = "needs tflite-runtime"
    else:
        coral_reason = ("ready" if models.CORAL_PALM.exists() else "ready (hybrid: palm detector on CPU)") + (
            "" if acc.get("coral_usb_speed_mbps") in (None, "5000")
                                  else f" (warning: USB link {acc['coral_usb_speed_mbps']} Mb/s, use a USB 3 port)")
    out["coral"] = (coral_hw and coral_models and has_tflite, coral_reason)
    hailo_models = models.HAILO_LANDMARK.exists()          # palm HEF optional: palm detector falls back to CPU
    if not acc["hailo"]:
        hailo_reason = "no Hailo device (/dev/hailo0)"
    elif not rt.get("hailort"):
        hailo_reason = "Hailo found; install hailo-all (HailoRT Python)"
    elif not hailo_models:
        hailo_reason = "Hailo found; fetch HEFs (scripts/get_hailo_models.sh)"
    else:
        hailo_reason = "ready"
    out["hailo"] = (acc["hailo"] and bool(rt.get("hailort")) and hailo_models, hailo_reason)
    out["synthetic"] = (True, "ready (no camera; logic tests only)")
    return out
