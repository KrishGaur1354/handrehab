"""Inference engines for the two-stage pipeline.

Every engine exposes `run(image) -> list[np.ndarray]`, where `image` is float32 HxWx3 RGB in [0, 1], and
returns de-quantised float32 outputs. Quantisation, delegates and device handling stay inside the engine.
"""
from __future__ import annotations

import platform
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np

EDGETPU_LIB = {"Linux": "libedgetpu.so.1", "Darwin": "libedgetpu.1.dylib", "Windows": "edgetpu.dll"}


def tflite_runtime():
    """Return (Interpreter, load_delegate, runtime_name) from the first available TFLite runtime."""
    try:
        from tflite_runtime.interpreter import Interpreter, load_delegate
        return Interpreter, load_delegate, "tflite_runtime"
    except ImportError:
        pass
    try:
        from ai_edge_litert.interpreter import Interpreter, load_delegate
        return Interpreter, load_delegate, "ai_edge_litert"
    except ImportError:
        pass
    try:
        import tensorflow as tf
        return tf.lite.Interpreter, tf.lite.experimental.load_delegate, "tensorflow"
    except ImportError:
        raise ImportError("no TFLite runtime: pip install ai-edge-litert (or tflite-runtime on the Pi)") from None


class TFLiteEngine:
    """TFLite / LiteRT interpreter, CPU (XNNPACK) or Coral Edge TPU via the libedgetpu delegate."""

    def __init__(self, model_path, threads: int = 4, edgetpu: bool = False, device: Optional[str] = None):
        Interpreter, load_delegate, self.runtime = tflite_runtime()
        model_path = str(model_path)
        if not Path(model_path).exists():
            raise FileNotFoundError(f"model not found: {model_path}")
        delegates = None
        self.on_edgetpu = edgetpu and "edgetpu" in Path(model_path).name
        if self.on_edgetpu:
            lib = EDGETPU_LIB.get(platform.system(), "libedgetpu.so.1")
            options = {"device": device} if device else {}
            try:
                delegates = [load_delegate(lib, options)]
            except (ValueError, OSError) as exc:
                raise RuntimeError(f"Edge TPU not available ({lib}): {exc}. Is the Coral plugged into a USB 3 "
                                   "port and libedgetpu1-std installed?") from exc
        self.it = Interpreter(model_path=model_path, experimental_delegates=delegates, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.outs = sorted(self.it.get_output_details(), key=lambda d: d["name"])
        self.input_shape = tuple(self.inp["shape"][1:3])
        self.quantized = self.inp["dtype"] != np.float32

    def run(self, image: np.ndarray) -> List[np.ndarray]:
        d = self.inp
        if d["dtype"] == np.float32:
            x = image[None].astype(np.float32, copy=False)
        else:
            scale, zero = d["quantization"]
            info = np.iinfo(d["dtype"])
            x = np.clip(np.round(image / (scale or 1.0) + zero), info.min, info.max).astype(d["dtype"])[None]
        self.it.set_tensor(d["index"], x)
        self.it.invoke()
        results = []
        for o in self.outs:
            y = self.it.get_tensor(o["index"])
            if y.dtype != np.float32:
                scale, zero = o["quantization"]
                y = (y.astype(np.float32) - zero) * (scale or 1.0)
            results.append(y)
        return results


class HailoEngine:
    """HailoRT InferModel engine (hailort >= 4.18). Both HEFs share one VDevice through the round-robin
    scheduler, so palm detection and landmarks can run back to back on the same Hailo-8 without manual
    network-group switching. Inputs are fed as uint8 pixels: Model Zoo HEFs fold normalisation in."""

    _lock = threading.Lock()
    _vdevice = None
    _users = 0

    def __init__(self, hef_path, input_scale: float = 255.0, timeout_ms: int = 1000):
        from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice
        if not Path(hef_path).exists():
            raise FileNotFoundError(f"HEF not found: {hef_path} (see scripts/get_hailo_models.sh)")
        with HailoEngine._lock:
            if HailoEngine._vdevice is None:
                params = VDevice.create_params()
                params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
                HailoEngine._vdevice = VDevice(params)
            HailoEngine._users += 1
        self.input_scale, self.timeout_ms = input_scale, timeout_ms
        self.model = HailoEngine._vdevice.create_infer_model(str(hef_path))
        self.model.set_batch_size(1)
        self.model.input().set_format_type(FormatType.UINT8)
        for out in self.model.outputs:
            out.set_format_type(FormatType.FLOAT32)
        self._configured_ctx = self.model.configure()
        self.configured = self._configured_ctx.__enter__()
        self.output_names = sorted(o.name for o in self.model.outputs)
        self.input_shape = tuple(self.model.input().shape[:2])
        self.bindings = self.configured.create_bindings(output_buffers={
            n: np.empty(self.model.output(n).shape, dtype=np.float32) for n in self.output_names})

    def run(self, image: np.ndarray) -> List[np.ndarray]:
        pixels = np.ascontiguousarray(np.clip(np.round(image * self.input_scale), 0, 255).astype(np.uint8))
        self.bindings.input().set_buffer(pixels)
        self.configured.run([self.bindings], self.timeout_ms)
        return [np.array(self.bindings.output(n).get_buffer(), dtype=np.float32) for n in self.output_names]

    def telemetry(self) -> dict:
        """Hailo-8 die temperature, when the firmware exposes it."""
        try:
            dev = HailoEngine._vdevice.get_physical_devices()[0]
            temp = dev.control.get_chip_temperature()
            return {"accel_temp_c": float(max(temp.ts0_temperature, temp.ts1_temperature))}
        except Exception:
            return {}

    def close(self) -> None:
        try:
            self._configured_ctx.__exit__(None, None, None)
        finally:
            with HailoEngine._lock:
                HailoEngine._users -= 1
                if HailoEngine._users <= 0 and HailoEngine._vdevice is not None:
                    try:
                        HailoEngine._vdevice.release()
                    except Exception:
                        pass
                    HailoEngine._vdevice = None
