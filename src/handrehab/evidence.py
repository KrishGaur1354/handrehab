"""Evidence captures: a screenshot of the app window plus the live benchmark numbers at that moment.

Each capture writes three files to data/evidence/<config>/:
  <stamp>_<tab>_window.png   the real window as it looks on screen (grim on Wayland, scrot / Pillow on X11 and
                             Windows); skipped when the desktop does not allow screen grabs
  <stamp>_<tab>_card.png     a 16:9 slide-ready card: the camera frame next to the metrics; always produced
  <stamp>_<tab>.json         every number shown, plus config, device and model provenance

These are stills taken on request, stored only on this device. The app never records video.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EVIDENCE_DIR = Path("data/evidence")
CARD_SIZE = (1600, 900)


# --------------------------------------------------------------------------- window screenshot
def _is_blank(img) -> bool:
    lo, hi = img.convert("L").getextrema()
    return hi - lo < 4                       # all one colour: a locked screen or a failed grab


def _hex_rgb(color: str) -> Tuple[int, int, int]:
    color = color.lstrip("#")
    return tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))


def _shows_window(img, expect_rgb: Optional[Tuple[int, int, int]], tol: int = 24) -> bool:
    """A screen grab copies whatever is on top of the window's area. Check that the corners of the grab show
    the window's own background colour, so another app covering it is never saved."""
    if expect_rgb is None:
        return True
    rgb = img.convert("RGB")
    w, h = rgb.size
    for x, y in ((4, 4), (w - 5, 4), (4, h - 5), (w // 2, 3)):
        if any(abs(a - b) > tol for a, b in zip(rgb.getpixel((x, y)), expect_rgb)):
            return False
    return True


def grab_window(widget, path, expect_color: Optional[str] = None) -> Optional[str]:
    """Screenshot the Tk window `widget` to `path`. Returns the method used, or None if no method worked or the
    window was covered by something else. The window is raised and kept on top while the grab is taken."""
    import time
    expect = _hex_rgb(expect_color) if expect_color else None
    was_top = bool(widget.attributes("-topmost"))
    try:
        widget.lift()
        widget.attributes("-topmost", True)
        widget.update_idletasks()
        widget.update()
        time.sleep(0.25)                     # let the compositor draw the raised window
        widget.update()
        return _grab(widget, str(path), expect)
    finally:
        try:
            widget.attributes("-topmost", was_top)
        except Exception:
            pass


def _grab(widget, path: str, expect) -> Optional[str]:
    x, y = widget.winfo_rootx(), widget.winfo_rooty()
    w, h = widget.winfo_width(), widget.winfo_height()
    attempts: List[Tuple[str, Sequence[str]]] = []
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("grim"):
        attempts.append(("grim", ["grim", "-g", f"{x},{y} {w}x{h}", path]))
    if os.environ.get("DISPLAY") and shutil.which("scrot"):
        attempts.append(("scrot", ["scrot", "-o", "-a", f"{x},{y},{w},{h}", path]))

    def pillow() -> bool:
        from PIL import ImageGrab
        kw = {"all_screens": True} if platform.system() == "Windows" else {}
        img = ImageGrab.grab(bbox=(x, y, x + w, y + h), **kw)
        if _is_blank(img) or not _shows_window(img, expect):
            return False
        img.save(path)
        return True

    for name, cmd in attempts:
        try:
            if subprocess.run(cmd, capture_output=True, timeout=10).returncode == 0 and Path(path).exists():
                from PIL import Image
                with Image.open(path) as img:
                    ok = not _is_blank(img) and _shows_window(img, expect)
                if ok:
                    return name
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        if pillow():
            return "pillow"
    except Exception:
        pass
    if Path(path).exists():
        Path(path).unlink()
    return None


# --------------------------------------------------------------------------- evidence card
def _font(size: int, bold: bool = False):
    from PIL import ImageFont
    names = (["DejaVuSans-Bold.ttf", "segoeuib.ttf", "arialbd.ttf"] if bold
             else ["DejaVuSans.ttf", "segoeui.ttf", "arial.ttf"])
    for name in names + ["/usr/share/fonts/truetype/dejavu/" + names[0]]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _fmt(v, spec="{:.1f}", none="n/a"):
    return spec.format(v) if isinstance(v, (int, float)) else none


def card_rows(info: Dict) -> List[Tuple[str, str]]:
    p, t = info.get("perf", {}), info.get("telemetry", {})
    rows = [("Exercise", f"{info.get('exercise_label', '')} · {info.get('hand', '')} hand"),
            ("Repetitions", f"{info.get('count', 0)}  ({_fmt(info.get('per_minute'), '{:.0f}')} / min, "
                            f"{_fmt(info.get('elapsed_s'), '{:.0f}')} s)"),
            ("Pipeline FPS", f"{_fmt(p.get('fps'))}  (last {_fmt(p.get('window_s'), '{:.0f}')} s)"),
            ("Tracker latency", f"{_fmt(p.get('tracker_ms'))} ms mean · {_fmt(p.get('tracker_p95'))} ms p95"),
            ("Detector / landmarks", f"{_fmt(p.get('detect_ms'))} / {_fmt(p.get('landmark_ms'))} ms"),
            ("Detector runs", _fmt(p.get("detector_rate"), "{:.0%}")),
            ("To on-screen", f"{_fmt(info.get('display_ms'), '{:.0f}')} ms"),
            ("CPU load", _fmt(t.get("cpu_pct"), "{:.0f}%")),
            ("SoC temperature", _fmt(t.get("soc_temp_c"), "{:.1f} °C")),
            ("ARM clock", _fmt(t.get("arm_clock_mhz"), "{:.0f} MHz")),
            ("Throttling", info.get("throttling", "n/a"))]
    if t.get("pmic_power_w") is not None:
        rows.append(("Power (PMIC)", _fmt(t.get("pmic_power_w"), "{:.2f} W")))
    if info.get("accel_temp_c") is not None:
        rows.append(("Accelerator temp", _fmt(info.get("accel_temp_c"), "{:.0f} °C")))
    return rows


def compose_card(frame_bgr: Optional[np.ndarray], info: Dict, path, mirror: bool = True) -> Path:
    """Camera frame (with the hand overlay) on the left, the configuration and live metrics on the right."""
    from PIL import Image, ImageDraw
    W, H = CARD_SIZE
    card = Image.new("RGB", (W, H), (14, 20, 27))
    d = ImageDraw.Draw(card)
    left_w, pad = 1040, 28
    if frame_bgr is not None:
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        if mirror:
            rgb = rgb[:, ::-1]
        img = Image.fromarray(np.ascontiguousarray(rgb))
        img.thumbnail((left_w - 2 * pad, H - 2 * pad))
        card.paste(img, (pad + (left_w - 2 * pad - img.width) // 2, (H - img.height) // 2))
    else:
        d.text((pad + 40, H // 2), "No camera frame (capture taken outside a practice)", fill=(159, 176, 190),
               font=_font(26))
    x = left_w + 10
    room = W - x - 16

    def fitted(txt, size, bold=False, smallest=12):
        """Largest font size (down to `smallest`) at which `txt` fits the panel; then ellipsize if needed."""
        while size > smallest and d.textlength(txt, font=_font(size, bold)) > room:
            size -= 1
        font = _font(size, bold)
        while txt and d.textlength(txt, font=font) > room:
            txt = txt[:-2].rstrip() + "…"
        return txt, font

    d.rectangle([left_w, 0, W, H], fill=(21, 30, 39))
    cfg, cfont = fitted(info.get("config", ""), 54, True)
    d.text((x, 34), cfg, fill=(79, 216, 180), font=cfont)
    board, bfont = fitted(info.get("board", ""), 22)
    d.text((x, 104), board, fill=(238, 243, 247), font=bfont)
    place, pfont = fitted(info.get("placement_text", ""), 20)
    d.text((x, 136), place, fill=(159, 176, 190), font=pfont)
    y = 190
    for key, value in card_rows(info):
        d.text((x, y), key.upper(), fill=(107, 127, 141), font=_font(15, True))
        val, vfont = fitted(str(value), 23)
        d.text((x, y + 19), val, fill=(238, 243, 247), font=vfont)
        y += 55
    d.text((x, H - 44), f"{info.get('time', '')} · HandRehab {info.get('version', '')}", fill=(107, 127, 141),
           font=_font(16))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    card.save(path)
    return path


# --------------------------------------------------------------------------- one capture
def save_capture(root, frame: Optional[np.ndarray], info: Dict, tab: str, base: Path = EVIDENCE_DIR,
                 mirror: bool = True, expect_color: Optional[str] = None) -> Dict:
    """Window screenshot + evidence card + metrics JSON. Returns the paths written."""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = Path(base) / info.get("config", "unknown")
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{stamp}_{tab}"
    method = grab_window(root, f"{stem}_window.png", expect_color)
    card = compose_card(frame, info, f"{stem}_card.png", mirror=mirror)
    record = dict(info, tab=tab, window_png=f"{stem}_window.png" if method else None, window_method=method,
                  card_png=str(card))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return {"window": record["window_png"], "card": str(card), "json": f"{stem}.json", "method": method}


def list_captures(base: Path = EVIDENCE_DIR) -> List[Dict]:
    out = []
    for path in sorted(Path(base).glob("*/*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        data["_json"] = str(path)
        out.append(data)
    return out
