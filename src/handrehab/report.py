"""Cross-device comparison report from benchmark JSON files (`handrehab report`).

Produces a self-contained HTML page (tables + inline SVG charts, light and dark themes, no dependencies)
and a Markdown table for the paper. Only measured values are shown; missing sensors print as "n/a".
"""
from __future__ import annotations

import datetime as dt
import html
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .bench import TARGET_FPS, load_results

from .device import PROPOSAL_CONFIGS

# The proposal's five configurations first (slide order), then reference / development runs.
ORDER = [c[0] for c in PROPOSAL_CONFIGS] + ["pi4-mediapipe", "pi5-mediapipe"]
BACKEND_NAMES = {"mediapipe": "MediaPipe Tasks (reference)", "tflite": "CPU · TFLite + XNNPACK",
                 "coral": "Coral Edge TPU (INT8)", "hailo": "Hailo-8", "synthetic": "Synthetic"}
# What the Evaluation slide asks for, and where each number comes from.
SLIDE_METRICS = [
    ("Speed", "End-to-end FPS", "fps (offline and live)"),
    ("Speed", "Latency per stage (detect, landmark)", "detect_ms, landmark_ms, prepost_ms, logic_ms; p50/p95/p99"),
    ("Speed", "Latency to on-screen feedback", "display_ms (bench --mode live --show) and the app's System monitor"),
    ("Efficiency", "CPU utilisation", "cpu_pct (system) and cpu_ms_per_frame (this process)"),
    ("Efficiency", "Power (W), FPS per watt", "power_w (USB-C meter or Pi 5 PMIC), fps_per_w, energy_mj_per_frame"),
    ("Efficiency", "Temperature and throttle events", "soc_temp_c, accel_temp_c, arm_clock_mhz_min, throttle_events"),
    ("Quality", "Tap and cycle count vs manual count", "count vs --truth, count_error_per_10s"),
    ("Quality", "Amplitude and rate error", "rate_error_hz vs --truth; amplitude via `handrehab parity` signal error"),
    ("Quality", "INT8 vs FP32 landmark error", "`handrehab parity --ref tflite --test coral|hailo`: NME per finger"),
    ("Quality", "Tracking dropouts per finger", "hand_found_rate; parity fingertip_out_of_frame per finger"),
]
# Colour follows the back-end (entity), never the rank. Gray = reference implementation.
COLORS = {"mediapipe": ("#8a8a8a", "#9c9c9c"), "tflite": ("#257de0", "#338ced"),
          "coral": ("#f47230", "#e76624"), "hailo": ("#00b894", "#00a888"), "synthetic": ("#6a4ce2", "#9887ef")}
STAGE_RAMP = ["#1757ac", "#519ced", "#9dc8f7"]   # ordered pipeline stages: detector, landmarks, other


def _key(r: Dict):
    base = r["label"].replace("-notrack", "")
    rank = ORDER.index(base) if base in ORDER else len(ORDER)
    return rank, r["label"], r["config"]["mode"]


def select(results: List[Dict], latest_only: bool = True) -> List[Dict]:
    if latest_only:
        latest: Dict = {}
        for r in results:
            k = (r["label"], r["config"]["mode"])
            if k not in latest or r["created"] > latest[k]["created"]:
                latest[k] = r
        results = list(latest.values())
    return sorted(results, key=_key)


def fmt(value, spec="{:.1f}", none="n/a") -> str:
    if value is None or value == "":
        return none
    if isinstance(value, bool):
        return "yes" if value else "no"
    try:
        return spec.format(value)
    except (ValueError, TypeError):
        return str(value)


def _check(value: Optional[bool]) -> str:
    if value is None:
        return '<span class="chk na" title="not measurable on this device">n/a</span>'
    return ('<span class="chk ok">&#10003; pass</span>' if value else '<span class="chk bad">&#10007; fail</span>')


def _name(r: Dict) -> str:
    return f"{r['label']} · {r['config']['mode']}"


# --------------------------------------------------------------------------- markdown
def _throttled(r: Dict) -> str:
    ok = r["checks"].get("no_throttling")
    return "n/a" if ok is None else ("no" if ok else "yes")


def markdown_table(results: Sequence[Dict]) -> str:
    head = ("| Config | Mode | FPS | Latency p50 / p95 (ms) | Detector (ms) | Landmarks (ms) | Detector rate | "
            "CPU % | Temp max (°C) | Throttled | Power (W) | FPS/W |")
    lines = [head, "|" + "|".join(["---"] * 12) + "|"]
    for r in results:
        s = r["summary"]
        lines.append(" | ".join([
            f"| {r['label']}", r["config"]["mode"], fmt(s.get("fps")),
            f"{fmt(s.get('latency_ms_p50'))} / {fmt(s.get('latency_ms_p95'))}", fmt(s.get("detect_ms_mean")),
            fmt(s.get("landmark_ms_mean")), fmt(s.get("detector_rate"), "{:.1%}"), fmt(s.get("cpu_pct_mean"), "{:.0f}"),
            fmt(s.get("soc_temp_c_max")), _throttled(r), fmt(s.get("power_w"), "{:.2f}"), fmt(s.get("fps_per_w")),
        ]) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- SVG charts
def _nice(value: float) -> float:
    """Round a chart maximum up to 1, 2, 2.5, 4 or 5 x 10^n so four gridline steps are tidy."""
    import math
    if value <= 0:
        return 1.0
    base = 10 ** math.floor(math.log10(value))
    return next(m * base for m in (1, 2, 2.5, 4, 5, 10) if value <= m * base)


def _bar_chart(rows: List[Dict], value_key: str, unit: str, target: Optional[float] = None,
               spec: str = "{:.1f}") -> str:
    data = [(r, r["summary"].get(value_key)) for r in rows]
    data = [(r, v) for r, v in data if isinstance(v, (int, float))]
    if not data:
        return '<p class="empty">No measurements for this metric yet.</p>'
    label_w, bar_h, gap, right = 210, 22, 10, 70
    width = 760
    peak = _nice(max([v for _, v in data] + [target or 0]) * 1.05)
    plot_w = width - label_w - right
    height = len(data) * (bar_h + gap) + 30
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart" aria-label="{html.escape(value_key)}">']
    for i in range(5):
        x = label_w + plot_w * i / 4
        out.append(f'<line x1="{x:.1f}" y1="4" x2="{x:.1f}" y2="{height - 22}" class="grid"/>'
                   f'<text x="{x:.1f}" y="{height - 6}" class="axis" text-anchor="middle">{peak * i / 4:g}</text>')
    for i, (r, v) in enumerate(data):
        y = 6 + i * (bar_h + gap)
        w = max(plot_w * v / peak, 2)
        out.append(f'<text x="{label_w - 10}" y="{y + bar_h / 2 + 4}" class="lbl" text-anchor="end">'
                   f'{html.escape(_name(r))}</text>')
        out.append(f'<g class="mark"><title>{html.escape(_name(r))}: {spec.format(v)} {unit}</title>'
                   f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="4" '
                   f'class="s-{r["backend"]}"/></g>')
        out.append(f'<text x="{label_w + w + 6:.1f}" y="{y + bar_h / 2 + 4}" class="val">{spec.format(v)}</text>')
    if target:
        x = label_w + plot_w * target / peak
        out.append(f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{height - 22}" class="target"/>'
                   f'<text x="{x + 4:.1f}" y="12" class="axis">target {target:g} {unit}</text>')
    out.append("</svg>")
    return "".join(out)


def _latency_chart(rows: List[Dict]) -> str:
    """Stacked mean per-frame latency. Detector cost is amortised by how often the detector actually ran."""
    data = []
    for r in rows:
        s = r["summary"]
        total = s.get("latency_ms_mean")
        if total is None:
            continue
        det = (s.get("detect_ms_mean") or 0) * (s.get("detector_rate") or 0)
        lmk = s.get("landmark_ms_mean") or 0
        if s.get("detect_ms_mean") is None and s.get("landmark_ms_mean") is None:
            parts = [0.0, 0.0, total]           # opaque back-end (MediaPipe): total only
        else:
            parts = [det, lmk, max(total - det - lmk, 0.0)]
        data.append((r, parts + [s.get("logic_ms_mean") or 0]))
    if not data:
        return '<p class="empty">No measurements yet.</p>'
    names = ["Palm detector (amortised)", "Hand landmarks", "Pre/post-processing", "Exercise logic"]
    ramp = STAGE_RAMP + ["#cce3fd"]
    label_w, bar_h, gap, right, width = 210, 22, 10, 80, 760
    peak = _nice(max(sum(p) for _, p in data) * 1.05)
    plot_w = width - label_w - right
    height = len(data) * (bar_h + gap) + 30
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart" aria-label="latency breakdown">']
    for i in range(5):
        x = label_w + plot_w * i / 4
        out.append(f'<line x1="{x:.1f}" y1="4" x2="{x:.1f}" y2="{height - 22}" class="grid"/>'
                   f'<text x="{x:.1f}" y="{height - 6}" class="axis" text-anchor="middle">{peak * i / 4:g}</text>')
    for i, (r, parts) in enumerate(data):
        y = 6 + i * (bar_h + gap)
        out.append(f'<text x="{label_w - 10}" y="{y + bar_h / 2 + 4}" class="lbl" text-anchor="end">'
                   f'{html.escape(_name(r))}</text>')
        x = label_w
        for name, value, color in zip(names, parts, ramp):
            w = plot_w * value / peak
            if w >= 0.5:
                out.append(f'<g class="mark"><title>{html.escape(_name(r))} · {name}: {value:.2f} ms</title>'
                           f'<rect x="{x:.1f}" y="{y}" width="{max(w - 2, 0.5):.1f}" height="{bar_h}" rx="2" '
                           f'fill="{color}"/></g>')
            x += w
        out.append(f'<text x="{x + 6:.1f}" y="{y + bar_h / 2 + 4}" class="val">{sum(parts):.1f} ms</text>')
    out.append("</svg>")
    legend = "".join(f'<span class="key"><i style="background:{c}"></i>{n}</span>' for n, c in zip(names, ramp))
    return "".join(out) + f'<div class="legend">{legend}</div>'


def _temp_chart(rows: List[Dict]) -> str:
    series = []
    for r in rows:
        tel = [s for s in r.get("telemetry", []) if isinstance(s.get("soc_temp_c"), (int, float))]
        if len(tel) >= 2:
            t0 = tel[0]["t"]
            series.append((r, [(s["t"] - t0, s["soc_temp_c"]) for s in tel]))
    if not series:
        return '<p class="empty">No SoC temperature readings (only available on the Raspberry Pi).</p>'
    width, height, left, right, top, bottom = 760, 260, 46, 150, 12, 30
    tmax = max(p[0] for _, pts in series for p in pts) or 1
    lo = min(p[1] for _, pts in series for p in pts)
    hi = max(max(p[1] for _, pts in series for p in pts), 85 if lo > 60 else 0)
    lo, hi = (lo // 5) * 5, (hi // 5 + 1) * 5
    pw, ph = width - left - right, height - top - bottom

    def xy(t, v):
        return left + pw * t / tmax, top + ph * (1 - (v - lo) / max(hi - lo, 1))

    out = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart" aria-label="SoC temperature over time">']
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        _, y = xy(0, v)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{left - 6}" y="{y + 4:.1f}" class="axis" text-anchor="end">{v:.0f}</text>')
    for i in range(5):
        x, _ = xy(tmax * i / 4, lo)
        out.append(f'<text x="{x:.1f}" y="{height - 8}" class="axis" text-anchor="middle">{tmax * i / 4:.0f} s</text>')
    if hi >= 80 >= lo:
        _, y = xy(0, 80)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" class="target"/>'
                   f'<text x="{left + 4}" y="{y - 4:.1f}" class="axis">80 °C soft throttle</text>')
    for r, pts in series:
        path = " ".join(f"{'M' if i == 0 else 'L'}{xy(t, v)[0]:.1f},{xy(t, v)[1]:.1f}" for i, (t, v) in enumerate(pts))
        dash = ' stroke-dasharray="6 4"' if r["device"]["board_short"] == "pi4" else ""
        ex, ey = xy(*pts[-1])
        out.append(f'<g class="mark"><title>{html.escape(_name(r))}: {pts[0][1]:.1f} → {pts[-1][1]:.1f} °C</title>'
                   f'<path d="{path}" fill="none" stroke-width="2" class="l-{r["backend"]}"{dash}/></g>'
                   f'<text x="{ex + 6:.1f}" y="{ey + 4:.1f}" class="lbl">{html.escape(r["label"])}</text>')
    out.append("</svg>")
    return "".join(out) + '<div class="legend"><span class="key">solid = Pi 5</span>' \
                          '<span class="key">dashed = Pi 4</span></div>'


# --------------------------------------------------------------------------- HTML
def _table(rows: List[Dict], columns) -> str:
    head = "".join(f"<th>{html.escape(c[0])}</th>" for c in columns)
    body = []
    for r in rows:
        cells = []
        for _title, getter in columns:
            v = getter(r)
            cells.append(f"<td>{v}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="tw"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _s(key, spec="{:.1f}"):
    return lambda r: fmt(r["summary"].get(key), spec)


def _best(rows: Sequence[Dict], label: str, mode: str) -> Optional[Dict]:
    match = [r for r in rows if r["label"] == label and r["config"]["mode"] == mode]
    return max(match, key=lambda r: r["created"]) if match else None


def matrix_rows(rows: Sequence[Dict]) -> List[Dict]:
    """One row per proposal configuration: the headline numbers for the slide, or 'not measured yet'."""
    out = []
    for label, board, backend in PROPOSAL_CONFIGS:
        # A live practice saved from the app ("demo": a real person doing the exercise) counts as a live run.
        off = _best(rows, label, "offline")
        live = _best(rows, label, "live") or _best(rows, label, "demo")
        main = live or off
        s = main["summary"] if main else {}
        place = (main or {}).get("placement") or {}
        if place and "cpu" in place.values() and "edgetpu" in place.values():
            backend = f"{backend} · hybrid: " + ", ".join(f"{k} on {v.replace('edgetpu', 'Edge TPU').upper() if v == 'cpu' else 'Edge TPU'}"
                                                         for k, v in place.items())
        out.append({"config": label, "board": board, "backend": backend, "measured": bool(main),
                    "fps_offline": off["summary"]["fps"] if off else None,
                    "fps_live": live["summary"]["fps"] if live else None,
                    "latency_p50_ms": s.get("latency_ms_p50"), "latency_p95_ms": s.get("latency_ms_p95"),
                    "detect_ms": s.get("detect_ms_mean"), "landmark_ms": s.get("landmark_ms_mean"),
                    "display_ms": s.get("display_ms_mean"), "cpu_pct": s.get("cpu_pct_mean"),
                    "power_w": s.get("power_w"), "power_source": s.get("power_source"),
                    "fps_per_w": s.get("fps_per_w"), "temp_max_c": s.get("soc_temp_c_max"),
                    "throttled": None if not main or main["checks"].get("no_throttling") is None
                    else not main["checks"]["no_throttling"],
                    "count_error_per_10s": s.get("count_error_per_10s"),
                    "meets_25fps": None if not main else main["checks"].get("fps_target")})
    return out


def _matrix_html(rows: Sequence[Dict]) -> str:
    head = ["Config", "Board", "Back-end", "FPS offline", "FPS live", "p95 ms", "Display ms", "CPU %", "Power W",
            "FPS/W", "Temp max °C", "Throttled", "Count err /10 s", "≥ 25 FPS"]
    body = []
    for m in matrix_rows(rows):
        if not m["measured"]:
            body.append(f'<tr class="missing"><td><b>{m["config"]}</b></td><td>{m["board"]}</td>'
                        f'<td>{html.escape(m["backend"])}</td><td colspan="11">not measured yet — run '
                        f'<code>scripts/run_benchmarks.sh</code> on the {m["board"]}</td></tr>')
            continue
        cells = [f'<b>{m["config"]}</b>', m["board"], html.escape(m["backend"]), fmt(m["fps_offline"]),
                 fmt(m["fps_live"]), fmt(m["latency_p95_ms"]), fmt(m["display_ms"]), fmt(m["cpu_pct"], "{:.0f}"),
                 fmt(m["power_w"], "{:.2f}"), fmt(m["fps_per_w"]), fmt(m["temp_max_c"]),
                 fmt(m["throttled"]), fmt(m["count_error_per_10s"], "{:.2f}"), _check(m["meets_25fps"])]
        body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    done = sum(m["measured"] for m in matrix_rows(rows))
    return (f'<p class="note">{done} of 5 configurations measured.</p><div class="tw"><table><thead><tr>'
            + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" + "".join(body)
            + "</tbody></table></div>")


def _slide_metrics_html() -> str:
    rows = "".join(f"<tr><td>{g}</td><td>{html.escape(m)}</td><td><code>{html.escape(w)}</code></td></tr>"
                   for g, m, w in SLIDE_METRICS)
    return ('<div class="tw"><table><thead><tr><th>Group</th><th>Evaluation-slide metric</th>'
            f'<th>Measured as</th></tr></thead><tbody>{rows}</tbody></table></div>')


def _gallery_html(rows: Sequence[Dict], base: Optional[Path]) -> str:
    """Evidence cards captured in the app during live practice, grouped by configuration."""
    import os
    items = []
    for r in rows:
        for ev in r.get("evidence") or []:
            card = ev.get("card")
            if not card or not Path(card).exists():
                continue
            src = os.path.relpath(Path(card).resolve(), (base or Path.cwd()).resolve()).replace(os.sep, "/")
            s = r["summary"]
            items.append(f'<figure><a href="{html.escape(src)}"><img src="{html.escape(src)}" loading="lazy" '
                         f'alt="{html.escape(r["label"])} live demo"></a><figcaption><b>{html.escape(r["label"])}'
                         f'</b> · {fmt(s.get("fps"))} FPS · p95 {fmt(s.get("latency_ms_p95"))} ms · '
                         f'{fmt(s.get("count"), "{:.0f}")} reps · {html.escape(r["created"][:16].replace("T", " "))}'
                         f'</figcaption></figure>')
    if not items:
        return ('<p class="empty">No live captures yet. In the app, practise on each configuration and press '
                '<b>Finish and save</b> (or F12) to add screenshots with their benchmark numbers.</p>')
    return f'<div class="gallery">{"".join(items)}</div>'


def build_html(results: Sequence[Dict], base: Optional[Path] = None) -> str:
    rows = list(results)
    swatch = lambda r: (f'<span class="sw s-{r["backend"]}"></span>{html.escape(r["label"])}')  # noqa: E731
    perf = _table(rows, [
        ("Config", swatch), ("Mode", lambda r: r["config"]["mode"]),
        ("Frames", _s("frames", "{:.0f}")), ("FPS", _s("fps")),
        ("p50 ms", _s("latency_ms_p50")), ("p95 ms", _s("latency_ms_p95")), ("p99 ms", _s("latency_ms_p99")),
        ("Detector ms", _s("detect_ms_mean", "{:.2f}")), ("Landmarks ms", _s("landmark_ms_mean", "{:.2f}")),
        ("Detector rate", _s("detector_rate", "{:.1%}")), ("Logic ms", _s("logic_ms_mean", "{:.3f}")),
        ("≥ 25 FPS", lambda r: _check(r["checks"].get("fps_target")))])
    eff = _table(rows, [
        ("Config", swatch), ("Mode", lambda r: r["config"]["mode"]),
        ("CPU %", _s("cpu_pct_mean", "{:.0f}")), ("CPU ms/frame", _s("cpu_ms_per_frame")),
        ("RSS MB", _s("proc_rss_mb_max", "{:.0f}")), ("Power W", _s("power_w", "{:.2f}")),
        ("Δ vs idle W", _s("power_delta_w", "{:.2f}")), ("Source", lambda r: fmt(r["summary"].get("power_source"))),
        ("FPS/W", _s("fps_per_w")), ("mJ/frame", _s("energy_mj_per_frame", "{:.0f}")),
        ("Temp idle → max °C", lambda r: f'{fmt(r["summary"].get("idle_soc_temp_c"))} → '
                                         f'{fmt(r["summary"].get("soc_temp_c_max"))}'),
        ("Accel °C", _s("accel_temp_c_max")), ("Min clock MHz", _s("arm_clock_mhz_min", "{:.0f}")),
        ("No throttling", lambda r: _check(r["checks"].get("no_throttling")))])
    quality = _table(rows, [
        ("Config", swatch), ("Mode", lambda r: r["config"]["mode"]),
        ("Hand found", _s("hand_found_rate", "{:.1%}")), ("Counted", _s("count", "{:.0f}")),
        ("Manual count", _s("truth_count", "{:.0f}")), ("Error / 10 s", _s("count_error_per_10s", "{:.2f}")),
        ("≤ 1 per 10 s", lambda r: _check(r["checks"].get("count_error_target")))])
    devices = _table(rows, [
        ("Config", swatch), ("Board", lambda r: html.escape(r["device"]["board"])),
        ("OS", lambda r: html.escape(r["device"]["os"])),
        ("Runtime", lambda r: html.escape(str(r.get("runtime") or r["tracker"]))),
        ("Placement", lambda r: html.escape(", ".join(f"{k}: {v}" for k, v in (r.get("placement") or {}).items())
                                             or "n/a")),
        ("Models (sha256/16)", lambda r: "<br>".join(f"{k}: <code>{v.get('sha256')}</code>"
                                                    for k, v in r.get("models", {}).items())),
        ("Source", lambda r: html.escape(Path(str(r["config"]["source"])).name)),
        ("Date", lambda r: r["created"].replace("T", " "))])
    light = "".join(f".s-{k}{{fill:{v[0]};background:{v[0]}}}.l-{k}{{stroke:{v[0]}}}" for k, v in COLORS.items())
    dark = "".join(f".s-{k}{{fill:{v[1]};background:{v[1]}}}.l-{k}{{stroke:{v[1]}}}" for k, v in COLORS.items())
    keys = sorted({r["backend"] for r in rows}, key=lambda b: list(COLORS).index(b) if b in COLORS else 99)
    legend = "".join(f'<span class="key"><i class="s-{b}"></i>{BACKEND_NAMES.get(b, b)}</span>' for b in keys)
    generated = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>HandRehab edge benchmark</title>
<style>
:root{{color-scheme:light;--bg:#fafaf9;--surface:#fff;--text:#191919;--muted:#666;--line:#e4e4e2;--grid:#ececea;
--ok:#0b7a3b;--bad:#c4302b;--accent:#257de0}}
@media (prefers-color-scheme:dark){{:root{{color-scheme:dark;--bg:#121212;--surface:#191919;--text:#efefef;
--muted:#9c9c9c;--line:#2e2e2e;--grid:#262626;--ok:#3fbf6f;--bad:#ff6b66;--accent:#338ced}}{dark}}}
{light}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:40px 28px 64px}}
h1{{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}}h2{{font-size:19px;margin:40px 0 4px}}
.sub,.note,.empty{{color:var(--muted)}}.note{{font-size:13px;margin:4px 0 14px;max-width:80ch}}
section{{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin-top:14px}}
.tw{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}}
th{{text-align:left;font-weight:600;color:var(--muted);font-size:12px;border-bottom:1px solid var(--line);
padding:8px 10px;white-space:nowrap}}td{{padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}}
tr:last-child td{{border-bottom:0}}code{{font-size:12px}}tr.missing td{{color:var(--muted)}}
.sw,.key i{{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:8px;vertical-align:baseline}}
.chk{{font-weight:600;font-size:12.5px}}.chk.ok{{color:var(--ok)}}.chk.bad{{color:var(--bad)}}.chk.na{{color:var(--muted)}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}}
figure{{margin:0}}figure img{{width:100%;border-radius:8px;border:1px solid var(--line);display:block}}
figcaption{{font-size:12.5px;color:var(--muted);margin-top:6px}}
.chart{{width:100%;height:auto;display:block}}.chart text{{font:12px system-ui,sans-serif}}
.chart .lbl{{fill:var(--text)}}.chart .val{{fill:var(--text);font-weight:600}}.chart .axis{{fill:var(--muted)}}
.chart .grid{{stroke:var(--grid)}}.chart .target{{stroke:var(--bad);stroke-dasharray:4 4}}
.chart .mark:hover rect,.chart .mark:hover path{{opacity:.8}}
.legend{{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted);margin-top:10px}}
.grid2{{display:grid;grid-template-columns:1fr;gap:14px}}
</style></head><body><main>
<h1>HandRehab edge benchmark</h1>
<p class="sub">{len(rows)} run(s) · generated {generated} · each row is the latest run per configuration and mode</p>
<div class="legend">{legend}</div>

<h2>The five benchmark configurations</h2>
<p class="note">Pi 4: CPU, Coral. Pi 5: CPU, Coral, Hailo-8. Same clip, same settings on every board; power from an
inline USB-C meter where entered, otherwise Pi 5 PMIC rails. Headline values come from the live run when one exists.</p>
<section>{_matrix_html(rows)}</section>

<h2>Throughput</h2>
<p class="note">Frames per second through the full pipeline (tracker + exercise logic). <b>offline</b> replays the
same pre-decoded clip on every device; <b>live</b> includes camera capture. Dashed line: the proposal's 25 FPS target.</p>
<section>{_bar_chart([r for r in rows], "fps", "FPS", TARGET_FPS)}</section>

<h2>Where the time goes</h2>
<p class="note">Mean per-frame latency by stage. The palm detector only runs when tracking is lost, so its cost is
weighted by the detector rate. MediaPipe Tasks is a closed graph: only its total is measurable.</p>
<section>{_latency_chart(rows)}</section>

<h2>Energy efficiency</h2>
<p class="note">Frames per second per watt. Power is from an inline USB-C meter when entered (whole system), otherwise
from the Pi 5 PMIC rails (SoC and memory only; excludes USB devices, so a Coral's draw is not included).</p>
<section>{_bar_chart(rows, "fps_per_w", "FPS/W")}</section>

<h2>Thermals</h2>
<p class="note">SoC temperature during each run, sampled once per second with vcgencmd.</p>
<section>{_temp_chart(rows)}</section>

<h2>Speed and latency</h2><section>{perf}</section>
<h2>Efficiency and thermals</h2><section>{eff}</section>
<h2>Counting quality</h2>
<p class="note">Counts compared with a manual count of the same clip (pass <code>--truth N</code> to the benchmark).</p>
<section>{quality}</section>
<h2>How each Evaluation-slide metric is measured</h2><section>{_slide_metrics_html()}</section>
<h2>Live demo evidence</h2>
<p class="note">Screenshots taken in the app while a person did the exercise live on each configuration. Each card shows
the configuration, where each model ran and the benchmark numbers at that moment. Each practice is also saved as a
<b>demo</b> run in the tables above.</p>
<section>{_gallery_html(rows, base)}</section>
<h2>Provenance</h2>
<p class="note">Board, OS, runtime and model hashes recorded at run time, so every number traces to its hardware
and exact model file.</p><section>{devices}</section>
</main></body></html>"""


def progress_html(rows: Sequence[Dict], labels: Dict[str, str]) -> str:
    """Patient progress summary (session log rows) for sharing with a care team. Metrics only, no video."""
    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    body, chart = [], []
    recent = list(rows)[-20:]
    peak = max([num(r.get("count")) or 0 for r in recent] + [1])
    for i, r in enumerate(recent):
        c = num(r.get("count")) or 0
        h = 150 * c / peak
        x = 40 + i * 34
        chart.append(f'<g><title>{html.escape(r.get("date", "")[:16])}: {c:.0f}</title>'
                     f'<rect x="{x}" y="{170 - h:.1f}" width="24" height="{max(h, 1):.1f}" rx="4" fill="#257de0"/>'
                     f'<text x="{x + 12}" y="{164 - h:.1f}" text-anchor="middle">{c:.0f}</text>'
                     f'<text x="{x + 12}" y="188" text-anchor="middle" class="ax">{r.get("date", "")[5:10]}</text></g>')
    for r in reversed(list(rows)):
        dur, cnt = num(r.get("duration_s")), num(r.get("count"))
        frames = num(r.get("frames")) or 0
        acc = num(r.get("accepted_frames"))
        body.append("<tr>" + "".join(f"<td>{v}</td>" for v in (
            html.escape(r.get("date", "")[:16].replace("T", " ")),
            html.escape(labels.get(r.get("exercise", ""), r.get("exercise", ""))), html.escape(r.get("hand", "")),
            fmt(cnt, "{:.0f}"), fmt(cnt * 60 / dur if cnt is not None and dur else None, "{:.0f}"),
            fmt(dur, "{:.0f} s"), fmt(num(r.get("mean_amplitude")), "{:.2f}"),
            fmt(num(r.get("slowing")), "{:+.0%}"), fmt(acc / frames if acc is not None and frames else None, "{:.0%}"),
            "yes" if str(r.get("calibrated")) == "True" else "no")) + "</tr>")
    width = max(40 + len(recent) * 34 + 10, 300)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Hand practice progress</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
:root{{color-scheme:light dark;--t:#191919;--m:#666;--l:#e4e4e2}}
@media (prefers-color-scheme:dark){{:root{{--t:#efefef;--m:#9c9c9c;--l:#2e2e2e}}body{{background:#161616}}}}
body{{font:15px/1.5 system-ui,"Segoe UI",sans-serif;color:var(--t);max-width:1000px;margin:40px auto;padding:0 24px}}
h1{{margin:0}}p{{color:var(--m)}}table{{border-collapse:collapse;width:100%;font-size:14px;
font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:7px 9px;border-bottom:1px solid var(--l)}}
th{{color:var(--m);font-size:12px}}svg text{{font:12px system-ui;fill:var(--t)}}svg .ax{{fill:var(--m)}}
</style></head><body><h1>Hand practice progress</h1>
<p>{len(rows)} practice session(s). Movement counts from an on-device camera tracker; no video was recorded.
This is a practice log, not a clinical assessment.</p>
<h2>Repetitions, last {len(recent)} sessions</h2><svg viewBox="0 0 {width} 196" width="{width}">{''.join(chart)}</svg>
<h2>All sessions</h2><table><thead><tr><th>Date</th><th>Exercise</th><th>Hand</th><th>Reps</th><th>Per min</th>
<th>Time</th><th>Mean range</th><th>Slowing</th><th>Tracked</th><th>Calibrated</th></tr></thead>
<tbody>{''.join(body)}</tbody></table></body></html>"""


def write_csv(results: Sequence[Dict], path: Path) -> Path:
    import csv
    rows = matrix_rows(results)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def write_pngs(results: Sequence[Dict], out_dir: Path) -> List[Path]:
    """16:9 PNG charts for the slides (matplotlib). Colour follows the back-end, as in the HTML."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999", "axes.labelcolor": "#333", "xtick.color": "#555",
                         "ytick.color": "#333"})
    written = []

    def bars(key, title, unit, target=None, spec="{:.1f}"):
        data = [(r, r["summary"].get(key)) for r in results if isinstance(r["summary"].get(key), (int, float))]
        if not data:
            return
        fig, ax = plt.subplots(figsize=(12, 0.6 * len(data) + 1.6), dpi=160)
        names = [_name(r) for r, _ in data][::-1]
        vals = [v for _, v in data][::-1]
        colors = [COLORS.get(r["backend"], ("#888",))[0] for r, _ in data][::-1]
        ax.barh(names, vals, color=colors, height=0.62)
        for y, v in enumerate(vals):
            ax.annotate(spec.format(v), (v, y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=12, color="#222", bbox=dict(facecolor="white", edgecolor="none", pad=1))
        if target:
            from matplotlib.transforms import blended_transform_factory
            ax.axvline(target, color="#c4302b", ls="--", lw=1.2, zorder=0)
            ax.text(target, 1.0, f" target {target:g}", color="#c4302b", fontsize=11, va="bottom",
                    transform=blended_transform_factory(ax.transData, ax.transAxes))
        ax.set_xlabel(unit)
        ax.set_title(title, loc="left", fontsize=16, fontweight="bold", pad=26)
        ax.grid(axis="x", color="#e8e8e8")
        ax.set_axisbelow(True)
        fig.tight_layout()
        path = out_dir / f"{key}.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    bars("fps", "End-to-end throughput", "frames per second", TARGET_FPS)
    bars("latency_ms_p95", "Tracker latency, 95th percentile", "milliseconds (lower is better)")
    bars("fps_per_w", "Energy efficiency", "FPS per watt (higher is better)")
    bars("soc_temp_c_max", "Peak SoC temperature", "°C")
    tel = [(r, [s for s in r.get("telemetry", []) if isinstance(s.get("soc_temp_c"), (int, float))])
           for r in results]
    tel = [(r, t) for r, t in tel if len(t) >= 2]
    if tel:
        fig, ax = plt.subplots(figsize=(12, 5), dpi=160)
        for r, t in tel:
            ax.plot([s["t"] - t[0]["t"] for s in t], [s["soc_temp_c"] for s in t], lw=2,
                    ls="--" if r["device"]["board_short"] == "pi4" else "-",
                    color=COLORS.get(r["backend"], ("#888",))[0], label=_name(r))
        ax.axhline(80, color="#c4302b", ls=":", lw=1)
        ax.set_xlabel("seconds")
        ax.set_ylabel("SoC °C")
        ax.set_title("Temperature during the run (dashed = Pi 4)", loc="left", fontsize=16, fontweight="bold")
        ax.legend(frameon=False, fontsize=10, loc="lower right")
        ax.grid(color="#eee")
        fig.tight_layout()
        path = out_dir / "temperature.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
    return written


def write_report(paths: Sequence, out_html="data/bench/report.html", latest_only: bool = True,
                 png: bool = False) -> Dict:
    results = select(load_results(paths), latest_only)
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_html(results, base=out.parent), encoding="utf-8")
    info = {"html": out, "markdown": markdown_table(results), "runs": len(results),
            "csv": write_csv(results, out.with_name("five_configs.csv"))}
    if png:
        info["png"] = write_pngs(results, out.parent / "slides")
    return info
