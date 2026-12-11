"""HandRehab desktop app (Tkinter + OpenCV).

Tabs
  Practice        patient-facing: live preview, repetition count, movement signal, calibration, goal
  My progress     session history, trends, CSV / HTML export for the care team
  System monitor  live pipeline FPS, per-stage latency, display latency, CPU, SoC temperature, clock, power
  Benchmarks      run the five-configuration benchmark on this board and open the comparison report

Vision runs on a worker thread (`live.LiveSession`); this module only draws.
"""
from __future__ import annotations

import collections
import csv
import glob
import statistics
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk

from . import device
from .backends import BACKENDS
from . import __version__
from .calibration import CalibrationError, ProfileStore, fit, range_percent
from .evidence import EVIDENCE_DIR, save_capture
from .exercises import LABELS
from .live import LiveSession
from .progress import summary as progress_summary
from .session import FIELDS as SESSION_FIELDS, log_session
from .telemetry import TelemetrySampler, decode_throttled

ENGINE_ORDER = ["tflite", "coral", "hailo", "mediapipe", "synthetic"]
ENGINE_LABELS = {"tflite": "CPU · two-stage TFLite", "coral": "Coral Edge TPU", "hailo": "Hailo-8",
                 "mediapipe": "MediaPipe (reference)", "synthetic": "Demo · synthetic hand"}
TIPS = {"finger_tap": "Tap your thumb and index finger together, then open them wide. Repeat steadily.",
        "open_close": "Open your hand wide, then close it into a gentle fist. Repeat steadily.",
        "finger_sequence": "Touch your thumb to each fingertip in turn, from index to little finger."}
CALIBRATE_SECONDS = 8


def _num(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt(value, spec="{:.1f}", none="–"):
    return spec.format(value) if isinstance(value, (int, float)) else none


def _nice_max(value: float) -> float:
    value = max(value, 1e-6)
    magnitude = 10 ** len(str(int(value))) / 10
    for step in (1, 2, 2.5, 5, 10):
        if value <= step * magnitude:
            return step * magnitude
    return value


class Theme:
    BG = "#0e141b"
    PANEL = "#151e27"
    PANEL_2 = "#1c2733"
    PANEL_3 = "#243241"
    LINE = "#2a3846"
    TEXT = "#eef3f7"
    MUTED = "#9fb0be"
    FAINT = "#6b7f8d"
    ACCENT = "#4fd8b4"
    ACCENT_DIM = "#2f8f7a"
    WARN = "#f5b942"
    BAD = "#ff8a80"
    INFO = "#6cb6ff"
    LEVELS = {"ok": ACCENT, "warn": WARN, "info": INFO, "idle": FAINT, "bad": BAD}
    PREVIEW = "#0a0f14"


class LineChart:
    """Small single-series line chart on a Tk canvas (title names the series; recessive grid)."""

    def __init__(self, parent, title: str, unit: str, color: str = Theme.ACCENT, height: int = 150,
                 fixed_max: float = None, empty: str = "Waiting for data…"):
        self.frame = tk.Frame(parent, bg=Theme.PANEL_2, padx=12, pady=10)
        head = tk.Frame(self.frame, bg=Theme.PANEL_2)
        head.pack(fill="x")
        tk.Label(head, text=title, bg=Theme.PANEL_2, fg=Theme.MUTED, font=(App.FONT_BOLD, 10)).pack(side="left")
        self.now = tk.Label(head, text="–", bg=Theme.PANEL_2, fg=Theme.TEXT, font=(App.FONT_BOLD, 11))
        self.now.pack(side="right")
        self.canvas = tk.Canvas(self.frame, height=height, bg=Theme.PANEL_2, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, pady=(6, 0))
        self.unit, self.color, self.fixed_max, self.empty = unit, color, fixed_max, empty
        self._last = None
        self.canvas.bind("<Configure>", lambda _e: self._last and self.draw(*self._last))

    def draw(self, values, spec="{:.0f}", hlines=()):
        self._last = (values, spec, hlines)
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        vals = [v for v in values if v is not None]
        self.now.configure(text=f"{spec.format(vals[-1])} {self.unit}" if vals else "–")
        if w < 60 or len(vals) < 2:
            c.create_text(w / 2, h / 2, text=self.empty, fill=Theme.FAINT, font=(App.FONT, 10))
            return
        left, right, top, bottom = 36, 8, 8, 8
        peak = self.fixed_max or _nice_max(max([max(vals)] + [v for v, *_ in hlines]) * 1.1)
        for i in range(5):
            y = top + (h - top - bottom) * (1 - i / 4)
            c.create_line(left, y, w - right, y, fill=Theme.LINE)
            c.create_text(left - 6, y, text=f"{peak * i / 4:g}", fill=Theme.FAINT, anchor="e", font=(App.FONT, 8))
        for value, color, label in hlines:
            y = top + (h - top - bottom) * (1 - min(value / peak, 1))
            c.create_line(left, y, w - right, y, fill=color, dash=(4, 3))
            c.create_text(w - right - 4, y - 7, text=label, fill=color, anchor="e", font=(App.FONT, 8))
        n = len(values)
        pts = []
        for i, v in enumerate(values):
            if v is None:
                if len(pts) >= 4:
                    c.create_line(*pts, fill=self.color, width=2, smooth=False)
                pts = []
                continue
            x = left + (w - left - right) * i / max(n - 1, 1)
            y = top + (h - top - bottom) * (1 - min(v / peak, 1))
            pts += [x, y]
        if len(pts) >= 4:
            c.create_line(*pts, fill=self.color, width=2)


class App:
    FONT = "Segoe UI"
    FONT_BOLD = "Segoe UI Semibold"
    ALL = "All exercises"

    def __init__(self, root: tk.Tk, source: str = "0", log_path: str = "sessions/sessions.csv",
                 backend: str = None, fullscreen: bool = False):
        import cv2
        from PIL import Image, ImageTk
        self.cv2, self.Image, self.ImageTk = cv2, Image, ImageTk
        self.root, self.log_path = root, Path(log_path)
        self._pick_fonts()
        root.title("HandRehab · on-device hand rehabilitation")
        # Geometry is in physical pixels but fonts follow the display DPI: scale fixed sizes to match.
        self.k = max(1.0, root.winfo_fpixels("1i") / 96.0)
        want_w, want_h = int(1360 * self.k), int(900 * self.k)
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(want_w, screen_w - 40)}x{min(want_h, screen_h - 90)}+16+8")
        root.minsize(min(int(1000 * self.k), screen_w - 40), min(int(700 * self.k), screen_h - 90))
        root.configure(bg=Theme.BG)
        if fullscreen:
            root.attributes("-fullscreen", True)
        elif want_w > screen_w or want_h > screen_h:
            try:
                root.state("zoomed")                  # Windows
            except tk.TclError:
                try:
                    root.attributes("-zoomed", True)  # X11 / Raspberry Pi OS
                except tk.TclError:
                    pass

        self.fp = device.fingerprint()
        self.engine_status = device.backend_status(self.fp)
        self.profiles = ProfileStore(self.log_path.parent / "profile.json")
        self.telemetry = TelemetrySampler(interval=1.0).start()
        self.session: LiveSession = None
        self.mode = None                     # "practice" | "calibrate"
        self.goal = 0
        self.goal_announced = False
        self.last_count = 0
        self.last_frame_id = -1
        self.countdown_left = 0
        self._overlay_mode = None          # "countdown" | "paused" | "goal"
        self.calib_started = 0.0
        self.display_lat = collections.deque(maxlen=90)
        self.display_all = []          # every capture-to-screen latency of the current practice
        self.captures = []             # evidence captured during the current practice
        self._busy = False             # True while finishing or capturing (blocks re-entrant UI updates)
        self.history = {k: collections.deque(maxlen=120) for k in ("fps", "latency", "temp", "cpu")}
        self.bench_thread = None
        self.bench_stop = threading.Event()
        self.bench_progress = (0.0, "")
        self.bench_result = None

        default = backend or next((b for b in ("hailo", "coral", "tflite", "mediapipe")
                                   if self.engine_status.get(b, (False,))[0]), "tflite")
        self._style()
        self._build(source, default)
        self.refresh_history()
        self.refresh_benchmarks()
        self._bind_keys()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(33, self._ui_loop)
        root.after(500, self._monitor_loop)

    # ================================================================== styling
    def _pick_fonts(self):
        families = set(tkfont.families(self.root))
        for regular, bold in (("Segoe UI", "Segoe UI Semibold"), ("Inter", "Inter Semibold"),
                              ("Noto Sans", "Noto Sans"), ("DejaVu Sans", "DejaVu Sans")):
            if regular in families:
                App.FONT, App.FONT_BOLD = regular, bold if bold in families else regular
                return
        App.FONT = App.FONT_BOLD = "TkDefaultFont"

    def _f(self, size, bold=False):
        return (self.FONT_BOLD if bold else self.FONT, size, "bold" if bold and self.FONT_BOLD == self.FONT else "")

    def _style(self):
        T, s = Theme, ttk.Style(self.root)
        s.theme_use("clam")
        s.configure("TFrame", background=T.BG)
        s.configure("Panel.TFrame", background=T.PANEL)
        s.configure("TLabel", background=T.BG, foreground=T.TEXT, font=self._f(12))
        s.configure("Panel.TLabel", background=T.PANEL, foreground=T.TEXT, font=self._f(12))
        s.configure("Heading.TLabel", background=T.PANEL, foreground=T.TEXT, font=self._f(15, True))
        s.configure("Field.TLabel", background=T.PANEL, foreground=T.MUTED, font=self._f(10, True))
        s.configure("Muted.TLabel", background=T.PANEL, foreground=T.MUTED, font=self._f(11))
        s.configure("TButton", font=self._f(12, True), padding=(14, 9), background=T.PANEL_2,
                    foreground=T.TEXT, bordercolor=T.LINE, focuscolor=T.ACCENT, lightcolor=T.PANEL_2,
                    darkcolor=T.PANEL_2)
        s.map("TButton", background=[("disabled", T.PANEL), ("active", T.PANEL_3)],
              foreground=[("disabled", T.FAINT)])
        s.configure("Accent.TButton", background=T.ACCENT, foreground="#06201a", bordercolor=T.ACCENT,
                    lightcolor=T.ACCENT, darkcolor=T.ACCENT)
        s.map("Accent.TButton", background=[("disabled", "#24564c"), ("active", "#7ae8cb")],
              foreground=[("disabled", "#8fb3aa")])
        s.configure("Small.TButton", font=self._f(10, True), padding=(10, 5))
        s.configure("Link.TButton", font=self._f(10), padding=(2, 2), background=T.PANEL,
                    foreground=T.ACCENT, borderwidth=0, lightcolor=T.PANEL, darkcolor=T.PANEL)
        s.map("Link.TButton", background=[("active", T.PANEL)])
        s.configure("TCombobox", padding=6, fieldbackground=T.PANEL_2, background=T.PANEL_2,
                    foreground=T.TEXT, arrowcolor=T.TEXT, bordercolor=T.LINE)
        s.map("TCombobox", fieldbackground=[("readonly", T.PANEL_2), ("disabled", T.PANEL)],
              foreground=[("readonly", T.TEXT), ("disabled", T.FAINT)])
        self.root.option_add("*TCombobox*Listbox.font", self._f(12))
        self.root.option_add("*TCombobox*Listbox.background", T.PANEL_2)
        self.root.option_add("*TCombobox*Listbox.foreground", T.TEXT)
        s.configure("TEntry", fieldbackground=T.PANEL_2, foreground=T.TEXT, padding=6, bordercolor=T.LINE,
                    insertcolor=T.TEXT)
        s.configure("TSpinbox", fieldbackground=T.PANEL_2, foreground=T.TEXT, arrowsize=13, padding=5,
                    bordercolor=T.LINE, arrowcolor=T.TEXT, background=T.PANEL_2)
        for widget in ("TRadiobutton", "TCheckbutton"):
            s.configure(widget, background=T.PANEL, foreground=T.TEXT, font=self._f(11),
                        indicatorcolor=T.PANEL_3, indicatorbackground=T.PANEL_3, padding=(2, 3))
            s.map(widget, indicatorcolor=[("selected", T.ACCENT)], background=[("active", T.PANEL)])
        s.configure("TNotebook", background=T.BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        s.configure("TNotebook.Tab", background=T.BG, foreground=T.MUTED, font=self._f(12, True),
                    padding=(20, 9), borderwidth=0, lightcolor=T.BG, darkcolor=T.BG, bordercolor=T.BG)
        s.layout("TNotebook.Tab", [("Notebook.tab", {"sticky": "nswe", "children": [
            ("Notebook.padding", {"side": "top", "sticky": "nswe", "children": [
                ("Notebook.label", {"side": "top", "sticky": ""})]})]})])
        s.map("TNotebook.Tab", background=[("selected", T.PANEL)], foreground=[("selected", T.ACCENT)])
        s.configure("Goal.Horizontal.TProgressbar", troughcolor=T.PANEL_2, background=T.ACCENT,
                    bordercolor=T.PANEL, lightcolor=T.ACCENT, darkcolor=T.ACCENT, thickness=8)
        s.configure("Treeview", background=T.PANEL, fieldbackground=T.PANEL, foreground=T.TEXT,
                    rowheight=30, borderwidth=0, font=self._f(11))
        s.configure("Treeview.Heading", background=T.PANEL_2, foreground=T.MUTED, font=self._f(9, True),
                    padding=(8, 6), borderwidth=0)
        s.map("Treeview", background=[("selected", "#2b5157")], foreground=[("selected", T.TEXT)])
        s.configure("Vertical.TScrollbar", background=T.PANEL_2, troughcolor=T.PANEL, bordercolor=T.PANEL,
                    arrowcolor=T.MUTED)

    # ================================================================== layout
    def _build(self, source, engine):
        T = Theme
        header = tk.Frame(self.root, bg=T.BG, padx=26, pady=12)
        header.pack(fill="x")
        mark = tk.Canvas(header, width=40, height=40, bg=T.BG, highlightthickness=0)
        mark.create_oval(2, 2, 38, 38, fill=T.ACCENT, outline="")
        mark.create_text(20, 21, text="H", fill="#06201a", font=self._f(17, True))
        mark.pack(side="left", padx=(0, 12))
        titles = tk.Frame(header, bg=T.BG)
        titles.pack(side="left")
        tk.Label(titles, text="HandRehab", bg=T.BG, fg=T.TEXT, font=self._f(20, True)).pack(anchor="w")
        tk.Label(titles, text="On-device hand rehabilitation tracker · follow your care team's plan",
                 bg=T.BG, fg=T.MUTED, font=self._f(11)).pack(anchor="w")
        accel = [n for n, k in (("Hailo-8", "hailo"), ("Coral", "coral_usb"), ("Coral", "coral_pcie"))
                 if self.fp["accelerators"].get(k)]
        board = self.fp["board"].split(" Rev")[0]
        if len(board) > 34:
            board = self.fp["board_short"]
        ttk.Button(header, text="📸  Capture  (F12)", style="Small.TButton", command=self.capture).pack(
            side="right", padx=(8, 0))
        self._chip(header, "●  Video never leaves this device", T.ACCENT)
        self._chip(header, "●  " + board + (" · " + " + ".join(dict.fromkeys(accel)) if accel else ""), T.INFO)

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=20, pady=(0, 14))
        pages = {}
        for key, title in (("practice", "Practice"), ("progress", "My progress"),
                           ("monitor", "System monitor"), ("bench", "Benchmarks")):
            pages[key] = ttk.Frame(self.tabs, style="Panel.TFrame", padding=16)
            self.tabs.add(pages[key], text=f"  {title}  ")
        self._build_practice(pages["practice"], source, engine)
        self._build_progress(pages["progress"])
        self._build_monitor(pages["monitor"])
        self._build_bench(pages["bench"])

    def _chip(self, parent, text, color):
        tk.Label(parent, text=f"  {text}  ", bg=Theme.PANEL, fg=color, font=self._f(10), pady=6).pack(
            side="right", padx=(8, 0))

    def _card(self, parent, title, value="–", size=24, color=Theme.ACCENT):
        card = tk.Frame(parent, bg=Theme.PANEL_2, padx=14, pady=9)
        tk.Label(card, text=title, bg=Theme.PANEL_2, fg=Theme.MUTED, font=self._f(9, True)).pack(anchor="w")
        label = tk.Label(card, text=value, bg=Theme.PANEL_2, fg=color, font=self._f(size, True))
        label.pack(anchor="w")
        sub = tk.Label(card, text="", bg=Theme.PANEL_2, fg=Theme.FAINT, font=self._f(9))
        sub.pack(anchor="w")
        return card, label, sub

    # ------------------------------------------------------------------ practice tab
    def _build_practice(self, parent, source, engine):
        T = Theme
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        left = ttk.Frame(parent, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))

        box = tk.Frame(left, bg=T.PREVIEW)
        box.pack(fill="both", expand=True)
        box.pack_propagate(False)
        self.preview = tk.Label(box, text="Camera preview\n\nPress Start practice (or Space) when you are ready",
                                bg=T.PREVIEW, fg=T.MUTED, font=self._f(13), compound="center")
        self.preview.pack(fill="both", expand=True)
        self.hud = tk.Label(box, text="", bg="#101a22", fg=T.MUTED, font=self._f(9), padx=8, pady=3)
        self.big_count = tk.Label(box, text="", bg="#101a22", fg=T.ACCENT, font=self._f(40, True), padx=16)
        self.overlay = tk.Label(box, text="", bg=T.PREVIEW, fg=T.ACCENT, font=self._f(84, True))

        banner = tk.Frame(left, bg=T.PANEL_2)
        banner.pack(fill="x", pady=(10, 0))
        self.status_bar = tk.Frame(banner, bg=T.LEVELS["idle"], width=6)
        self.status_bar.pack(side="left", fill="y")
        text = tk.Frame(banner, bg=T.PANEL_2, padx=14, pady=8)
        text.pack(side="left", fill="x", expand=True)
        self.status_var = tk.StringVar(value="Choose an exercise and hand, then start when ready.")
        self.hint_var = tk.StringVar(value="Keep your whole hand inside the camera view.")
        self.status_label = tk.Label(text, textvariable=self.status_var, bg=T.PANEL_2, fg=T.TEXT,
                                     font=self._f(14, True), anchor="w", justify="left", wraplength=700)
        self.status_label.pack(fill="x")
        self.hint_label = tk.Label(text, textvariable=self.hint_var, bg=T.PANEL_2, fg=T.MUTED, font=self._f(11),
                                   anchor="w", justify="left", wraplength=700)
        self.hint_label.pack(fill="x", pady=(2, 0))
        left.bind("<Configure>", lambda e: self._rewrap(max(e.width - 60, 300)))

        sig = tk.Frame(left, bg=T.PANEL_2, padx=12, pady=8)
        sig.pack(fill="x", pady=(10, 0))
        self.signal_title = tk.Label(sig, text="Movement signal", bg=T.PANEL_2, fg=T.MUTED, font=self._f(9, True))
        self.signal_title.pack(anchor="w")
        self.signal_canvas = tk.Canvas(sig, height=96, bg=T.PANEL_2, highlightthickness=0, bd=0)
        self.signal_canvas.pack(fill="x", pady=(4, 0))

        cards = ttk.Frame(left, style="Panel.TFrame")
        cards.pack(fill="x", pady=(10, 0))
        cards.columnconfigure(tuple(range(5)), weight=1, uniform="m")
        self.metric = {}
        for i, (title, key) in enumerate((("REPETITIONS", "count"), ("PER MINUTE", "rate"), ("PRACTICE TIME", "time"),
                                          ("LAST REPETITION", "range"), ("HAND TRACKING", "detect"))):
            card, value, sub = self._card(cards, title, "0" if key in ("count", "rate") else "–", size=22)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            self.metric[key] = (value, sub)
        self.metric["time"][0].configure(text="0:00")
        self.metric["detect"][0].configure(text="Not started", font=self._f(15, True), fg=T.FAINT)
        self.goal_bar = ttk.Progressbar(left, style="Goal.Horizontal.TProgressbar", maximum=100)
        self.goal_bar.pack(fill="x", pady=(10, 0))
        self.goal_text = ttk.Label(left, text="", style="Muted.TLabel")
        self.goal_text.pack(anchor="w", pady=(3, 0))

        side = ttk.Frame(parent, style="Panel.TFrame", width=int(330 * self.k))
        side.grid(row=0, column=1, sticky="ns")
        side.grid_propagate(False)
        side.pack_propagate(False)
        buttons = ttk.Frame(side, style="Panel.TFrame")
        buttons.pack(side="bottom", fill="x")
        self.start_button = ttk.Button(buttons, text="▶  Start practice", style="Accent.TButton", command=self.start)
        self.start_button.pack(fill="x", pady=(0, 6))
        row = ttk.Frame(buttons, style="Panel.TFrame")
        row.pack(fill="x")
        self.pause_button = ttk.Button(row, text="Pause", command=self.pause_resume, state="disabled")
        self.pause_button.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.stop_button = ttk.Button(row, text="Finish and save", command=self.finish, state="disabled")
        self.stop_button.pack(side="left", fill="x", expand=True)
        ttk.Label(buttons, text="Space start/pause · Esc finish · F11 full screen", style="Muted.TLabel",
                  font=self._f(9)).pack(anchor="w", pady=(6, 0))

        ttk.Label(side, text="Practice setup", style="Heading.TLabel").pack(anchor="w", pady=(0, 8))
        ttk.Label(side, text="EXERCISE", style="Field.TLabel").pack(anchor="w", pady=(0, 4))
        self.exercise_var = tk.StringVar(value=LABELS["finger_tap"])
        self.exercise_ids = {v: k for k, v in LABELS.items()}
        self.exercise_box = ttk.Combobox(side, textvariable=self.exercise_var, state="readonly",
                                         values=list(self.exercise_ids), font=self._f(12))
        self.exercise_box.pack(fill="x")
        self.exercise_box.bind("<<ComboboxSelected>>", lambda _e: self._setup_changed())
        self.instructions = ttk.Label(side, text="", style="Muted.TLabel", wraplength=int(290 * self.k), justify="left")
        self.instructions.pack(anchor="w", pady=(5, 0))

        ttk.Label(side, text="HAND TO FOLLOW", style="Field.TLabel").pack(anchor="w", pady=(10, 2))
        self.hand_var = tk.StringVar(value="right")
        hand_row = ttk.Frame(side, style="Panel.TFrame")
        hand_row.pack(fill="x")
        self.hand_buttons = []
        for text, value in (("Right", "right"), ("Left", "left")):
            button = ttk.Radiobutton(hand_row, text=text, variable=self.hand_var, value=value,
                                     command=self._setup_changed)
            button.pack(side="left", expand=True, fill="x")
            self.hand_buttons.append(button)

        goal_row = ttk.Frame(side, style="Panel.TFrame")
        goal_row.pack(fill="x", pady=(10, 0))
        ttk.Label(goal_row, text="REPETITION GOAL", style="Field.TLabel").pack(side="left")
        self.goal_var = tk.StringVar(value="20")
        self.goal_spin = ttk.Spinbox(goal_row, from_=0, to=500, increment=5, textvariable=self.goal_var, width=6,
                                     font=self._f(12))
        self.goal_spin.pack(side="right")

        ttk.Label(side, text="PROCESSING ENGINE", style="Field.TLabel").pack(anchor="w", pady=(12, 4))
        self.engine_names = {}
        for key in ENGINE_ORDER:
            ok, _why = self.engine_status.get(key, (False, ""))
            self.engine_names[ENGINE_LABELS[key] + ("" if ok else "  (unavailable)")] = key
        self.engine_var = tk.StringVar(value=self._engine_label(engine))
        self.engine_box = ttk.Combobox(side, textvariable=self.engine_var, state="readonly",
                                       values=list(self.engine_names), font=self._f(12))
        self.engine_box.pack(fill="x")
        self.engine_box.bind("<<ComboboxSelected>>", lambda _e: self._engine_changed())
        self.engine_note = ttk.Label(side, text="", style="Muted.TLabel", wraplength=int(290 * self.k), justify="left",
                                     font=self._f(9))
        self.engine_note.pack(anchor="w", pady=(3, 0))

        cal = tk.Frame(side, bg=T.PANEL_2, padx=12, pady=9)
        cal.pack(fill="x", pady=(12, 0))
        tk.Label(cal, text="PERSONAL RANGE", bg=T.PANEL_2, fg=T.MUTED, font=self._f(9, True)).pack(anchor="w")
        self.cal_text = tk.Label(cal, text="", bg=T.PANEL_2, fg=T.TEXT, font=self._f(10), justify="left",
                                 wraplength=int(280 * self.k), anchor="w")
        self.cal_text.pack(fill="x", pady=(2, 6))
        cal_row = tk.Frame(cal, bg=T.PANEL_2)
        cal_row.pack(fill="x")
        self.cal_button = ttk.Button(cal_row, text="Calibrate my range", style="Small.TButton",
                                     command=self.calibrate)
        self.cal_button.pack(side="left")
        self.cal_reset = ttk.Button(cal_row, text="Use standard", style="Small.TButton",
                                    command=self.reset_calibration)
        self.cal_reset.pack(side="left", padx=(6, 0))

        self.mirror_var = tk.BooleanVar(value=True)
        self.smooth_var = tk.BooleanVar(value=True)
        self.sound_var = tk.BooleanVar(value=False)
        self.camera_open = False
        self.camera_toggle = ttk.Button(side, text="More options ▾", style="Link.TButton",
                                        command=self.toggle_camera)
        self.camera_toggle.pack(anchor="w", pady=(6, 0))
        self.camera_panel = ttk.Frame(side, style="Panel.TFrame")
        ttk.Checkbutton(self.camera_panel, text="Mirror the preview", variable=self.mirror_var).pack(anchor="w")
        self.smooth_check = ttk.Checkbutton(self.camera_panel, text="Smooth landmarks (One Euro filter)",
                                            variable=self.smooth_var)
        self.smooth_check.pack(anchor="w")
        ttk.Checkbutton(self.camera_panel, text="Sound on each repetition", variable=self.sound_var).pack(anchor="w")
        self.autocap_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.camera_panel, text="Capture screenshot + benchmark when I finish",
                        variable=self.autocap_var).pack(anchor="w")
        ttk.Label(self.camera_panel, text="Camera: number, video file, 'pi' or 'synthetic'",
                  style="Muted.TLabel", font=self._f(9)).pack(anchor="w", pady=(6, 0))
        self.source_var = tk.StringVar(value=source)
        self.source_entry = ttk.Entry(self.camera_panel, textvariable=self.source_var, font=self._f(12))
        self.source_entry.pack(fill="x", pady=(3, 0))
        self._setup_changed()
        self._engine_changed()

    # ------------------------------------------------------------------ progress tab
    def _build_progress(self, parent):
        T = Theme
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(3, weight=1)
        top = ttk.Frame(parent, style="Panel.TFrame")
        top.grid(row=0, column=0, sticky="ew")
        ttk.Label(top, text="My progress", style="Heading.TLabel").pack(side="left")
        ttk.Button(top, text="Export report…", style="Small.TButton", command=self.export_progress).pack(
            side="right")
        ttk.Button(top, text="Export CSV…", style="Small.TButton", command=self.export_csv).pack(
            side="right", padx=(0, 6))
        self.filter_var = tk.StringVar(value=self.ALL)
        box = ttk.Combobox(top, textvariable=self.filter_var, state="readonly", width=18,
                           values=[self.ALL, *self.exercise_ids], font=self._f(11))
        box.pack(side="right", padx=(0, 12))
        box.bind("<<ComboboxSelected>>", lambda _e: self.refresh_history())

        stats = ttk.Frame(parent, style="Panel.TFrame")
        stats.grid(row=1, column=0, sticky="ew", pady=12)
        stats.columnconfigure(tuple(range(5)), weight=1, uniform="s")
        self.stat = {}
        for i, (title, key) in enumerate((("PRACTICES", "sessions"), ("TOTAL REPETITIONS", "total"),
                                          ("BEST PRACTICE", "best"), ("AVERAGE PER MINUTE", "rate"),
                                          ("THIS WEEK", "week"))):
            card, value, sub = self._card(stats, title, size=22)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            self.stat[key] = (value, sub)

        charts = ttk.Frame(parent, style="Panel.TFrame")
        charts.grid(row=2, column=0, sticky="ew")
        charts.columnconfigure((0, 1), weight=1, uniform="c")
        f1 = tk.Frame(charts, bg=T.PANEL_2, padx=12, pady=10)
        f1.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        tk.Label(f1, text="Repetitions, last 12 practices", bg=T.PANEL_2, fg=T.MUTED,
                 font=self._f(9, True)).pack(anchor="w")
        self.trend = tk.Canvas(f1, height=170, bg=T.PANEL_2, highlightthickness=0, bd=0)
        self.trend.pack(fill="x", pady=(6, 0))
        self.trend.bind("<Configure>", lambda _e: self._draw_trend(self._filtered_rows()))
        self.rate_chart = LineChart(charts, "Repetitions per minute, last 12 practices", "/min", Theme.INFO, 170)
        self.rate_chart.frame.grid(row=0, column=1, sticky="nsew")
        self.rate_chart.canvas.bind("<Configure>", lambda _e: self._draw_rate_trend(self._filtered_rows()))

        table = ttk.Frame(parent, style="Panel.TFrame")
        table.grid(row=3, column=0, sticky="nsew", pady=(12, 0))
        cols = (("date", "DATE", 150, "w"), ("exercise", "EXERCISE", 150, "w"), ("hand", "HAND", 70, "center"),
                ("count", "REPS", 70, "center"), ("rate", "PER MIN", 80, "center"),
                ("duration", "TIME", 80, "center"), ("range", "MEAN RANGE", 100, "center"),
                ("slowing", "SLOWING", 90, "center"), ("tracked", "TRACKED", 90, "center"),
                ("engine", "ENGINE", 120, "center"))
        self.table = ttk.Treeview(table, columns=[c[0] for c in cols], show="headings", height=6)
        for key, title, width, anchor in cols:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, anchor=anchor, stretch=True)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.table.tag_configure("odd", background="#19242f")

    # ------------------------------------------------------------------ monitor tab
    def _build_monitor(self, parent):
        T = Theme
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)
        top = ttk.Frame(parent, style="Panel.TFrame")
        top.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(top, text="System monitor", style="Heading.TLabel").pack(side="left")
        self.monitor_note = ttk.Label(top, text="", style="Muted.TLabel")
        self.monitor_note.pack(side="right")

        grid = ttk.Frame(parent, style="Panel.TFrame")
        grid.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 10))
        grid.columnconfigure(tuple(range(6)), weight=1, uniform="k")
        self.kpi = {}
        specs = (("PIPELINE FPS", "fps"), ("TRACKER LATENCY", "lat"), ("PALM DETECTOR", "det"),
                 ("HAND LANDMARKS", "lmk"), ("DETECTOR RUNS", "rate"), ("TO ON-SCREEN", "disp"),
                 ("CPU LOAD", "cpu"), ("SOC TEMPERATURE", "temp"), ("ARM CLOCK", "clock"),
                 ("POWER (PMIC)", "power"), ("ACCELERATOR", "accel"), ("THROTTLING", "thr"))
        for i, (title, key) in enumerate(specs):
            card, value, sub = self._card(grid, title, size=17, color=T.TEXT)
            card.grid(row=i // 6, column=i % 6, sticky="nsew", padx=(0 if i % 6 == 0 else 8, 0),
                      pady=(0 if i < 6 else 8, 0))
            self.kpi[key] = (value, sub)

        charts = ttk.Frame(parent, style="Panel.TFrame")
        charts.grid(row=2, column=0, sticky="nsew", padx=(0, 12))
        charts.columnconfigure((0, 1), weight=1, uniform="ch")
        charts.rowconfigure((0, 1), weight=1)
        self.chart = {"fps": LineChart(charts, "Pipeline FPS, last 60 s", "FPS", T.ACCENT,
                                       empty="Start a practice to measure the pipeline"),
                      "latency": LineChart(charts, "Tracker latency, last 60 s", "ms", T.INFO,
                                           empty="Start a practice to measure the pipeline"),
                      "temp": LineChart(charts, "SoC temperature, last 60 s", "°C", T.WARN, fixed_max=90,
                                        empty="Read with vcgencmd on the Raspberry Pi"),
                      "cpu": LineChart(charts, "CPU load, last 60 s", "%", "#c39bff", fixed_max=100)}
        for i, ch in enumerate(self.chart.values()):
            ch.frame.grid(row=i // 2, column=i % 2, sticky="nsew", padx=(0 if i % 2 == 0 else 8, 0),
                          pady=(0 if i < 2 else 8, 0))

        info = tk.Frame(parent, bg=T.PANEL_2, padx=14, pady=10, width=int(330 * self.k))
        info.grid(row=2, column=1, sticky="nsew")
        tk.Label(info, text="THIS DEVICE", bg=T.PANEL_2, fg=T.MUTED, font=self._f(9, True)).pack(anchor="w")
        fp = self.fp
        lines = [("Board", fp["board"]), ("OS", fp["os"]), ("Cores", str(fp["cpu_count"])),
                 ("Coral", "found" + (f" (USB {fp['accelerators']['coral_usb_speed_mbps']} Mb/s)"
                                      if fp["accelerators"].get("coral_usb_speed_mbps") else "")
                  if fp["accelerators"]["coral_usb"] or fp["accelerators"]["coral_pcie"] else "not found"),
                 ("Hailo", "found" if fp["accelerators"]["hailo"] else "not found")]
        for k, v in lines:
            row = tk.Frame(info, bg=T.PANEL_2)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=k, bg=T.PANEL_2, fg=T.FAINT, font=self._f(10), width=7, anchor="w").pack(side="left")
            tk.Label(row, text=v, bg=T.PANEL_2, fg=T.TEXT, font=self._f(10), anchor="w", justify="left",
                     wraplength=int(220 * self.k)).pack(side="left", fill="x")
        tk.Label(info, text="ENGINES", bg=T.PANEL_2, fg=T.MUTED, font=self._f(9, True)).pack(anchor="w", pady=(10, 2))
        for key in ENGINE_ORDER:
            ok, why = self.engine_status[key]
            row = tk.Frame(info, bg=T.PANEL_2)
            row.pack(fill="x", pady=1)
            tk.Label(row, text="●", bg=T.PANEL_2, fg=T.ACCENT if ok else T.FAINT, font=self._f(10)).pack(side="left")
            tk.Label(row, text=f" {ENGINE_LABELS[key]}: {why}", bg=T.PANEL_2, fg=T.TEXT if ok else T.MUTED,
                     font=self._f(9), anchor="w", justify="left", wraplength=280).pack(side="left", fill="x")
        rt = ", ".join(f"{k} {v}" for k, v in fp["runtimes"].items() if v and k != "psutil")
        tk.Label(info, text="RUNTIMES", bg=T.PANEL_2, fg=T.MUTED, font=self._f(9, True)).pack(anchor="w", pady=(10, 2))
        tk.Label(info, text=rt, bg=T.PANEL_2, fg=T.MUTED, font=self._f(9), justify="left", wraplength=int(290 * self.k),
                 anchor="w").pack(fill="x")

    # ------------------------------------------------------------------ bench tab
    def _build_bench(self, parent):
        T = Theme
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(1, weight=1)
        ttk.Label(parent, text="Benchmarks", style="Heading.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")

        form = tk.Frame(parent, bg=T.PANEL_2, padx=16, pady=12, width=int(360 * self.k))
        form.grid(row=1, column=0, sticky="nsw", padx=(0, 14), pady=(10, 0))
        form.grid_propagate(False)
        form.pack_propagate(False)

        def field(text):
            tk.Label(form, text=text, bg=T.PANEL_2, fg=T.MUTED, font=self._f(9, True)).pack(anchor="w", pady=(8, 3))

        tk.Label(form, text="Measure this board with the same clip and settings as the other boards. Each run "
                            "saves one JSON result with telemetry and provenance.", bg=T.PANEL_2, fg=T.MUTED,
                 font=self._f(9), wraplength=int(290 * self.k), justify="left").pack(anchor="w")
        field("ENGINE")
        self.bench_engine = tk.StringVar(value=self.engine_var.get())
        ttk.Combobox(form, textvariable=self.bench_engine, state="readonly",
                     values=list(self.engine_names), font=self._f(11)).pack(fill="x")
        field("SOURCE (use the shared benchmark clip)")
        src_row = tk.Frame(form, bg=T.PANEL_2)
        src_row.pack(fill="x")
        self.bench_source = tk.StringVar(value=self.source_var.get())
        ttk.Entry(src_row, textvariable=self.bench_source, font=self._f(11)).pack(side="left", fill="x", expand=True)
        ttk.Button(src_row, text="…", width=3, style="Small.TButton",
                   command=lambda: self.bench_source.set(filedialog.askopenfilename(parent=self.root) or
                                                         self.bench_source.get())).pack(side="left", padx=(4, 0))
        field("MODE")
        self.bench_mode = tk.StringVar(value="offline")
        mode_row = tk.Frame(form, bg=T.PANEL_2)
        mode_row.pack(fill="x")
        for text, value in (("Offline throughput", "offline"), ("Live camera", "live")):
            tk.Radiobutton(mode_row, text=text, variable=self.bench_mode, value=value, bg=T.PANEL_2, fg=T.TEXT,
                           selectcolor=T.PANEL_3, activebackground=T.PANEL_2, activeforeground=T.TEXT,
                           font=self._f(10), highlightthickness=0).pack(side="left", padx=(0, 10))
        grid = tk.Frame(form, bg=T.PANEL_2)
        grid.pack(fill="x", pady=(8, 0))
        self.bench_vars = {}
        for i, (text, key, default) in enumerate((("SECONDS", "duration", "60"), ("MANUAL COUNT", "truth", ""),
                                                  ("METER W (LOAD)", "watts", ""), ("METER W (IDLE)", "idle_watts", ""))):
            cell = tk.Frame(grid, bg=T.PANEL_2)
            cell.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0, 8), pady=(0, 6))
            tk.Label(cell, text=text, bg=T.PANEL_2, fg=T.MUTED, font=self._f(8, True)).pack(anchor="w")
            var = tk.StringVar(value=default)
            ttk.Entry(cell, textvariable=var, width=12, font=self._f(11)).pack(fill="x")
            self.bench_vars[key] = var
        grid.columnconfigure((0, 1), weight=1)
        self.bench_tracking = tk.BooleanVar(value=True)
        tk.Checkbutton(form, text="Tracking shortcut (off: detect every frame)", variable=self.bench_tracking,
                       bg=T.PANEL_2, fg=T.TEXT, selectcolor=T.PANEL_3, activebackground=T.PANEL_2,
                       activeforeground=T.TEXT, font=self._f(10), highlightthickness=0).pack(anchor="w", pady=(4, 0))
        btns = tk.Frame(form, bg=T.PANEL_2)
        btns.pack(fill="x", pady=(12, 0))
        self.bench_run = ttk.Button(btns, text="▶  Run benchmark", style="Accent.TButton", command=self.run_benchmark)
        self.bench_run.pack(side="left", fill="x", expand=True)
        self.bench_cancel = ttk.Button(btns, text="Stop", command=self.bench_stop.set, state="disabled")
        self.bench_cancel.pack(side="left", padx=(6, 0))
        self.bench_bar = ttk.Progressbar(form, style="Goal.Horizontal.TProgressbar", maximum=100)
        self.bench_bar.pack(fill="x", pady=(10, 0))
        self.bench_status = tk.Label(form, text="Idle.", bg=T.PANEL_2, fg=T.MUTED, font=self._f(9),
                                     wraplength=int(290 * self.k), justify="left", anchor="w")
        self.bench_status.pack(fill="x", pady=(4, 0))

        right = ttk.Frame(parent, style="Panel.TFrame")
        right.grid(row=1, column=1, sticky="nsew", pady=(10, 0))
        right.rowconfigure(2, weight=1)
        right.columnconfigure(0, weight=1)
        self.matrix = tk.Frame(right, bg=T.PANEL)
        self.matrix.grid(row=0, column=0, sticky="ew")
        actions = ttk.Frame(right, style="Panel.TFrame")
        actions.grid(row=1, column=0, sticky="ew", pady=(12, 8))
        ttk.Label(actions, text="All runs", style="Field.TLabel").pack(side="left")
        for text, cmd in (("Open evidence", self.open_evidence_folder), ("Open folder", self.open_bench_folder),
                          ("Copy table", self.copy_markdown),
                          ("Open comparison report", self.open_report)):
            ttk.Button(actions, text=text, style="Small.TButton", command=cmd).pack(side="right", padx=(6, 0))
        cols = (("label", "CONFIG", 120), ("mode", "MODE", 70), ("date", "DATE", 130), ("fps", "FPS", 60),
                ("p95", "P95 MS", 70), ("det", "DETECTOR", 80), ("temp", "TEMP MAX", 80), ("power", "POWER W", 75),
                ("fpsw", "FPS/W", 60), ("thr", "THROTTLED", 85))
        self.bench_table = ttk.Treeview(right, columns=[c[0] for c in cols], show="headings")
        for key, title, width in cols:
            self.bench_table.heading(key, text=title)
            self.bench_table.column(key, width=width, anchor="center" if key != "label" else "w", stretch=True)
        self.bench_table.grid(row=2, column=0, sticky="nsew")
        self.bench_table.tag_configure("odd", background="#19242f")

    # ================================================================== small helpers
    def _bind_keys(self):
        self.root.bind("<space>", lambda e: None if isinstance(e.widget, (tk.Entry, ttk.Entry, ttk.Spinbox))
                       else (self.pause_resume() if self._practising() else self.start()))
        self.root.bind("<Escape>", lambda _e: self.finish())
        self.root.bind("<F12>", lambda _e: self.capture())
        self.root.bind("<F11>", lambda _e: self.root.attributes(
            "-fullscreen", not self.root.attributes("-fullscreen")))

    def _practising(self):
        return self.session is not None and self.mode == "practice" and self.countdown_left <= 0

    def _rewrap(self, width):
        self.status_label.configure(wraplength=width)
        self.hint_label.configure(wraplength=width)

    def _set_status(self, text, level="info", hint=None):
        self.status_var.set(text)
        self.status_bar.configure(bg=Theme.LEVELS.get(level, Theme.INFO))
        if hint is not None:
            self.hint_var.set(hint)

    def _show_overlay(self, text, mode, size=84, color=Theme.ACCENT, rely=0.5):
        self._overlay_mode = mode
        self.overlay.configure(text=text, font=self._f(size, True), fg=color)
        self.overlay.place(relx=0.5, rely=rely, anchor="center")

    def _hide_overlay(self, mode=None):
        if mode is None or self._overlay_mode == mode:
            self.overlay.place_forget()
            self._overlay_mode = None

    def _engine_label(self, key):
        return next((label for label, k in self.engine_names.items() if k == key), ENGINE_LABELS["tflite"])

    def _engine(self, var=None):
        return self.engine_names.get((var or self.engine_var).get(), "tflite")

    def _exercise(self):
        return self.exercise_ids[self.exercise_var.get()]

    def _engine_changed(self):
        key = self._engine()
        ok, why = self.engine_status.get(key, (False, ""))
        self.engine_note.configure(text=BACKENDS[key] + (" · ready" if ok else f" · {why}"),
                                   foreground=Theme.MUTED if ok else Theme.WARN)

    def _setup_changed(self):
        ex = self._exercise()
        self.instructions.configure(text=TIPS[ex])
        cal = self.profiles.get(ex, self.hand_var.get())
        if ex == "finger_sequence":
            self.cal_text.configure(text="Finger sequence uses fixed touch distances.")
            self.cal_button.configure(state="disabled")
            self.cal_reset.configure(state="disabled")
        elif cal:
            self.cal_text.configure(text=f"Calibrated {cal.date[:10]} · counts between {cal.lo:.2f} and "
                                         f"{cal.hi:.2f} (your range {cal.range_min:.2f}–{cal.range_max:.2f})")
            self.cal_button.configure(state="normal")
            self.cal_reset.configure(state="normal")
        else:
            self.cal_text.configure(text="Using standard thresholds. Calibrate so counting fits your own "
                                         "comfortable range of movement.")
            self.cal_button.configure(state="normal")
            self.cal_reset.configure(state="disabled")

    def toggle_camera(self):
        self.camera_open = not self.camera_open
        if self.camera_open:
            self.camera_panel.pack(fill="x", pady=(0, 6), after=self.camera_toggle)
            self.camera_toggle.configure(text="More options ▴")
        else:
            self.camera_panel.pack_forget()
            self.camera_toggle.configure(text="More options ▾")

    def _lock_setup(self, locked: bool):
        state = "disabled" if locked else "readonly"
        for widget in (self.exercise_box, self.engine_box):
            widget.configure(state=state)
        for widget in self.hand_buttons:
            widget.configure(state="disabled" if locked else "normal")
        self.goal_spin.configure(state="disabled" if locked else "normal")
        self.source_entry.configure(state="disabled" if locked else "normal")
        self.smooth_check.configure(state="disabled" if locked else "normal")
        self.cal_button.configure(state="disabled" if locked else "normal")
        if locked:
            self.cal_reset.configure(state="disabled")
        else:
            self._setup_changed()

    # ================================================================== sessions
    def _new_session(self, calibration=None):
        engine = self._engine()
        ok, why = self.engine_status.get(engine, (False, ""))
        if not ok:
            messagebox.showwarning("Engine not available", f"{ENGINE_LABELS[engine]} is not available on this "
                                   f"device:\n\n{why}", parent=self.root)
            return None
        if self.bench_thread and self.bench_thread.is_alive():
            messagebox.showinfo("Benchmark running", "Wait for the benchmark to finish first.", parent=self.root)
            return None
        source = "synthetic" if engine == "synthetic" else self.source_var.get().strip() or "0"
        self.last_frame_id = -1
        self.display_lat.clear()
        self.display_all = []
        self.captures = []
        return LiveSession(engine, source, self._exercise(), self.hand_var.get(), calibration=calibration,
                           smoothing=self.smooth_var.get()).start()

    def start(self):
        if self.session is not None:
            return
        cal = self.profiles.get(self._exercise(), self.hand_var.get())
        self.session = self._new_session(cal)
        if self.session is None:
            return
        self.mode = "practice"
        self.goal = max(0, int(_num(self.goal_var.get())))
        self.goal_announced = False
        self.last_count = 0
        self.countdown_left = 3
        self._hide_overlay()
        self._lock_setup(True)
        self.start_button.configure(state="disabled")
        for key, text in (("count", "0"), ("rate", "0"), ("time", "0:00"), ("range", "–")):
            self.metric[key][0].configure(text=text)
            self.metric[key][1].configure(text="")
        self._update_goal(0)
        self._set_status(f"Get ready. Hold your {self.hand_var.get()} hand up to the camera.", "info",
                         "Counting starts after the countdown · Esc cancels.")
        self.root.after(400, self._countdown)

    def _countdown(self):
        s = self.session
        if s is None or self.mode != "practice":
            return
        if s.state == "starting":                   # still loading the model / opening the camera
            self.root.after(150, self._countdown)
            return
        if s.state == "error":
            return
        if self.countdown_left > 0:
            self._show_overlay(str(self.countdown_left), "countdown")
            self.countdown_left -= 1
            self.root.after(1000, self._countdown)
            return
        self._hide_overlay("countdown")
        s.begin_counting()
        self.pause_button.configure(state="normal", text="Pause")
        self.stop_button.configure(state="normal")

    def pause_resume(self):
        s = self.session
        if s is None or self.mode != "practice" or s.state not in ("counting", "paused"):
            return
        paused = s.state == "counting"
        s.pause(paused)
        self.pause_button.configure(text="▶  Resume" if paused else "Pause")
        if paused:
            self._set_status("Practice paused. Resume when you feel ready.", "info",
                             "Your repetitions are kept. Finish and save whenever you like.")

    def finish(self):
        s = self.session
        if s is None or self.mode != "practice" or self._busy:
            return
        if s.state in ("starting", "preview"):     # Esc during the countdown cancels without saving
            self._end_session()
            self.preview.configure(image="", text="Practice cancelled.\n\nPress Start practice when you are ready.")
            self.preview.image = None
            self._set_status("Practice cancelled.", "info", "Nothing was saved. Press Start practice when you are ready.")
            return
        if s.state not in ("counting", "paused", "ended"):
            return
        self._busy = True        # a capture refreshes the window; that must not re-enter finish()
        try:
            self._finish(s)
        finally:
            self._busy = False

    def _finish(self, s):
        if self.autocap_var.get():
            self.capture(quiet=True)                 # the practice screen as it looks right now
        last_frame = s.snapshot()["frame"]
        s.stop()
        result = s.result()
        hand = self.hand_var.get()
        try:
            log_session(self.log_path, result, hand, result["backend"])
        except OSError as exc:
            messagebox.showerror("Could not save", str(exc), parent=self.root)
        bench_path = None
        if self.autocap_var.get():
            try:
                from .bench import result_from_live, save
                demo = result_from_live(s, self.telemetry.snapshot(), self.display_all, self.captures)
                if demo is not None:
                    bench_path = save(demo)
                    result["benchmark_file"] = str(bench_path)
            except Exception as exc:                 # never lose the practice because of the benchmark file
                result["benchmark_error"] = f"{type(exc).__name__}: {exc}"
        self._summary_engine, self._summary_frame, self._summary_session = s.backend, last_frame, s
        self._end_session()
        self.preview.configure(image="", text="Practice saved.\n\nPress Start practice for another round.")
        self.preview.image = None
        self._set_status(f"Saved: {result['count']} repetitions in {result['active_s']:.0f} seconds. Well done!",
                         "ok", "See your history under My progress.")
        self.metric["detect"][0].configure(text="Finished", fg=Theme.INFO)
        self.refresh_history()
        self.refresh_benchmarks()
        self._summary_dialog(result)

    def _end_session(self):
        if self.session is not None and self.session.state not in ("finished", "error"):
            self.session.stop()
        self.session = None
        self.mode = None
        self.countdown_left = 0
        self._hide_overlay()
        self.hud.place_forget()
        self.big_count.place_forget()
        self._lock_setup(False)
        self.start_button.configure(state="normal")
        self.pause_button.configure(state="disabled", text="Pause")
        self.stop_button.configure(state="disabled")

    def _summary_dialog(self, m):
        T = Theme
        win = tk.Toplevel(self.root, bg=T.PANEL, padx=24, pady=20)
        win.title("Practice summary")
        win.transient(self.root)
        win.resizable(False, False)
        tk.Label(win, text="Practice summary", bg=T.PANEL, fg=T.TEXT, font=self._f(16, True)).pack(anchor="w")
        tk.Label(win, text=f"{LABELS.get(m['exercise'], m['exercise'])} · {self.hand_var.get()} hand · "
                           f"{ENGINE_LABELS.get(self._engine(), m['backend'])}", bg=T.PANEL, fg=T.MUTED,
                 font=self._f(10)).pack(anchor="w", pady=(0, 12))
        grid = tk.Frame(win, bg=T.PANEL)
        grid.pack()
        frames = m.get("frames") or 0
        tracked = m.get("accepted_frames", 0) / frames if frames else None
        items = [("Repetitions", str(m["count"])), ("Practice time", f"{m['active_s']:.0f} s"),
                 ("Per minute", _fmt(m["count"] * 60 / m["active_s"] if m["active_s"] else None, "{:.0f}")),
                 ("Hand tracked", _fmt(tracked, "{:.0%}"))]
        if "mean_amplitude" in m:
            def change(v):                     # report "+0%" rather than "-0%" for no change
                v = -(v or 0.0)
                return _fmt(0.0 if abs(v) < 0.005 else v, "{:+.0%}")
            items += [("Mean range", _fmt(m.get("mean_amplitude"), "{:.2f}")),
                      ("Range change", change(m.get("amplitude_decay"))),
                      ("Speed change", change(m.get("slowing"))),
                      ("Pauses", str(m.get("pauses", 0)))]
        if "touch_accuracy" in m:
            items += [("Touches", str(m["touches"])), ("In order", _fmt(m["touch_accuracy"], "{:.0%}"))]
        if "in_range_pct" in m:
            items += [("Full-range reps", f"{m['in_range_reps']} · {m['in_range_pct']:.0%}")]
        for i, (k, v) in enumerate(items):
            card, value, _sub = self._card(grid, k.upper(), v, size=18)
            card.grid(row=i // 4, column=i % 4, padx=4, pady=4, sticky="nsew")
        tk.Label(win, text="Full-range repetitions cover at least 70% of your calibrated movement. "
                           "Range and speed changes compare the second half of the practice with the first. "
                           "These are practice measurements, not a clinical assessment.", bg=T.PANEL, fg=T.FAINT,
                 font=self._f(9), wraplength=560, justify="left").pack(anchor="w", pady=(12, 6))
        if m.get("benchmark_file"):
            tk.Label(win, text=f"Saved as a live benchmark: {Path(m['benchmark_file']).name}"
                               f"  ·  {len(self.captures)} screenshot(s) in {EVIDENCE_DIR}",
                     bg=T.PANEL, fg=T.ACCENT, font=self._f(9), wraplength=560, justify="left").pack(anchor="w")
        elif m.get("benchmark_error"):
            tk.Label(win, text=f"Benchmark file not saved: {m['benchmark_error']}", bg=T.PANEL, fg=T.WARN,
                     font=self._f(9), wraplength=560, justify="left").pack(anchor="w")
        actions = tk.Frame(win, bg=T.PANEL)
        actions.pack(fill="x", pady=(8, 0))

        def again():
            win.destroy()
            self.start()

        ttk.Button(actions, text="Practice again", style="Accent.TButton", command=again).pack(side="right")
        ttk.Button(actions, text="Close", command=win.destroy).pack(side="right", padx=(0, 6))
        win.bind("<Escape>", lambda _e: win.destroy())
        win.bind("<F12>", lambda _e: self._capture_summary(win))
        if self.autocap_var.get():
            self.root.after(700, lambda: self._capture_summary(win))

    # ------------------------------------------------------------------ calibration
    def calibrate(self):
        if self.session is not None:
            return
        self.session = self._new_session(None)
        if self.session is None:
            return
        self.mode = "calibrate"
        self.calib_started = 0.0
        self._lock_setup(True)
        self.start_button.configure(state="disabled")
        word = "tap your thumb and index finger" if self._exercise() == "finger_tap" else "open and close your hand"
        self._set_status(f"Calibration: {word} as fully as is comfortable, a few times.", "info",
                         f"Recording starts shortly and lasts {CALIBRATE_SECONDS} seconds.")
        self.root.after(300, self._calibration_step)

    def _calibration_step(self):
        s = self.session
        if s is None or self.mode != "calibrate":
            return
        if s.state == "starting":
            self.root.after(150, self._calibration_step)
            return
        if s.state == "error":
            return
        now = time.perf_counter()
        if not self.calib_started:
            self.calib_started = now
            s.start_recording()
        left = CALIBRATE_SECONDS - (now - self.calib_started)
        if left > 0:
            self.overlay.configure(text=f"{left:.0f}", font=self._f(54, True))
            self.overlay.place(relx=0.5, rely=0.12, anchor="n")
            self.root.after(200, self._calibration_step)
            return
        values = s.stop_recording()
        self.overlay.configure(font=self._f(84, True))
        ex, hand = self._exercise(), self.hand_var.get()
        self._end_session()
        try:
            cal = fit(ex, hand, values)
        except CalibrationError as exc:
            self._set_status("Calibration not saved.", "warn", str(exc))
            return
        self.profiles.save(cal)
        self._setup_changed()
        self.preview.configure(image="", text="Calibration saved.\n\nPress Start practice to begin.")
        self.preview.image = None
        self._set_status(f"Calibrated to your range: {cal.range_min:.2f} – {cal.range_max:.2f}.", "ok",
                         f"Repetitions now count between {cal.lo:.2f} and {cal.hi:.2f}.")

    def reset_calibration(self):
        self.profiles.clear(self._exercise(), self.hand_var.get())
        self._setup_changed()

    # ================================================================== UI loop
    def _ui_loop(self):
        try:
            self._render()
        finally:
            self.root.after(33, self._ui_loop)

    def _render(self):
        s = self.session
        if s is None or self._busy:
            return
        snap = s.snapshot(self.last_frame_id)
        if snap["state"] == "error":
            msg = snap["error"]
            self._end_session()
            self._set_status("Could not start the camera or hand tracker.", "bad", msg)
            messagebox.showerror("Could not start", f"{msg}\n\nCheck the camera setting and the processing "
                                 "engine, then try again.", parent=self.root)
            return
        if snap["frame"] is not None:
            self.last_frame_id = snap["frame_id"]
            self._show_frame(snap["frame"])
            lat_ms = (time.perf_counter() - snap["captured_at"]) * 1000
            self.display_lat.append(lat_ms)
            if snap["state"] == "counting":
                self.display_all.append(round(lat_ms, 2))
        perf = snap["perf"]
        fps = perf.get("fps")
        # Self-documenting readout for screenshots: config name (as in the report), where each model runs, speed.
        config = device.config_label(s.backend, self.fp)
        where = ""
        if s.placement:
            names = {"cpu": "CPU", "edgetpu": "Coral TPU", "hailo": "Hailo-8"}
            where = f"  ·  detector on {names.get(s.placement.get('palm'), '?')}, " \
                    f"landmarks on {names.get(s.placement.get('landmark'), '?')}"
        elif s.backend == "hailo":
            where = "  ·  detector + landmarks on Hailo-8"
        hud = (f"{config}{where}  ·  {_fmt(fps, '{:.0f}')} FPS  ·  {_fmt(perf.get('tracker_ms'), '{:.1f}')} ms")
        if perf.get("detector_rate") is not None:
            hud += f"  ·  detector runs {perf['detector_rate']:.0%}"
        temp = self.telemetry.latest().get("soc_temp_c")
        if temp is not None:
            hud += f"  ·  {temp:.0f} °C"
        self.hud.configure(text=hud)
        self.hud.place(x=10, y=10)
        if snap["state"] == "ended" and self.mode == "practice":
            self.finish()
            return
        if self.mode == "calibrate":
            n = snap["recording"]
            self._draw_signal(snap)
            if n is not None:
                self.hint_var.set(f"Recording your range… {n} samples")
            return
        level, text = snap["status"]
        if snap["state"] == "paused":
            if self._overlay_mode != "paused":
                self._show_overlay("Paused", "paused", size=42, color=Theme.INFO)
        elif self._overlay_mode == "paused":
            self._hide_overlay("paused")
        counting = snap["state"] in ("counting", "paused")
        if snap["state"] == "counting":
            ui_level = {"ok": "ok", "wrong": "warn", "none": "warn", "low": "warn"}.get(level, "info")
            self._set_status(text, ui_level)
            self.hint_var.set(self._hint(snap))
        det = {"ok": ("Good", Theme.ACCENT), "wrong": ("Other hand", Theme.WARN), "none": ("Searching…", Theme.WARN),
               "low": ("Adjust position", Theme.WARN)}.get(level, ("Starting…", Theme.FAINT))
        self.metric["detect"][0].configure(text=det[0] if snap["state"] != "paused" else "Paused",
                                           fg=det[1] if snap["state"] != "paused" else Theme.INFO)
        if counting:
            count, elapsed = snap["count"], snap["elapsed"]
            self.metric["count"][0].configure(text=str(count))
            self.metric["rate"][0].configure(text=f"{count * 60 / elapsed:.0f}" if elapsed > 3 else "–")
            self.metric["time"][0].configure(text=f"{int(elapsed) // 60}:{int(elapsed) % 60:02d}")
            q = snap["quality"]
            total = sum(q.values())
            self.metric["detect"][1].configure(text=f"{q['accepted_frames'] / total:.0%} tracked"
                                               if total else "")
            cyc = snap["last_cycle"]
            if cyc is not None:
                pct = range_percent(cyc.amplitude, s.calibration)
                if pct is not None:
                    color = Theme.ACCENT if pct >= 85 else Theme.WARN if pct < 50 else Theme.TEXT
                    note = ("full range · well done" if pct >= 85 else
                            "smaller than your range" if pct < 50 else "of your calibrated range")
                    self.metric["range"][0].configure(text=f"{pct:.0f}%", fg=color)
                    self.metric["range"][1].configure(text=note)
                else:
                    self.metric["range"][0].configure(text=f"{cyc.amplitude:.2f}", fg=Theme.TEXT)
                    self.metric["range"][1].configure(text="palm lengths")
            if snap["expected_finger"]:
                self.metric["range"][0].configure(text=snap["expected_finger"].title())
                self.metric["range"][1].configure(text="next finger to touch")
            if count != self.last_count:
                self.last_count = count
                if self.sound_var.get():
                    self.root.bell()
                self.big_count.configure(fg=Theme.TEXT)
                self.root.after(180, lambda: self.big_count.configure(fg=Theme.ACCENT))
            self.big_count.configure(text=str(count))
            self.big_count.place(relx=1.0, x=-10, y=10, anchor="ne")
            self._update_goal(count)
        self._draw_signal(snap)

    def _hint(self, snap):
        hf = snap["hand"]
        if hf is None or hf.points is None:
            return "Keep your selected hand visible. You can pause at any time."
        ex = self._exercise()
        lohi = snap["thresholds"]
        value = snap["signal"][-1][1] if snap["signal"] else None
        if ex == "finger_sequence":
            return f"Next: touch your thumb to your {snap['expected_finger']} finger."
        if value is None or lohi is None:
            return ""
        lo, hi = lohi
        if ex == "finger_tap":
            if value >= hi:
                return "Fingers apart. Now bring your thumb and index finger together."
            if value <= lo:
                return "Fingers together. Open them wide for the next repetition."
            return "Move your thumb and index finger fully apart, then fully together."
        if value >= hi:
            return "Hand open. Close it gently."
        if value <= lo:
            return "Hand closed. Open it comfortably."
        return "Open your hand wide, then close it gently."

    def _draw_signal(self, snap):
        c = self.signal_canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        values = [v for _t, v in snap["signal"]][-300:]
        self.signal_title.configure(text="MOVEMENT SIGNAL · " + (self.session.exercise.signal_label.upper()
                                                                  if self.session else ""))
        real = [v for v in values if v is not None]
        if w < 60 or len(real) < 2:
            c.create_text(w / 2, h / 2, text="The movement signal appears here once your hand is tracked.",
                          fill=Theme.FAINT, font=self._f(10))
            return
        lohi = snap["thresholds"]
        peak = max(max(real), (lohi[1] if lohi else 0) * 1.4, 0.2) * 1.1
        left, right, top, bottom = 8, 70, 6, 6

        def y(v):
            return top + (h - top - bottom) * (1 - min(max(v, 0) / peak, 1))
        if lohi:
            for value, color, label in ((lohi[1], Theme.ACCENT, "open ≥ %.2f" % lohi[1]),
                                        (lohi[0], Theme.WARN, "closed ≤ %.2f" % lohi[0])):
                c.create_line(left, y(value), w - right, y(value), fill=color, dash=(4, 3))
                c.create_text(w - right + 6, y(value), text=label, fill=color, anchor="w", font=self._f(8))
        pts = []
        for i, v in enumerate(values):
            if v is None:
                if len(pts) >= 4:
                    c.create_line(*pts, fill=Theme.INFO, width=2)
                pts = []
                continue
            pts += [left + (w - left - right) * i / 299, y(v)]
        if len(pts) >= 4:
            c.create_line(*pts, fill=Theme.INFO, width=2)
            c.create_oval(pts[-2] - 4, pts[-1] - 4, pts[-2] + 4, pts[-1] + 4, fill=Theme.INFO, outline=Theme.PANEL_2,
                          width=2)

    def _show_frame(self, frame):
        cv2 = self.cv2
        if self.mirror_var.get():
            frame = cv2.flip(frame, 1)
        width, height = max(self.preview.winfo_width(), 320), max(self.preview.winfo_height(), 240)
        src_h, src_w = frame.shape[:2]
        scale = min(width / src_w, height / src_h)
        size = (max(int(src_w * scale), 1), max(int(src_h * scale), 1))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        photo = self.ImageTk.PhotoImage(self.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.preview.configure(image=photo, text="")
        self.preview.image = photo

    def _update_goal(self, count):
        if self.goal <= 0:
            self.goal_bar.configure(value=0)
            self.goal_text.configure(text="")
            return
        self.goal_bar.configure(value=min(100, 100 * count / self.goal))
        self.goal_text.configure(text=f"Goal reached: {count} of {self.goal}. Great work!" if count >= self.goal
                                 else f"{count} of {self.goal} repetitions · {self.goal - count} to go")
        if count >= self.goal and not self.goal_announced:
            self.goal_announced = True
            self._show_overlay(f"Goal reached\n{count} of {self.goal}", "goal", size=32)
            if self.sound_var.get():
                self.root.bell()
            self.root.after(3000, lambda: self._hide_overlay("goal"))

    # ================================================================== system monitor
    def _monitor_loop(self):
        try:
            self._update_monitor()
            self._update_bench_progress()
        finally:
            self.root.after(500, self._monitor_loop)

    def _update_monitor(self):
        T = Theme
        tel = self.telemetry.latest()
        snap = self.session.snapshot(self.last_frame_id) if self.session else {}
        perf, snap_accel = snap.get("perf", {}), snap.get("accel", {})

        def put(key, value, sub="", color=T.TEXT):
            self.kpi[key][0].configure(text=value, fg=color)
            self.kpi[key][1].configure(text=sub)

        fps = perf.get("fps")
        put("fps", _fmt(fps, "{:.1f}"), "target ≥ 25" if fps else "start a practice",
            T.ACCENT if fps and fps >= 25 else T.WARN if fps else T.FAINT)
        put("lat", _fmt(perf.get("tracker_ms"), "{:.1f} ms"), f"p95 {_fmt(perf.get('tracker_p95'), '{:.1f} ms')}")
        put("det", _fmt(perf.get("detect_ms"), "{:.1f} ms"), "when it runs")
        put("lmk", _fmt(perf.get("landmark_ms"), "{:.1f} ms"), f"pre/post {_fmt(perf.get('prepost_ms'), '{:.1f} ms')}")
        put("rate", _fmt(perf.get("detector_rate"), "{:.0%}"), "of frames")
        disp = statistics.fmean(self.display_lat) if self.display_lat else None
        put("disp", _fmt(disp, "{:.0f} ms"), "capture → screen")
        put("cpu", _fmt(tel.get("cpu_pct"), "{:.0f}%"), f"process {_fmt(tel.get('proc_rss_mb'), '{:.0f} MB')}")
        temp = tel.get("soc_temp_c")
        put("temp", _fmt(temp, "{:.1f} °C"), "soft limit 80 °C" if temp else "Pi only",
            T.BAD if temp and temp >= 80 else T.WARN if temp and temp >= 70 else T.TEXT)
        put("clock", _fmt(tel.get("arm_clock_mhz"), "{:.0f} MHz"), "ARM core")
        put("power", _fmt(tel.get("pmic_power_w"), "{:.2f} W"), "Pi 5 PMIC rails" if tel.get("pmic_power_w")
            else "Pi 5 only; use a USB meter")
        accel = snap_accel.get("accel_temp_c")
        put("accel", _fmt(accel, "{:.0f} °C"), "Hailo-8 die" if accel is not None else "no sensor")
        flags = decode_throttled(tel.get("throttled")) if tel.get("throttled") is not None else None
        if flags is None:
            put("thr", "n/a", "Pi only", T.FAINT)
        elif flags["now"]:
            put("thr", "Active", ", ".join(flags["now"]), T.BAD)
        else:
            put("thr", "None", "since boot: " + (", ".join(flags["since_boot"]) or "none"), T.ACCENT)
        self.history["fps"].append(fps)
        self.history["latency"].append(perf.get("tracker_ms"))
        self.history["temp"].append(temp)
        self.history["cpu"].append(tel.get("cpu_pct"))
        self.chart["fps"].draw(list(self.history["fps"]), "{:.1f}", hlines=[(25, Theme.WARN, "25 FPS target")])
        self.chart["latency"].draw(list(self.history["latency"]), "{:.1f}", hlines=[(40, Theme.WARN, "40 ms")])
        self.chart["temp"].draw(list(self.history["temp"]), "{:.1f}", hlines=[(80, Theme.BAD, "80 °C")])
        self.chart["cpu"].draw(list(self.history["cpu"]), "{:.0f}")
        self.monitor_note.configure(text=f"Engine: {self.session.tracker_name}" if self.session
                                    else "System telemetry updates continuously; pipeline metrics need a practice.")

    # ================================================================== benchmarks
    def run_benchmark(self):
        from .bench import BenchConfig, run_benchmark, save
        if self.session is not None:
            messagebox.showinfo("Practice running", "Finish the practice first (the camera is in use).",
                                parent=self.root)
            return
        engine = self._engine(self.bench_engine)
        ok, why = self.engine_status.get(engine, (False, ""))
        if not ok:
            messagebox.showwarning("Engine not available", why, parent=self.root)
            return
        try:
            v = {k: var.get().strip() for k, var in self.bench_vars.items()}
            cfg = BenchConfig(backend=engine, source="synthetic" if engine == "synthetic" else self.bench_source.get(),
                              mode=self.bench_mode.get(), duration_s=float(v["duration"] or 60),
                              truth_count=int(v["truth"]) if v["truth"] else None,
                              wall_watts=float(v["watts"]) if v["watts"] else None,
                              idle_wall_watts=float(v["idle_watts"]) if v["idle_watts"] else None,
                              tracking=self.bench_tracking.get(), idle_s=5.0)
        except ValueError:
            messagebox.showerror("Check the numbers", "Seconds, count and watts must be numbers.", parent=self.root)
            return
        self.bench_stop.clear()
        self.bench_result = None
        self.bench_progress = (0.0, "Starting…")
        self.bench_run.configure(state="disabled")
        self.bench_cancel.configure(state="normal")
        self.start_button.configure(state="disabled")

        def work():
            try:
                result = run_benchmark(cfg, lambda f, m: setattr(self, "bench_progress", (f, m)), self.bench_stop)
                path = save(result)
                self.bench_result = ("ok", result, path)
            except Exception as exc:
                self.bench_result = ("error", f"{type(exc).__name__}: {exc}", None)

        self.bench_thread = threading.Thread(target=work, daemon=True)
        self.bench_thread.start()

    def _update_bench_progress(self):
        if self.bench_thread is None:
            return
        frac, msg = self.bench_progress
        self.bench_bar.configure(value=100 * frac)
        self.bench_status.configure(text=msg, fg=Theme.MUTED)
        if self.bench_thread.is_alive() or self.bench_result is None:
            return
        self.bench_thread = None
        self.bench_run.configure(state="normal")
        self.bench_cancel.configure(state="disabled")
        self.start_button.configure(state="normal")
        kind, payload, path = self.bench_result
        if kind == "ok":
            from .bench import headline
            self.bench_bar.configure(value=100)
            self.bench_status.configure(text=f"Saved {Path(path).name}\n{headline(payload)}", fg=Theme.ACCENT)
            self.refresh_benchmarks()
        else:
            self.bench_status.configure(text=payload, fg=Theme.BAD)

    def _bench_files(self):
        return sorted(glob.glob("data/bench/*.json"))

    def refresh_benchmarks(self):
        from .bench import load_results
        from .report import matrix_rows, select
        results = load_results(self._bench_files())
        for item in self.bench_table.get_children():
            self.bench_table.delete(item)
        for i, r in enumerate(sorted(results, key=lambda r: r["created"], reverse=True)):
            s = r["summary"]
            thr = r["checks"].get("no_throttling")
            self.bench_table.insert("", "end", tags=("odd",) if i % 2 else (), values=(
                r["label"], r["config"]["mode"], r["created"][:16].replace("T", " "), _fmt(s.get("fps")),
                _fmt(s.get("latency_ms_p95")), _fmt(s.get("detector_rate"), "{:.0%}"),
                _fmt(s.get("soc_temp_c_max"), "{:.1f}"), _fmt(s.get("power_w"), "{:.2f}"),
                _fmt(s.get("fps_per_w")), "n/a" if thr is None else ("no" if thr else "YES")))
        for child in self.matrix.winfo_children():
            child.destroy()
        T = Theme
        tk.Label(self.matrix, text="FIVE BENCHMARK CONFIGURATIONS", bg=T.PANEL, fg=T.MUTED,
                 font=self._f(9, True)).grid(row=0, column=0, columnspan=5, sticky="w", pady=(0, 6))
        for i, m in enumerate(matrix_rows(select(results))):
            card = tk.Frame(self.matrix, bg=T.PANEL_2, padx=12, pady=8)
            card.grid(row=1, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            self.matrix.columnconfigure(i, weight=1, uniform="mx")
            tk.Label(card, text=f"{m['board']} · {m['config'].split('-')[1].upper()}", bg=T.PANEL_2, fg=T.TEXT,
                     font=self._f(11, True)).pack(anchor="w")
            if m["measured"]:
                fps = m["fps_live"] or m["fps_offline"]
                tk.Label(card, text=f"{fps:.1f} FPS", bg=T.PANEL_2,
                         fg=T.ACCENT if m["meets_25fps"] else T.WARN, font=self._f(18, True)).pack(anchor="w")
                tk.Label(card, text=f"p95 {_fmt(m['latency_p95_ms'])} ms · {_fmt(m['fps_per_w'])} FPS/W",
                         bg=T.PANEL_2, fg=T.MUTED, font=self._f(9)).pack(anchor="w")
            else:
                tk.Label(card, text="not measured", bg=T.PANEL_2, fg=T.FAINT, font=self._f(14, True)).pack(anchor="w")
                tk.Label(card, text="run on the " + m["board"], bg=T.PANEL_2, fg=T.FAINT,
                         font=self._f(9)).pack(anchor="w")

    def open_report(self):
        from .report import write_report
        files = self._bench_files()
        if not files:
            messagebox.showinfo("No results", "Run a benchmark first.", parent=self.root)
            return
        out = write_report(files)
        webbrowser.open(Path(out["html"]).resolve().as_uri())

    def copy_markdown(self):
        from .bench import load_results
        from .report import markdown_table, select
        text = markdown_table(select(load_results(self._bench_files())))
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.bench_status.configure(text="Markdown table copied to the clipboard.", fg=Theme.ACCENT)

    # ================================================================== evidence captures
    def _tab_name(self) -> str:
        try:
            return ("practice", "progress", "monitor", "bench")[self.tabs.index(self.tabs.select())]
        except tk.TclError:
            return "app"

    def _evidence_info(self, s, engine: str) -> dict:
        """Everything shown on an evidence card: configuration, live performance, telemetry."""
        tel = self.telemetry.latest()
        perf = s.window_stats(10.0) if s is not None else {}
        snap = s.snapshot(self.last_frame_id) if s is not None else {}
        names = {"cpu": "CPU", "edgetpu": "Coral Edge TPU", "hailo": "Hailo-8"}
        placement = getattr(s, "placement", None) if s is not None else None
        if placement:
            where = (f"palm detector on {names.get(placement.get('palm'), '?')} · "
                     f"hand landmarks on {names.get(placement.get('landmark'), '?')}")
        elif engine == "hailo":
            where = "palm detector + hand landmarks on Hailo-8"
        else:
            where = ENGINE_LABELS.get(engine, engine)
        flags = decode_throttled(tel.get("throttled")) if tel.get("throttled") is not None else None
        throttling = "n/a" if flags is None else (", ".join(flags["now"]) if flags["now"] else "none")
        count = snap.get("count", 0) if snap else 0
        elapsed = snap.get("elapsed", 0.0) if snap else 0.0
        return {"config": device.config_label(engine, self.fp), "board": self.fp["board"], "engine": engine,
                "engine_label": ENGINE_LABELS.get(engine, engine), "placement": placement,
                "placement_text": where, "exercise": self._exercise(),
                "exercise_label": self.exercise_var.get(), "hand": self.hand_var.get(), "count": count,
                "elapsed_s": elapsed, "per_minute": count * 60 / elapsed if elapsed > 3 else None,
                "perf": perf, "display_ms": statistics.fmean(self.display_lat) if self.display_lat else None,
                "telemetry": {k: tel.get(k) for k in ("soc_temp_c", "arm_clock_mhz", "cpu_pct", "pmic_power_w",
                                                     "mem_used_mb", "proc_rss_mb", "throttled")},
                "throttling": throttling, "accel_temp_c": (snap.get("accel") or {}).get("accel_temp_c") if snap
                else None, "state": snap.get("state") if snap else "idle",
                "time": time.strftime("%Y-%m-%d %H:%M:%S"), "version": __version__,
                "models": dict(getattr(s, "model_paths", {}) or {}) if s is not None else {}}

    def capture(self, quiet: bool = False):
        """F12 / Capture button: screenshot of this window + the live benchmark numbers, saved together."""
        s = self.session
        engine = s.backend if s is not None else self._engine()
        info = self._evidence_info(s, engine)
        frame = s.snapshot()["frame"] if s is not None else None
        was_busy, self._busy = self._busy, True
        try:
            res = save_capture(self.root, frame, info, self._tab_name(), mirror=self.mirror_var.get(),
                               expect_color=Theme.BG)
        except Exception as exc:
            self._set_status("Could not save the capture.", "warn", f"{type(exc).__name__}: {exc}")
            return None
        finally:
            self._busy = was_busy
        if s is not None:
            self.captures.append(res)
        if not quiet:
            what = ("Screenshot + metrics" if res["method"] else
                    "Evidence card + metrics (window screenshot skipped: the window was covered or grabs are blocked)")
            self.hint_var.set(f"{what} saved to {Path(res['card']).parent}")
            self.root.bell()
        return res

    def _capture_summary(self, win):
        try:
            if not win.winfo_exists():
                return
            engine = getattr(self, "_summary_engine", self._engine())
            info = self._evidence_info(getattr(self, "_summary_session", None), engine)
            save_capture(win, getattr(self, "_summary_frame", None), info, "summary", mirror=self.mirror_var.get(),
                         expect_color=Theme.PANEL)
        except Exception:
            pass

    def open_evidence_folder(self):
        folder = EVIDENCE_DIR.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        webbrowser.open(folder.as_uri())

    def open_bench_folder(self):
        folder = Path("data/bench").resolve()
        folder.mkdir(parents=True, exist_ok=True)
        webbrowser.open(folder.as_uri())

    # ================================================================== progress tab
    def _read_rows(self):
        if not self.log_path.exists():
            return []
        try:
            with self.log_path.open(newline="", encoding="utf-8") as stream:
                return list(csv.DictReader(stream))
        except (OSError, csv.Error):
            return []

    def _filtered_rows(self):
        rows = self._read_rows()
        choice = self.filter_var.get()
        if choice != self.ALL:
            rows = [r for r in rows if r.get("exercise") == self.exercise_ids.get(choice)]
        return rows

    def refresh_history(self):
        rows = self._filtered_rows()
        for item in self.table.get_children():
            self.table.delete(item)
        for i, row in enumerate(reversed(rows[-80:])):
            dur, count = _num(row.get("duration_s")), _num(row.get("count"))
            frames, acc = _num(row.get("frames")), row.get("accepted_frames")
            slowing = row.get("slowing")
            self.table.insert("", "end", tags=("odd",) if i % 2 else (), values=(
                row.get("date", "")[:16].replace("T", "  "),
                LABELS.get(row.get("exercise", ""), row.get("exercise", "")), row.get("hand", "").title(),
                f"{count:.0f}", f"{count * 60 / dur:.0f}" if dur else "–", f"{dur:.0f} s",
                _fmt(_num(row.get("mean_amplitude"), None), "{:.2f}"),
                _fmt(-_num(slowing, None) if slowing not in (None, "") else None, "{:+.0%}"),
                _fmt(_num(acc) / frames if acc not in (None, "") and frames else None, "{:.0%}"),
                row.get("backend", "")))
        st = progress_summary(rows)
        self.stat["sessions"][0].configure(text=str(st["sessions"]))
        self.stat["sessions"][1].configure(text=f"{st['active_days']} active day(s)")
        self.stat["total"][0].configure(text=f"{st['total_reps']:.0f}")
        self.stat["total"][1].configure(text="across all practices")
        self.stat["best"][0].configure(text=f"{st['best_session']:.0f}" if st["best_session"] is not None else "–")
        self.stat["best"][1].configure(text="repetitions in one practice")
        self.stat["rate"][0].configure(text=f"{st['avg_rate']:.0f}" if st["avg_rate"] is not None else "–")
        self.stat["rate"][1].configure(text="average per practice")
        self.stat["week"][0].configure(text=str(st["week_sessions"]))
        detail = f"{st['week_reps']:.0f} reps · {st['week_days']} days"
        self.stat["week"][1].configure(text=detail)
        if st["streak_days"]:
            self.stat["week"][1].configure(text=f"{detail} · {st['streak_days']}-day streak")
        self._draw_trend(rows)
        self._draw_rate_trend(rows)

    def _draw_trend(self, rows=None):
        canvas = self.trend
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 80:
            return
        values = [(row.get("date", ""), _num(row.get("count"))) for row in (rows or [])][-12:]
        if not values:
            canvas.create_text(width / 2, height / 2, fill=Theme.FAINT, font=self._f(11),
                               text="Finish a practice and your progress appears here.")
            return
        left, right, top, bottom = 36, 10, 18, 24
        cw, ch = width - left - right, height - top - bottom
        peak = _nice_max(max(v for _, v in values) * 1.05)
        for step in range(5):
            y = top + ch * (1 - step / 4)
            canvas.create_line(left, y, width - right, y, fill=Theme.LINE)
            canvas.create_text(left - 6, y, text=f"{peak * step / 4:g}", fill=Theme.FAINT, anchor="e",
                               font=self._f(8))
        slot = cw / len(values)
        bar = min(slot * 0.6, 48)
        for i, (date, value) in enumerate(values):
            cx = left + slot * (i + 0.5)
            y = top + ch * (1 - value / peak)
            latest = i == len(values) - 1
            canvas.create_rectangle(cx - bar / 2, y, cx + bar / 2, top + ch,
                                    fill=Theme.ACCENT if latest else Theme.ACCENT_DIM, outline="")
            canvas.create_text(cx, y - 8, text=f"{value:.0f}", fill=Theme.TEXT, font=self._f(9, True))
            canvas.create_text(cx, height - 10, text=date[5:10].replace("-", "/"), fill=Theme.FAINT, font=self._f(8))

    def _draw_rate_trend(self, rows=None):
        vals = [_num(r.get("count")) * 60 / _num(r.get("duration_s")) if _num(r.get("duration_s")) > 0 else None
                for r in (rows or [])][-12:]
        self.rate_chart.draw(vals, "{:.0f}")

    def export_csv(self):
        rows = self._filtered_rows()
        if not rows:
            messagebox.showinfo("Nothing to export", "No practice has been saved yet.", parent=self.root)
            return
        exercise = self.exercise_ids.get(self.filter_var.get())
        initial = f"hand_practice_{exercise}.csv" if exercise else "hand_practice_sessions.csv"
        target = filedialog.asksaveasfilename(parent=self.root, defaultextension=".csv", initialfile=initial,
                                              filetypes=[("CSV", "*.csv")])
        if not target:
            return
        fields = list(SESSION_FIELDS)
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
        with Path(target).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def export_progress(self):
        from .report import progress_html
        rows = self._filtered_rows()
        if not rows:
            messagebox.showinfo("Nothing to export", "No practice has been saved yet.", parent=self.root)
            return
        target = filedialog.asksaveasfilename(parent=self.root, defaultextension=".html",
                                              initialfile="hand_practice_progress.html",
                                              filetypes=[("Web page", "*.html")])
        if target:
            Path(target).write_text(progress_html(rows, LABELS), encoding="utf-8")
            webbrowser.open(Path(target).resolve().as_uri())

    # ================================================================== shutdown
    def close(self):
        if self.session is not None and self.mode == "practice" and self.session.state in ("counting", "paused"):
            if messagebox.askyesno("Save practice?", "Save the current practice before closing?", parent=self.root):
                self.finish()
        if self.session is not None:
            self.session.stop()
        self.bench_stop.set()
        self.telemetry.stop()
        self.root.destroy()


# Kept for backwards compatibility with earlier imports.
HandRehabDashboard = App


def launch(source: str = "0", log_path: str = "sessions/sessions.csv", backend: str = None,
           fullscreen: bool = False) -> None:
    try:  # crisp text on high-DPI Windows displays
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    App(root, source=source, log_path=log_path, backend=backend, fullscreen=fullscreen)
    root.mainloop()
