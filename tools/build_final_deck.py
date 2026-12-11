"""Turn the proposal deck into the final implementation deck (20 slides), keeping the group template.

  python tools/build_final_deck.py PROPOSAL.pptx OUT.pptx [--date 2026/12/04]

What it does
  - rewrites the proposal slides in the past tense of what was built and measured (formatting kept: only run
    text changes, paragraphs are cloned from the slide's own paragraphs)
  - keeps one Outlines slide (the repeated section dividers are removed to stay at 20 slides)
  - adds the Pi 4 results slides from tools/add_results_slides.py, a results-vs-targets scorecard and next steps
Numbers come from data/bench (Pi 4 measurements) and data/evidence (in-app captures). The input is not modified.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import io
from datetime import date as local_date
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("add_results_slides", HERE / "add_results_slides.py")
ars = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ars)

DIAMOND_PREFIXES = ("◆", "●")


# --------------------------------------------------------------------------- text editing helpers
def title_of(slide) -> str:
    t = ars.title_shape(slide)
    return t.text_frame.text.strip() if t is not None else ""


def find(prs, title: str):
    return next(s for s in prs.slides if title_of(s) == title)


def shape_with(slide, needle: str):
    for sh in slide.shapes:
        if sh.has_text_frame and needle in sh.text_frame.text:
            return sh
    raise KeyError(f"no shape containing {needle!r} on slide {title_of(slide)!r}")


def table_on(slide, header_needle: str):
    for sh in slide.shapes:
        if sh.has_table and header_needle in sh.table.cell(0, 0).text:
            return sh.table
    raise KeyError(header_needle)


def _set_para_text(p, text: str) -> None:
    """Replace a paragraph's label, keeping a leading '◆'/'●' run and the label run's formatting."""
    runs = p.runs
    if not runs:
        r = p.add_run()
        r.text = text
        return
    keep_prefix = len(runs) > 1 and runs[0].text.strip() in DIAMOND_PREFIXES
    label = runs[-1] if keep_prefix else runs[0]
    for r in runs:
        if r is not label and not (keep_prefix and r is runs[0]):
            r._r.getparent().remove(r._r)
    import re
    inline = None if keep_prefix else re.match(r"^\s*([◆●]\s*)", label.text)
    label.text = (inline.group(1) + text) if inline else text      # keep "●   " typed inside the same run


def set_paragraphs(shape, items) -> None:
    """items: list of (source_paragraph_index, text). Each new paragraph is a clone of the source paragraph
    (so headings stay headings and bullets stay bullets), then its label is replaced."""
    tf = shape.text_frame
    originals = [copy.deepcopy(p._p) for p in tf.paragraphs]
    body = tf._txBody
    for p in list(tf.paragraphs):
        body.remove(p._p)
    from pptx.text.text import _Paragraph
    for src, text in items:
        el = copy.deepcopy(originals[src])
        body.append(el)
        _set_para_text(_Paragraph(el, tf), text)


def set_cell(table, r, c, text: str) -> None:
    cell = table.cell(r, c)
    paras = cell.text_frame.paragraphs
    for extra in paras[1:]:
        extra._p.getparent().remove(extra._p)
    _set_para_text(paras[0], text)


def replace_run_text(shape, old: str, new: str) -> None:
    for p in shape.text_frame.paragraphs:
        for r in p.runs:
            if old in r.text:
                r.text = r.text.replace(old, new)
                return
    raise KeyError(old)


def delete_slide(prs, slide) -> None:
    sld_ids = prs.slides._sldIdLst
    for e in list(sld_ids):
        if prs.part.related_part(e.rId) is slide.part:
            prs.part.drop_rel(e.rId)
            sld_ids.remove(e)
            return


def reorder(prs, slides) -> None:
    sld_ids = prs.slides._sldIdLst
    by_part = {prs.part.related_part(e.rId): e for e in sld_ids}
    for e in list(sld_ids):
        sld_ids.remove(e)
    for s in slides:
        sld_ids.append(by_part[s.part])


def image_blob(slide, index: int = 0):
    pics = [sh for sh in slide.shapes if sh.shape_type == 13]
    return pics[index].image.blob if len(pics) > index else None


# --------------------------------------------------------------------------- rewrite
def rewrite(prs, date: str, cpu) -> dict:
    s = {}
    s["title"] = prs.slides[0]
    sub = shape_with(s["title"], "Final Project")
    set_paragraphs(sub, [(0, "Final Project: implementation and results of on-device hand-exercise counting "
                             "on Raspberry Pi 4 and Pi 5 with CPU, Coral Edge TPU and Hailo-8")])
    for layout in prs.slide_layouts:
        for sh in layout.shapes:
            if sh.has_text_frame and sh.text_frame.text.startswith("Date:"):
                replace_run_text(sh, sh.text_frame.text, f"Date: {date}")

    outline = next(sl for sl in prs.slides if title_of(sl) == "Outlines")
    s["outline"] = outline
    _tf, paras = ars._outline_items(outline)
    box = next(sh for sh in outline.shapes if sh.has_text_frame and "●" in sh.text_frame.text)
    labels = ["Motivation", "What we built", "Architecture", "Implementation", "Results",
              "Limitations and next steps", "References"]
    inactive = next(i for i, p in enumerate(box.text_frame.paragraphs)
                    if "●" in ars._para_text(p) and not any(r.font.bold for r in p.runs) and i > 0)
    set_paragraphs(box, [(inactive, lbl) for lbl in labels])
    outline.notes_slide.notes_text_frame.text = (
        "About 10 seconds. Motivation, what we built and how, the measured results on Raspberry Pi 4 and Pi 5, "
        "including what went wrong with the first Coral INT8 model, then limitations and next steps.")

    s["motivation"] = find(prs, "Motivation")
    gap = shape_with(s["motivation"], "The gap we target")
    for p in gap.text_frame.paragraphs:
        for r in p.runs:
            if "hypothesis" in r.text:
                r.text = "We built it and measured it on Raspberry Pi 4 and Pi 5. Not a clinical claim."

    s["built"] = find(prs, "Objective")
    ars.title_shape(s["built"]).text_frame.paragraphs[0].runs[0].text = "What we built"
    set_paragraphs(shape_with(s["built"], "Hand-exercise counter"), [
        (0, "A working hand-exercise tracker on the Pi"),
        (1, "Counts finger taps, open/close cycles and finger sequences"),
        (2, "Live feedback, personal calibration and a session log, on-device")])
    t = table_on(s["built"], "Exercise")
    set_cell(t, 0, 1, "What the app measures")
    set_cell(t, 4, 1, "Hand, date, trend, CSV / HTML export, F12 evidence")
    replace_run_text(shape_with(s["built"], "camera module"), "Raspberry Pi camera module (CSI), 640×480 input",
                     "Pi camera module or USB webcam (Logitech C310 used), 640×480")

    s["why"] = find(prs, "Why AI, and why this model?")

    s["arch"] = find(prs, "Architecture")
    cap = shape_with(s["arch"], "Two-model hand pipeline")
    set_paragraphs(cap, [(0, "Two-model pipeline as in MediaPipe Hands [9], re-implemented in our own code "
                             "(anchors, weighted NMS, rotated ROI, tracking). Matches MediaPipe to 1.1 % of palm length.")])

    s["deploy"] = find(prs, "Deployment back-ends")
    t = table_on(s["deploy"], "Back-end")
    set_cell(t, 0, 2, "What we did")
    clip = ars.clip_benchmarks()
    f = lambda k: f"{clip[k]['fps']:.0f}" if k in clip else "n/a"
    set_cell(t, 1, 2, f"TFLite + XNNPACK, 4 threads. Clip: Pi 4 {f('pi4-cpu')} FPS, Pi 5 {f('pi5-cpu')} FPS")
    set_cell(t, 2, 2, f"INT8 + edgetpu_compiler 14.1: landmarks 63/63 ops on TPU, palm detector on CPU "
                      f"(compiler crash). Pi 5: {f('pi5-coral')} FPS")
    set_cell(t, 3, 2, f"Model Zoo hand_landmark_lite HEF; palm detector on CPU (no palm HEF in the Zoo). "
                      f"Pi 5: {f('pi5-hailo')} FPS")
    set_paragraphs(shape_with(s["deploy"], "Five benchmark configurations"), [
        (0, "Five benchmark configurations, all measured"),
        (1, "Pi 4: CPU, Coral (Coral hybrid, live run)"),
        (2, "Pi 5: CPU, Coral, Hailo-8 (recorded clip)")])

    s["workflow"] = find(prs, "Workflow")
    ars.title_shape(s["workflow"]).text_frame.paragraphs[0].runs[0].text = "Implementation"
    replace_run_text(shape_with(s["workflow"], "Camera, CSI"), "Camera, CSI", "Camera, USB / CSI")
    def _fps(label):
        import glob, json as _j
        for path in sorted(glob.glob(str(ars.BENCH / f"{label}_offline_*.json")), reverse=True):
            sm = _j.load(open(path, encoding="utf-8")).get("summary", {})
            if isinstance(sm.get("fps"), (int, float)):
                return sm["fps"]
    gains = []
    for tag, label in (("Pi 4", "pi4-cpu"), ("Pi 5", "pi5-cpu")):
        on, off = _fps(label), _fps(label + "-notrack")
        if on and off:
            gains.append(f"{on / off:.1f}× on {tag}")
    set_paragraphs(shape_with(s["workflow"], "Tracking shortcut"), [
        (0, "Tracking shortcut"), (1, "Landmark box reused for the next frame"),
        (2, "FPS gain: " + ", ".join(gains) + " (CPU)")])
    set_paragraphs(shape_with(s["workflow"], "Hand-size scaling"), [
        (0, "Fits the patient"), (1, "Distances divided by palm length"),
        (2, "Personal range calibration sets the thresholds")])
    set_paragraphs(shape_with(s["workflow"], "Clean counts"), [
        (0, "Clean counts"), (1, "One Euro smoothing + hysteresis"),
        (2, "Exact counts for 1–5 Hz taps in tests")])

    s["measure"] = find(prs, "Evaluation")
    ars.title_shape(s["measure"]).text_frame.paragraphs[0].runs[0].text = "How we measured"
    set_paragraphs(shape_with(s["measure"], "Baselines"), [
        (0, "Benchmark harness"), (1, "Offline clip, live camera and in-app runs"),
        (2, "Per-frame timings, telemetry, device and model hashes")])
    set_paragraphs(shape_with(s["measure"], "Protocol"), [
        (0, "Protocol"), (1, "Same camera, scene and settings on every board"),
        (2, "vcgencmd for heat and throttling; PMIC or USB meter for power"),
        (3, "One healthy volunteer; one manual-count trial per Pi 5 engine")])

    s["limit"] = find(prs, "Limitation")
    ars.title_shape(s["limit"]).text_frame.paragraphs[0].runs[0].text = "Limitations"
    t = table_on(s["limit"], "Limitation")
    rows = [("Not a medical device", "Tested on one healthy team member, not on patients"),
            ("Coral accuracy", "First INT8 landmark model failed on the Pi 4 in a real room (confidence 0.50); "
                               "on the Pi 5 it counted 25 of 25 taps in one trial"),
            ("Edge TPU compiler", "Palm detector crashes compiler 14.1, so Coral runs hybrid (detector on CPU)"),
            ("Heat", "10-min runs: both CPUs throttled (Pi 4 84 °C; Pi 5 91 °C, 76 → 62 FPS); Coral did not "
                     "(67 / 75 °C); Hailo flagged it at 86 °C but held 247 FPS"),
            ("Evidence base", "Tap features come from Parkinson's work [7]; stroke camera studies are small, "
                              "20 to 40 patients [5][6][8]")]
    for i, (a, b) in enumerate(rows, start=1):
        set_cell(t, i, 0, a)
        set_cell(t, i, 1, b)
    s["refs"] = find(prs, "References")
    s["refs2"] = find(prs, "References (continued)")
    s["thanks"] = find(prs, "Thank You!")
    return s


def scorecard(prs, num, ref, cpu, coral):
    sl = ars.new_slide(prs, "Results vs targets", (
        "Count accuracy: on the Pi 5 one finger-tapping trial of 25 taps was run on each engine on 11 December, "
        "counted by the person doing it; the app counted 25 on CPU, Coral and Hailo-8. That is one person and one "
        "trial per engine, so it is an early check, not a validation. The Pi 4 trials were not manually counted. "
        "Ten-minute runs on the Pi 5, recorded clip, camera off, 11 December: CPU peaked at 91 C and slowed from 76 "
        "to 62 frames per second; Hailo peaked at 86 C with throttle flags but held about 248; Coral peaked at 75 C "
        "with no throttling at 127. On the Pi 4, the CPU peaked at 84 C with the soft temperature limit, going from 24 to 22 frames per second; Coral peaked at 67 C with no throttling and held 77. "
        "Scorecard against the targets set in the proposal, for all five configurations. FPS is the 60-second "
        "recorded-clip run, except Pi 4 Coral, which is the live webcam run. All five reach 25 FPS. Heat: the Pi 5 "
        "CPU and Coral runs reached about 87 C and set the throttle flags; the Hailo run did not. The Hailo landmark error is "
        "7 percent of palm length on 40 clip frames, and the Pi 5 Coral error is 4 percent on 150 clip frames; the Pi 4 Coral v1 error is from the original room tests."), num, ref)
    clip = ars.clip_benchmarks()
    runs = [clip.get("pi4-cpu"), coral, clip.get("pi5-cpu"), clip.get("pi5-coral"), clip.get("pi5-hailo")]
    labels = ["pi4-cpu", "pi4-coral", "pi5-cpu", "pi5-coral", "pi5-hailo"]

    def fps(m):
        return f"{m['fps']:.0f}" + (" ✓" if m["fps"] >= 25 else " ✗") if m else "n/a"

    def heat(m):
        if not m:
            return "n/a"
        return f"{m['soc_temp_c_max']:.0f} °C" + (" ✗" if m.get("throttle_events") else " ✓")

    def live(label):
        d = ars.pi5_demo(label)
        return f"{d['count']} reps, {d['fps']:.0f} FPS" if d and d.get("count") else "n/a"
    ars.table(sl, 0.75, 1.85, 11.85, [
        ["Target", "Pi 4 CPU", "Pi 4 Coral", "Pi 5 CPU", "Pi 5 Coral", "Pi 5 Hailo"],
        ["≥ 25 FPS end-to-end", *(fps(m) for m in runs)],
        ["No throttling (short run)", *(heat(m) for m in runs)],
        ["No throttling, 10 minutes", "84 °C ✗", "67 °C ✓", "91 °C ✗", "75 °C ✓", "86 °C ✗"],
        ["Best live practice (app)", *(live(l) for l in labels)],
        ["Count error ≤ 1 per 10 s", "not measured", "not measured", *(["25 of 25 ✓"] * 3)],
        ["Landmark error vs float", "n/a", "0.45 palm (v1)", "n/a", "0.04 palm (clip)", "0.07 palm"],
    ], [2.85, 1.8, 1.8, 1.8, 1.8, 1.8], size=13, name="Scorecard table")
    ars.text(sl, 0.75, 4.95, 11.85, 1.9, [
        ars.heading("Pending validation"),
        ars.check("More counting trials, including the Pi 4 and more people"),
        ars.check("Coral landmark model recalibrated on real camera crops")], name="Takeaway")
    return sl


def next_steps(prs, num, ref, deploy_slide):
    sl = ars.new_slide(prs, "Next steps", (
        "Three work items. First, the recalibrated Coral landmark model: 240 crops of real hand images were "
        "captured on the Pi; per-channel and per-tensor builds are compared on held-out crops before re-testing "
        "live. Second, accuracy: app counts against manual counts, the public HUBU-FIS finger-tapping videos, and "
        "slow-movement trials. Third, heat and power: the Pi 5 reached about 87 C without a visible fan, so we "
        "add cooling, repeat the 10-minute tests and measure whole-system power with a USB meter."), num, ref)
    cards = [("Coral v2 model", ["240 real hand crops captured", "Per-channel vs per-tensor INT8",
                                 "Held-out check, live retest"]),
             ("Counting accuracy", ["App vs manual counts", "HUBU-FIS tapping videos",
                                    "Slow-movement trials"]),
             ("Heat and power", ["Fan or heatsink on the Pi 5", "Repeat the 10-minute runs",
                                 "Inline USB power meter"])]
    # one picture per card: the Coral and the Hailo HAT (photos from the deployment slide) and an evidence card
    pictures = [image_blob(deploy_slide, 0),
                (ars.PICS["card"].read_bytes() if ars.PICS["card"].exists() else None),
                image_blob(deploy_slide, 1)]
    for i, (head, items) in enumerate(cards):
        x = 0.75 + i * 4.05
        box = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.85), Inches(3.75),
                                  Inches(4.95))
        box.name = f"Card {head}"
        box.adjustments[0] = 0.05
        box.fill.solid()
        box.fill.fore_color.rgb = ars.ROW
        box.line.fill.background()
        box.shadow.inherit = False
        ars.text(sl, x + 0.2, 2.0, 3.35, 2.2, [ars.heading(head)] + [ars.check(t, 17) for t in items],
                 name=f"Card text {head}")
        if pictures[i]:
            pic = sl.shapes.add_picture(io.BytesIO(pictures[i]), Inches(x + 0.25), Inches(4.35), width=Inches(3.25))
            if pic.height > Inches(2.25):                     # keep it inside the card
                ratio = Inches(2.25) / pic.height
                pic.height, pic.width = Inches(2.25), int(pic.width * ratio)
                pic.left = Inches(x) + (Inches(3.75) - pic.width) // 2
            pic.name = f"Card picture {head}"
    return sl


GIFS = (("finger_tap", "Finger tapping", "Thumb and index: apart, then together"),
        ("open_close", "Open and close", "Open the hand wide, then a gentle fist"),
        ("finger_sequence", "Finger sequence", "Thumb to each fingertip, in order"))


def small_gif(path: Path, width: int = 340, step: int = 2) -> io.BytesIO:
    """Downscaled copy of an animated GIF so the deck stays small."""
    from PIL import Image
    src = Image.open(path)
    frames = []
    for i in range(0, src.n_frames, step):
        src.seek(i)
        f = src.convert("RGB")
        f = f.resize((width, round(f.height * width / f.width)))
        frames.append(f.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    k = len(frames) * 3 // 5          # loop starts mid-recording, so the still frame shows good tracking
    frames = frames[k:] + frames[:k]
    out = io.BytesIO()
    frames[0].save(out, format="GIF", save_all=True, append_images=frames[1:],
                   duration=src.info.get("duration", 100) * step, loop=0, optimize=True)
    out.seek(0)
    return out


def exercise_gifs(prs, num, ref):
    """One slide with the three exercise GIFs side by side; None if they have not been recorded."""
    paths = [ars.ROOT / "data/gifs" / f"{name}.gif" for name, _t, _d in GIFS]
    if not all(p.is_file() for p in paths):
        return None
    sl = ars.new_slide(prs, "The three exercises in action", (
        "Recorded on a laptop webcam with the same two-stage pipeline the Pi runs. The skeleton is the 21 tracked "
        "keypoints and the banner is the live repetition count. The animations play in slideshow mode. Left: finger "
        "tapping. Middle: opening and closing the hand. Right: touching the thumb to each fingertip in turn."),
        num, ref)
    for i, (path, (_name, title, detail)) in enumerate(zip(paths, GIFS)):
        x = 0.75 + i * 4.02
        pic = sl.shapes.add_picture(small_gif(path), Inches(x), Inches(2.0), width=Inches(3.8))
        pic.name = f"GIF {title}"
        ars.caption(sl, x, 5.1, 3.8, title, detail, f"Caption GIF {title}")
    ars.text(sl, 0.75, 6.25, 11.0, 0.4, [[("Recorded on a laptop with the same pipeline; no video is stored by the app.",
                                          {"size": 13, "color": ars.MUTED})]], name="GIF note")
    return sl


def merge_references(refs, refs2, size: float = 12) -> None:
    """Move every reference onto one slide (keeping hyperlinks) at a smaller size."""
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    from pptx.oxml.ns import qn

    def body(slide):
        return next(sh for sh in slide.shapes if sh.has_text_frame and "[" in sh.text_frame.text)
    target, source = body(refs), body(refs2)
    for para in source.text_frame.paragraphs:
        el = copy.deepcopy(para._p)
        for link in el.iter(qn("a:hlinkClick")):
            rid = link.get(qn("r:id"))
            if rid:
                link.set(qn("r:id"), refs.part.relate_to(refs2.part.rels[rid].target_ref, RT.HYPERLINK,
                                                         is_external=True))
        target.text_frame._txBody.append(el)
    for para in target.text_frame.paragraphs:
        para.space_before, para.space_after = Pt(0), Pt(3)
        for r in para.runs:
            r.font.size = Pt(size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("deck")
    ap.add_argument("out")
    ap.add_argument("--date", default=local_date.today().strftime("%Y/%m/%d"))
    a = ap.parse_args()
    prs = Presentation(a.deck)
    benchmarks = ars.live_benchmarks()
    results = ars.build(prs, "Evaluation", benchmarks=benchmarks)
    num, ref = ars.slide_number_xml(prs), ars.reference_title_xml(prs)
    s = rewrite(prs, a.date, benchmarks[0])
    card = scorecard(prs, num, ref, *benchmarks)
    nxt = next_steps(prs, num, ref, s["deploy"])
    gifs = exercise_gifs(prs, num, ref)
    tail = [s["refs"], s["refs2"]]
    if gifs is not None:                      # one references slide makes room, so the deck stays at 20
        merge_references(s["refs"], s["refs2"])
        tail = [s["refs"]]
    order = [s["title"], s["outline"], s["motivation"], s["built"], *([gifs] if gifs is not None else []),
             s["why"], s["arch"], s["deploy"], s["workflow"], s["measure"], *results, card, s["limit"], nxt,
             *tail, s["thanks"]]
    keep = {sl.part for sl in order}
    for sl in list(prs.slides):
        if sl.part not in keep:
            delete_slide(prs, sl)                                # the repeated Outlines dividers
    reorder(prs, order)
    prs.save(a.out)
    ars.fix_content_types(a.out)
    print(f"{len(prs.slides)} slides -> {a.out}")


if __name__ == "__main__":
    main()
