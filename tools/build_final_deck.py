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
def rewrite(prs, date: str) -> dict:
    s = {}
    s["title"] = prs.slides[0]
    sub = shape_with(s["title"], "Final Project")
    set_paragraphs(sub, [(0, "Final Project: implementation and results of on-device hand-exercise counting "
                             "on Raspberry Pi 4 with CPU and Coral Edge TPU")])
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
        "About 10 seconds. Motivation, what we built and how, the Pi 4 results including what went wrong with the "
        "Coral INT8 model, then limitations and next steps.")

    s["motivation"] = find(prs, "Motivation")
    gap = shape_with(s["motivation"], "The gap we target")
    for p in gap.text_frame.paragraphs:
        for r in p.runs:
            if "hypothesis" in r.text:
                r.text = "We built it and measured it on a Raspberry Pi 4. Not a clinical claim."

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
    set_cell(t, 1, 2, "TFLite + XNNPACK, 4 threads. Running on Pi 4: 20.9 FPS live")
    set_cell(t, 2, 2, "INT8 via onnx2tf, edgetpu_compiler 14.1. Landmarks: 63/63 ops on TPU; "
                      "palm detector crashes the compiler, so it runs on CPU (hybrid)")
    set_cell(t, 3, 2, "Engine implemented (HailoRT, Model Zoo HEFs). Pi 5 measurement next")
    set_paragraphs(shape_with(s["deploy"], "Five benchmark configurations"), [
        (0, "Five benchmark configurations"),
        (1, "Pi 4: CPU and Coral measured (Coral hybrid)"),
        (2, "Pi 5: CPU, Coral, Hailo-8 next, same harness")])

    s["workflow"] = find(prs, "Workflow")
    ars.title_shape(s["workflow"]).text_frame.paragraphs[0].runs[0].text = "Implementation"
    replace_run_text(shape_with(s["workflow"], "Camera, CSI"), "Camera, CSI", "Camera, USB / CSI")
    set_paragraphs(shape_with(s["workflow"], "Tracking shortcut"), [
        (0, "Tracking shortcut"), (1, "Landmark box reused for the next frame"),
        (2, "2.2× FPS on the Pi 4 CPU (11 → 24 FPS)")])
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
        (3, "One healthy volunteer so far; manual counts next")])

    s["limit"] = find(prs, "Limitation")
    ars.title_shape(s["limit"]).text_frame.paragraphs[0].runs[0].text = "Limitations"
    t = table_on(s["limit"], "Limitation")
    rows = [("Not a medical device", "Tested on one healthy team member, not on patients"),
            ("Coral accuracy", "First INT8 landmark model failed in a real room (confidence 0.50); "
                               "recalibrated model in progress"),
            ("Edge TPU compiler", "Palm detector crashes compiler 14.1, so Coral runs hybrid (detector on CPU)"),
            ("Pi 4 thermals", "CPU-only run hit the 80 °C soft limit within 60 s; the Coral run did not"),
            ("Evidence base", "Tap features come from Parkinson's work [7]; stroke camera studies are small, "
                              "20 to 40 patients [5][6][8]")]
    for i, (a, b) in enumerate(rows, start=1):
        set_cell(t, i, 0, a)
        set_cell(t, i, 1, b)
    s["refs"] = find(prs, "References")
    s["refs2"] = find(prs, "References (continued)")
    s["thanks"] = find(prs, "Thank You!")
    return s


def scorecard(prs, num, ref):
    sl = ars.new_slide(prs, "Results vs targets (Pi 4)", (
        "Scorecard against the targets set in the proposal. Coral meets the 25 FPS target at the camera's 30 FPS "
        "ceiling and stays cool; the CPU does not reach 25 FPS live and hit the 80 C soft limit within a minute. "
        "Count accuracy against manual counts and the 10-minute thermal run are not measured yet, and the first "
        "Coral INT8 model is not accurate enough; the recalibrated model is the next step."), num, ref)
    ars.table(sl, 0.75, 1.85, 11.85, [
        ["Target (from the proposal)", "Pi 4 CPU", "Pi 4 Coral (hybrid)", "Status"],
        ["≥ 25 FPS end-to-end", "20.9 FPS", "29.3 FPS (camera max 30)", "Coral met, CPU missed"],
        ["No throttling, 10-minute run", "83.2 °C, soft limit in 60 s", "67.2 °C, none in 60 s",
         "10-minute run next"],
        ["Count error ≤ 1 per 10 s", "manual-count trial next", "manual-count trial next", "Not measured yet"],
        ["INT8 landmark error vs float", "n/a (float model)", "0.45 palm (v1)", "Coral v2 rebuilding"],
        ["On-device privacy", "keypoints only", "keypoints only", "Met: no video stored"],
    ], [3.3, 2.7, 3.0, 2.85], size=15, name="Scorecard table")
    ars.text(sl, 0.75, 4.75, 11.85, 2.0, [
        ars.heading("Takeaway"),
        ars.check("The Coral makes the Pi 4 fast and cool enough for live practice"),
        ars.check("Only once its INT8 model is calibrated on real camera data"),
        ars.check("The Pi 4 CPU alone is too slow and too hot for sustained use")], name="Takeaway")
    return sl


def next_steps(prs, num, ref, deploy_slide):
    sl = ars.new_slide(prs, "Next steps", (
        "Three work items. First, the recalibrated Coral landmark model: 240 crops of real hand images were "
        "captured on the Pi; per-channel and per-tensor builds are compared on held-out crops before re-testing "
        "live. Second, the three Pi 5 configurations with the same harness, including Hailo-8 and 10-minute "
        "thermal runs. Third, accuracy: app counts against manual counts, the public HUBU-FIS finger-tapping "
        "videos, and slow-movement trials."), num, ref)
    cards = [("Coral v2 model", ["240 real hand crops captured", "Per-channel vs per-tensor INT8",
                                 "Held-out check, live retest"]),
             ("Pi 5 configurations", ["CPU, Coral and Hailo-8", "Same harness and clip",
                                      "10-minute thermal runs"]),
             ("Counting accuracy", ["App vs manual counts", "HUBU-FIS tapping videos",
                                    "Slow-movement trials"])]
    # one picture per card: the Coral and the Hailo HAT (photos from the deployment slide) and an evidence card
    pictures = [image_blob(deploy_slide, 0), image_blob(deploy_slide, 1),
                (ars.PICS["card"].read_bytes() if ars.PICS["card"].exists() else None)]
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("deck")
    ap.add_argument("out")
    ap.add_argument("--date", default="2026/12/04")
    a = ap.parse_args()
    prs = Presentation(a.deck)
    results = ars.build(prs, "Evaluation")                      # 5 slides, Pi 4 live demo and results
    num, ref = ars.slide_number_xml(prs), ars.reference_title_xml(prs)
    s = rewrite(prs, a.date)
    card = scorecard(prs, num, ref)
    nxt = next_steps(prs, num, ref, s["deploy"])
    order = [s["title"], s["outline"], s["motivation"], s["built"], s["why"], s["arch"], s["deploy"],
             s["workflow"], s["measure"], *results, card, s["limit"], nxt, s["refs"], s["refs2"], s["thanks"]]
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
