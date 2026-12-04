"""Insert the Raspberry Pi 4 results slides into the group deck (same template: CONTENT layout, blue bar, logo).

  python tools/add_results_slides.py IN.pptx OUT.pptx [--after "Evaluation"]

Pictures come from data/evidence (window screenshots and evidence cards captured in the app with F12) and the
numbers from data/bench (measured on the Pi 4). The input deck is never modified.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

EV = Path("data/evidence")
HEADER, ROW, ROW_ALT = RGBColor(0xA6, 0xCE, 0xFA), RGBColor(0xEA, 0xF3, 0xFD), RGBColor(0xFF, 0xFF, 0xFF)
INK, MUTED, BORDER = RGBColor(0x3F, 0x3F, 0x3F), RGBColor(0x6B, 0x6B, 0x6B), RGBColor(0xBF, 0xBF, 0xBF)
DIAMOND, GOOD, BAD = RGBColor(0x9D, 0xC3, 0xF2), RGBColor(0x2E, 0x7D, 0x32), RGBColor(0xC6, 0x28, 0x28)
CPU_C, CORAL_C = RGBColor(0x8E, 0x9A, 0xAF), RGBColor(0x2E, 0x75, 0xB6)
BODY_FONT = "Calibri"      # the group template sets Calibri explicitly on body text

PICS = {
    "cpu_open": EV / "pi4-cpu/20261204_113930_practice_window.png",
    "cpu_fist": EV / "pi4-cpu/20261204_113934_practice_window.png",
    "coral_open": EV / "pi4-coral/20261204_113858_practice_window.png",
    "coral_fail": EV / "pi4-coral/20261204_113757_practice_window.png",
    "sum_cpu": EV / "pi4-cpu/20261204_113940_summary_window.png",
    "sum_coral": EV / "pi4-coral/20261204_113907_summary_window.png",
    "progress": EV / "pi4-cpu/20261204_113952_progress_window.png",
    "card": EV / "pi4-cpu/20261204_113930_practice_card.png",
    "card_fail": Path("build/slides_assets/pi4-coral_failure_card.png"),
}


# --------------------------------------------------------------------------- helpers
def content_layout(prs):
    for layout in prs.slide_layouts:
        if layout.name.upper() == "CONTENT":
            return layout
    return prs.slides[1].slide_layout


def title_shape(slide):
    for shape in slide.placeholders:
        if "TITLE" in str(shape.placeholder_format.type):
            return shape
    return None


def reference_title_xml(prs):
    """Title shape of an existing content slide (layout CONTENT), cloned so new titles match exactly."""
    for slide in prs.slides:
        if slide.slide_layout.name.upper() == "CONTENT":
            shape = title_shape(slide)
            if shape is not None and shape.text_frame.text.strip():
                return shape._element
    return None


def slide_number_xml(prs):
    """The page-number shape of a content slide: found by its slide-number field, whatever its name
    (Google Slides exports call it 'Google Shape;41;p2')."""
    from pptx.oxml.ns import qn
    for slide in prs.slides:
        if slide.slide_layout.name.upper() != "CONTENT":
            continue
        for shape in slide.shapes:
            for fld in shape._element.iter(qn("a:fld")):
                if fld.get("type") == "slidenum":
                    return shape._element
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.is_placeholder and "Slide Number" in shape.name:
                return shape._element
    return None


def new_slide(prs, title: str, notes: str, number_xml, title_xml=None):
    slide = prs.slides.add_slide(content_layout(prs))
    placeholder = title_shape(slide)
    if title_xml is not None and placeholder is not None:
        clone = copy.deepcopy(title_xml)                       # same position, size and run formatting
        placeholder._element.addprevious(clone)
        placeholder._element.getparent().remove(placeholder._element)
        placeholder = title_shape(slide)
        paras = placeholder.text_frame.paragraphs
        for extra in paras[1:]:
            extra._p.getparent().remove(extra._p)
        runs = paras[0].runs
        for extra in runs[1:]:
            extra._r.getparent().remove(extra._r)
        runs[0].text = title
    elif placeholder is not None:
        placeholder.text_frame.text = title
    if number_xml is not None:
        slide.shapes._spTree.append(copy.deepcopy(number_xml))
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def picture(slide, key, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(str(PICS[key]), Inches(x), Inches(y),
                                   Inches(w) if w else None, Inches(h) if h else None)
    pic.line.color.rgb, pic.line.width = BORDER, Pt(0.75)
    pic.name = name or key
    return pic


def text(slide, x, y, w, h, paragraphs, size=16, name="Text", anchor=MSO_ANCHOR.TOP):
    """paragraphs: list of lists of (text, {bold, color, size}) runs, or plain strings."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = name
    tf = box.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = Inches(0.04)
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        runs = [(para, {})] if isinstance(para, str) else para
        for txt, opt in runs:
            r = p.add_run()
            r.text = txt
            r.font.name = BODY_FONT
            r.font.size = Pt(opt.get("size", size))
            r.font.bold = opt.get("bold", False)
            r.font.color.rgb = opt.get("color", INK)
    return box


def heading(label):
    return [("◆  ", {"color": DIAMOND, "size": 20}), (label, {"bold": True, "size": 20})]


def check(label, size=16):
    return [("✓  ", {"color": INK, "size": size}), (label, {"size": size})]


def table(slide, x, y, w, rows, col_w, size=14, name="Table", highlight_col=None):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                   Inches(0.4 * len(rows)))
    shape.name = name
    t = shape.table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(0.4)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = HEADER if i == 0 else ROW
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.text = ""
            r = tf.paragraphs[0].add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            r.font.bold = i == 0 or j == 0 or (highlight_col is not None and j == highlight_col and i > 0)
            r.font.color.rgb = INK
    return shape


def stat(slide, x, y, w, h, value, label, color=CORAL_C, name="Stat"):
    from pptx.enum.shapes import MSO_SHAPE
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = name
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = ROW
    box.line.fill.background()
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.15)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = value
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(30), True, color, BODY_FONT
    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = label
    r2.font.size, r2.font.color.rgb, r2.font.name = Pt(14), INK, BODY_FONT
    return box


def caption(slide, x, y, w, title, detail, name):
    return text(slide, x, y, w, 0.75, [[(title, {"bold": True, "size": 15})], [(detail, {"size": 13, "color": MUTED})]],
                name=name)


# --------------------------------------------------------------------------- outline section
def _para_text(p) -> str:
    return "".join(r.text for r in p.runs)


def _outline_items(slide):
    """(text_frame, paragraphs) of the bullet list on an 'Outlines' slide (the non-title text box)."""
    for shape in slide.shapes:
        if shape.has_text_frame and shape is not title_shape(slide):
            paras = [p for p in shape.text_frame.paragraphs if "●" in _para_text(p)]
            if paras:
                return shape.text_frame, paras
    return None, []


def _set_item_text(p_elem, label: str) -> None:
    """Keep the bullet run, replace the label (last run) of an outline paragraph element."""
    from pptx.oxml.ns import qn
    runs = p_elem.findall(qn("a:r"))
    if len(runs) == 1:
        runs[0].find(qn("a:t")).text = "●   " + label
    else:
        runs[-1].find(qn("a:t")).text = label


def add_outline_section(prs, after_item: str, new_item: str, number_xml):
    """Add `new_item` after `after_item` in every 'Outlines' list, and return a new 'Outlines' divider slide
    with `new_item` highlighted (cloned from an existing divider so it looks identical)."""
    outlines = [s for s in prs.slides if (title_shape(s) is not None and
                                          title_shape(s).text_frame.text.strip().lower() == "outlines")]
    if not outlines:
        return None
    for slide in outlines:
        _tf, paras = _outline_items(slide)
        if any(new_item.lower() in _para_text(p).lower() for p in paras):
            continue
        anchor = next((p for p in paras if after_item.lower() in _para_text(p).lower()), None)
        # template item: an inactive one that is not first in the list (the first has no space before it)
        inactive = next((p for p in paras[1:] if not any(r.font.bold for r in p.runs)), None)
        if anchor is None or inactive is None:
            continue
        item = copy.deepcopy(inactive._p)
        _set_item_text(item, new_item)
        anchor._p.addnext(item)
    # divider: clone the shapes of an Outlines slide onto a new slide, then move the highlight
    source = outlines[-1]
    divider = prs.slides.add_slide(source.slide_layout)
    for ph in list(divider.placeholders):
        ph._element.getparent().remove(ph._element)
    for shape in source.shapes:
        divider.shapes._spTree.append(copy.deepcopy(shape._element))
    _tf, paras = _outline_items(divider)
    active = next((p for p in paras if any(r.font.bold for r in p.runs)), None)
    target = next((p for p in paras if new_item.lower() in _para_text(p).lower()), None)
    inactive = next((p for p in paras[1:] if not any(r.font.bold for r in p.runs) and p is not target), None)
    if active is not None and target is not None and inactive is not None:
        old_label = _para_text(active).replace("●", "").strip()
        new_active = copy.deepcopy(active._p)
        _set_item_text(new_active, new_item)
        target._p.addprevious(new_active)
        target._p.getparent().remove(target._p)
        demoted = copy.deepcopy(inactive._p)
        _set_item_text(demoted, old_label)
        active._p.addprevious(demoted)
        active._p.getparent().remove(active._p)
    return divider


def move_after(prs, slides, title_text: str):
    """Move the new slides to sit right after the first slide whose title contains `title_text`."""
    sld_ids = prs.slides._sldIdLst
    ids = list(sld_ids)
    new_ids = [e for e in ids if any(prs.part.related_part(e.rId) is s.part for s in slides)]
    for e in new_ids:
        sld_ids.remove(e)
    target = None
    for e in list(sld_ids):
        t = title_shape(prs.part.related_part(e.rId).slide)
        text_ = (t.text_frame.text or "").strip().lower() if t is not None else ""
        if text_ == title_text.lower():                    # exact title first ...
            target = e
            break
        if target is None and title_text.lower() in text_:  # ... else the first partial match
            target = e
    if target is None:
        raise SystemExit(f"no slide title contains {title_text!r}; pass --after with part of a title")
    pos = list(sld_ids).index(target) + 1
    for k, e in enumerate(new_ids):
        sld_ids.insert(pos + k, e)
    return pos


# --------------------------------------------------------------------------- slides
def build(prs, after: str, section: str = None):
    num = slide_number_xml(prs)
    ref = reference_title_xml(prs)
    added = []
    if section:
        divider = add_outline_section(prs, after, section, num)
        if divider is not None:
            added.append(divider)

    # 1. CPU live demo
    s = new_slide(prs, "Live demo on Raspberry Pi 4: CPU", (
        "Live practice with the USB webcam on the Pi 4, CPU only (TFLite + XNNPACK, 4 threads). Left: hand open; "
        "right: closed fist. The skeleton is our own two-stage pipeline; the label in the corner names the "
        "configuration and the live numbers. The movement graph shows clean open/close cycles crossing both "
        "thresholds; repetitions count correctly. The CPU only reaches about 15 FPS here because the app's own "
        "drawing shares the four cores, and it runs at 77-79 C."), num, ref)
    picture(s, "cpu_open", 0.75, 1.85, w=5.75)
    picture(s, "cpu_fist", 6.85, 1.85, w=5.75)
    caption(s, 0.75, 5.72, 5.75, "Hand open: tracked, 5 repetitions in 15 s",
            "15 FPS · 62 ms per frame · detector idle (tracking) · 78 °C", "Caption CPU open")
    caption(s, 6.85, 5.72, 5.75, "Fist: open/close cycles cross both thresholds",
            "15 FPS · 64 ms per frame · 100 % of frames tracked · 77 °C", "Caption CPU fist")
    added.append(s)

    # 2. Coral live demo
    s = new_slide(prs, "Live demo on Raspberry Pi 4: Coral Edge TPU", (
        "Same app, same person, Coral USB accelerator. Hybrid placement: the hand-landmark model runs on the Edge "
        "TPU (all 63 operations mapped); the palm detector stays on the CPU because the Edge TPU compiler 14.1 "
        "crashes on it. Left: when it works it is fast, about 29 FPS and 13-21 ms per frame, 71 C. Right: the "
        "failure mode we found. The INT8 landmark model returns a confidence of exactly 0.50 with landmarks in "
        "the wrong place: one phantom point, no hand, noisy signal, yet 'tracked'. Next slides: numbers and fix."), num, ref)
    picture(s, "coral_open", 0.75, 1.85, w=5.75)
    picture(s, "coral_fail", 6.85, 1.85, w=5.75)
    caption(s, 0.75, 5.72, 5.75, "Working: landmarks on the Edge TPU",
            "29 FPS · 21 ms per frame · 71 °C · detector on CPU only when the hand is lost", "Caption Coral ok")
    text(s, 6.85, 5.72, 5.75, 0.75, [[("Failure: INT8 model sees a hand that is not there", {"bold": True, "size": 15,
                                                                                           "color": BAD})],
                                      [("confidence 0.50, one phantom point, noisy signal, 0 repetitions",
                                        {"size": 13, "color": MUTED})]], name="Caption Coral failure")
    added.append(s)

    # 3. Measured results
    s = new_slide(prs, "Pi 4 results: CPU vs Coral (measured)", (
        "All numbers measured on the Pi 4 with the live webcam, 60-second runs, same scene. Coral reaches the "
        "camera's 30 FPS ceiling with 14 ms tracker latency because the landmark model takes 9.8 ms on the Edge "
        "TPU instead of 27.9 ms on the CPU. CPU load drops from 95 to 26 percent and the board stays 16 degrees "
        "cooler; the CPU run hit the 80 C soft temperature limit. The in-app numbers are lower because the "
        "interface shares the CPU. Caveat on the next slide: speed is not the whole story with INT8."), num, ref)
    table(s, 0.75, 1.85, 7.35, [
        ["Pi 4, live camera, 60 s", "CPU", "Coral (hybrid)"],
        ["Frames per second", "20.9", "29.3"],
        ["Tracker latency p50 / p95", "42 / 55 ms", "14 / 16 ms"],
        ["Hand-landmark model", "27.9 ms", "9.8 ms (Edge TPU)"],
        ["CPU load", "95 %", "26 %"],
        ["Max SoC temperature", "83.2 °C (soft limit hit)", "67.2 °C (no throttling)"],
        ["In-app practice (UI on)", "15.6 FPS", "26.3 FPS"],
    ], [3.0, 2.15, 2.2], size=14, name="Results table", highlight_col=2)
    data = CategoryChartData()
    data.categories = ["Live camera", "In-app practice"]
    data.add_series("CPU", (20.9, 15.6))
    data.add_series("Coral", (29.3, 26.3))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(8.45), Inches(1.75), Inches(4.15),
                            Inches(3.25), data)
    gf.name = "FPS chart"
    ch = gf.chart
    ch.has_title = True
    ch.chart_title.text_frame.text = "Frames per second (target ≥ 25)"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    ch.has_legend, ch.legend.position, ch.legend.include_in_layout = True, XL_LEGEND_POSITION.BOTTOM, False
    ch.legend.font.size = Pt(12)
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 60, -10
    plot.has_data_labels = True
    plot.data_labels.font.size, plot.data_labels.font.bold = Pt(12), True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = "0.0", False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for series, color in zip(plot.series, (CPU_C, CORAL_C)):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = color
    va = ch.value_axis
    va.maximum_scale, va.minimum_scale, va.major_unit = 35, 0, 5
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE3, 0xE3)
    va.tick_labels.font.size = Pt(11)
    va.format.line.fill.background()
    ch.category_axis.tick_labels.font.size = Pt(12)
    stat(s, 0.75, 5.25, 3.75, 1.45, "2.8× faster", "hand-landmark model on the Edge TPU (27.9 → 9.8 ms)", name="Stat speed")
    stat(s, 4.8, 5.25, 3.75, 1.45, "95 % → 26 %", "CPU load at the camera's 30 FPS", name="Stat cpu")
    stat(s, 8.85, 5.25, 3.75, 1.45, "16 °C cooler", "no throttling (CPU run hit the 80 °C soft limit)",
         name="Stat temp")
    added.append(s)

    # 4. Finding and fix
    s = new_slide(prs, "Finding: INT8 calibration broke Coral accuracy", (
        "What went wrong and how we fixed it. The first Edge TPU model was calibrated on augmented studio photos. "
        "In our real room it often returned a confidence of exactly 0.50 with landmarks off by 0.45 palm lengths, "
        "and its left/right output flickered. Our tracker treated each flicker as the wrong hand, dropped tracking "
        "and re-ran the CPU detector: 12-19 percent of frames. Result: 5 repetitions where the CPU counted 8 for "
        "the same exercise, and finger-sequence never counted. Fixes: reject quantised outputs below 0.6 "
        "confidence; keep the tracked hand's label unless 8 confident frames disagree; recalibrate on real camera "
        "crops with per-channel INT8. The re-test on the Pi is the next step."), num, ref)
    table(s, 0.75, 1.85, 6.55, [
        ["Symptom (same exercise)", "CPU", "Coral v1"],
        ["Frames rejected as 'wrong hand'", "0 %", "12–19 %"],
        ["Confidence on real frames", "0.93–0.99", "0.50"],
        ["Landmark error vs float model", "—", "0.45 palm"],
        ["Open/close repetitions (≈ 23 s)", "8", "5"],
        ["Finger-sequence repetitions", "2", "0 (4 tries)"],
    ], [3.55, 1.3, 1.7], size=14, name="Diagnosis table")
    picture(s, "sum_cpu", 7.65, 1.85, w=2.4)
    picture(s, "sum_coral", 10.2, 1.85, w=2.4)
    text(s, 7.65, 3.58, 2.4, 0.32, [[("CPU: 8 repetitions", {"size": 12, "color": MUTED})]], name="Caption sum cpu")
    text(s, 10.2, 3.58, 2.4, 0.32, [[("Coral v1: 5 repetitions", {"size": 12, "color": MUTED})]],
         name="Caption sum coral")
    picture(s, "card_fail", 7.65, 4.0, w=4.95)
    text(s, 0.75, 4.75, 6.55, 2.2, [heading("Fix"),
                                    check("Reject INT8 results with confidence below 0.6"),
                                    check("Hand label changes only after 8 confident frames"),
                                    check("Recalibrate on real camera crops, per-channel INT8"),
                                    [("Status: code fixes are on the Pi; the recalibrated model is next",
                                      {"size": 13, "color": MUTED})]], name="Fix list")
    added.append(s)

    # 5. Logging and evidence
    s = new_slide(prs, "Every practice is logged, with evidence", (
        "Progress tab on the Pi: every practice is stored on the device with repetitions, rate, range of motion, "
        "tracking quality and the engine used, and can be exported as CSV or an HTML report for the care team. "
        "Pressing F12 saves the window, a slide-ready evidence card (right) and the metrics as JSON; each finished "
        "practice is also saved as a live benchmark run that feeds the comparison report. No video is recorded."),
        num, ref)
    picture(s, "progress", 0.75, 1.85, w=7.3)
    picture(s, "card", 8.4, 1.85, w=4.2)
    text(s, 8.4, 4.35, 4.2, 2.5, [heading("What is saved"),
                                  check("Reps, rate, range, tracking %, engine", 15),
                                  check("F12: window + evidence card + metrics", 15),
                                  check("Each practice = a live benchmark run", 15),
                                  check("CSV / HTML export, no video stored", 15)], name="Saved list")
    added.append(s)

    move_after(prs, added, after)
    return added


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("deck")
    ap.add_argument("out")
    ap.add_argument("--after", default="Evaluation", help="insert after the slide whose title contains this")
    ap.add_argument("--outline-section", default=None,
                    help="also add this item (e.g. Results) to every 'Outlines' slide and insert a divider for it")
    ap.add_argument("--only-new", action="store_true",
                    help="keep only the new slides (a standalone file to paste into another deck)")
    a = ap.parse_args()
    missing = [str(p) for p in PICS.values() if not p.exists()]
    if missing:
        raise SystemExit("missing evidence images:\n  " + "\n  ".join(missing))
    prs = Presentation(a.deck)
    added = build(prs, a.after, a.outline_section)
    if a.only_new:
        keep = {s.part for s in added}
        sld_ids = prs.slides._sldIdLst
        for e in list(sld_ids):
            if prs.part.related_part(e.rId) not in keep:
                prs.part.drop_rel(e.rId)
                sld_ids.remove(e)
    prs.save(a.out)
    fix_content_types(a.out)
    print(f"added {len(added)} slides after '{a.after}' -> {a.out}")


def fix_content_types(path) -> None:
    """python-pptx rewrites [Content_Types].xml and can drop the Default for .jpg media the template already
    contained; PowerPoint then offers to repair the file. Add any missing image extension Defaults back."""
    import os
    import re
    import shutil
    import tempfile
    import zipfile
    types = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif", "svg": "image/svg+xml",
             "emf": "image/x-emf", "wmf": "image/x-wmf"}
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        ct = z.read("[Content_Types].xml").decode("utf-8")
    exts = {n.rsplit(".", 1)[-1].lower() for n in names if n.startswith("ppt/media/") and "." in n}
    declared = {m.lower() for m in re.findall(r'<Default Extension="([^"]+)"', ct)}
    missing = [e for e in exts if e not in declared and e in types]
    if not missing:
        return
    add = "".join(f'<Default Extension="{e}" ContentType="{types[e]}"/>' for e in missing)
    ct = ct.replace("<Default ", add + "<Default ", 1)
    fd, tmp = tempfile.mkstemp(suffix=".pptx")
    os.close(fd)
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            data = ct.encode("utf-8") if item.filename == "[Content_Types].xml" else src.read(item.filename)
            dst.writestr(item, data)
    shutil.move(tmp, path)


if __name__ == "__main__":
    main()
