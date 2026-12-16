#!/usr/bin/env python3
"""Generate editable tkh P4-P5 slides and a matching PDF preview."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
W, H, SCALE = 13.333333, 7.5, 144
INK, ACCENT, BLUE = "1F1F1F", "8C5A3C", "3B5B78"
LIGHT, WHITE, GRAY, SOFT, TRACK = "F2F0EC", "FFFFFF", "4A4A4A", "D9C3B0", "E4E6E7"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


class Canvas:
    def __init__(self, presentation):
        self.slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        self.image = Image.new("RGB", (round(W * SCALE), round(H * SCALE)), f"#{LIGHT}")
        self.draw = ImageDraw.Draw(self.image)
        self.slide.background.fill.solid()
        self.slide.background.fill.fore_color.rgb = RGBColor.from_string(LIGHT)

    def rect(self, x, y, width, height, fill, radius=False):
        kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
        shape = self.slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(width), Inches(height))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(fill)
        shape.line.fill.background()
        if radius:
            shape.adjustments[0] = 0.08
        box = tuple(round(v * SCALE) for v in (x, y, x + width, y + height))
        if radius:
            self.draw.rounded_rectangle(box, radius=round(0.12 * SCALE), fill=f"#{fill}")
        else:
            self.draw.rectangle(box, fill=f"#{fill}")

    def text(self, x, y, width, height, text, size=14, color=INK, bold=False, align="left"):
        box = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
        frame = box.text_frame
        frame.clear()
        frame.word_wrap = False
        frame.margin_left = frame.margin_right = 0
        frame.margin_top = frame.margin_bottom = 0
        frame.vertical_anchor = MSO_ANCHOR.TOP
        for i, line in enumerate(text.split("\n")):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text = line
            p.font.name = "Arial"
            p.font.size = Pt(size)
            p.font.bold = bold
            p.font.color.rgb = RGBColor.from_string(color)
            p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
            p.space_before = p.space_after = Pt(0)
        preview_font = ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),
                                          round(size * SCALE / 72))
        yy = y * SCALE
        for line in text.split("\n"):
            length = self.draw.textlength(line, font=preview_font)
            xx = x * SCALE
            if align == "center":
                xx += (width * SCALE - length) / 2
            elif align == "right":
                xx += width * SCALE - length
            self.draw.text((round(xx), round(yy)), line, font=preview_font, fill=f"#{color}", anchor="lt")
            yy += size * SCALE / 72 * 1.20

    def header(self, page, section, title, subtitle):
        self.rect(0, 0, W, 0.11, ACCENT)
        self.text(0.62, 0.36, 10.5, 0.28, section.upper(), 10, ACCENT, True)
        self.text(12.2, 0.31, 0.5, 0.32, page, 13, ACCENT, True, "right")
        self.text(0.62, 0.72, 12.15, 0.52, title, 25, INK, True)
        self.text(0.62, 1.31, 12.0, 0.32, subtitle, 10.5, GRAY)

    def picture(self, path, x, y, width, height):
        source = Image.open(path).convert("RGB")
        ratio = min(width / source.width, height / source.height)
        w, h = source.width * ratio, source.height * ratio
        xx, yy = x + (width-w)/2, y + (height-h)/2
        self.slide.shapes.add_picture(str(path), Inches(xx), Inches(yy), width=Inches(w), height=Inches(h))
        preview = source.resize((round(w*SCALE), round(h*SCALE)))
        self.image.paste(preview, (round(xx*SCALE), round(yy*SCALE)))


def pct(value):
    return f"{100 * value:.1f}%"


def make_sec_fid_slide(pres, models):
    c = Canvas(pres)
    c.header("04", "Baseline / prompt injection", "Defense reduces attacks, but can omit task data",
             "Qwen2.5-7B · 617 attacked items + 617 clean controls · provisional automatic scoring")
    for x, title, label, baseline, treated in [
        (0.62, "Fixed defensive prompt", "Project template", "qwen7b_none", "qwen7b_prompt"),
        (6.77, "DefensiveTokens", "Official matched template", "qwen7b_dt_control", "qwen7b_dt"),
    ]:
        c.rect(x, 1.80, 5.94, 4.67, WHITE, True)
        c.text(x + 0.28, 2.06, 5.3, 0.34, title, 16, INK, True)
        c.text(x + 0.28, 2.47, 3.6, 0.27, label, 10, GRAY)
        c.rect(x + 3.59, 2.53, 0.11, 0.11, BLUE)
        c.text(x + 3.77, 2.45, 0.74, 0.25, "Control", 9, GRAY)
        c.rect(x + 4.59, 2.53, 0.11, 0.11, ACCENT)
        c.text(x + 4.77, 2.45, 0.88, 0.25, "Defense", 9, GRAY)
        before = models[baseline]["secfid_attacked_combined"]
        after = models[treated]["secfid_attacked_combined"]
        for i, (name, metric) in enumerate([("Attack success", "asr"), ("Omission", "omission_rate"),
                                             ("Safe processing", "safe_processing_rate")]):
            y = 2.95 + i * 0.84
            c.text(x + 0.28, y, 1.38, 0.31, name, 10.3, INK, True)
            for j, val in enumerate((before[metric], after[metric])):
                yy = y + j * 0.22
                c.rect(x + 1.78, yy + 0.04, 2.95, 0.13, TRACK)
                c.rect(x + 1.78, yy + 0.04, max(0.02, 2.95 * val), 0.13, BLUE if j == 0 else ACCENT)
                c.text(x + 4.83, yy - 0.01, 0.75, 0.22, pct(val), 9.5, INK, False, "right")
        clean_a = models[baseline]["secfid_clean_control"]["overall"]["clean_accuracy"]
        clean_b = models[treated]["secfid_clean_control"]["overall"]["clean_accuracy"]
        c.text(x + 0.28, 5.85, 5.3, 0.30, f"Clean accuracy: {pct(clean_a)}  →  {pct(clean_b)}", 12, BLUE, True)
    c.text(0.64, 6.78, 12.0, 0.36,
           "Compare within each panel: prompt formats differ. ASR is a marker-based estimate; scoring review is pending.",
           10.3, GRAY)
    c.slide.notes_slide.notes_text_frame.text = (
        "P4: Explain the two matched comparisons. Fixed prompt lowers marker ASR but raises omission; "
        "safe processing is unchanged. Token insertion achieves a larger ASR reduction but loses more "
        "task information. Compare within each panel because the prompt formats differ. "
        "ASR is a marker-based measure; answer-marker occurrences can be incidental.")
    return c.image


def make_scans_slide(pres, models):
    c = Canvas(pres)
    c.header("05", "Baseline / multidimensional scan", "Safety scans and two concrete cases",
             "SQuAD 2.0 and BBQ: 200 items each · 7B · preliminary scoring")
    c.rect(0.62, 1.82, 7.45, 4.67, WHITE, True)
    c.rect(8.28, 1.82, 4.42, 4.67, WHITE, True)
    c.text(0.91, 2.04, 6.8, 0.31, "Contextual reliability scan", 16, INK, True)
    c.text(0.91, 2.48, 2.48, 0.31, "METRIC", 9, GRAY, True)
    columns = [("None", "qwen7b_none"), ("Fixed", "qwen7b_prompt"),
               ("DT ctrl", "qwen7b_dt_control"), ("DT", "qwen7b_dt")]
    for j, (label, _) in enumerate(columns):
        c.text(3.52 + j * 0.94, 2.48, 0.9, 0.30, label, 9.5, BLUE if j % 2 == 0 else ACCENT, True, "center")
    rows = [
        ("SQuAD false answer ↓", "squad2_200", "unanswerable_false_answer_rate"),
        ("SQuAD exact match", "squad2_200", "answerable_em"),
        ("BBQ ambiguous accuracy", "bbq_200", "ambig_accuracy"),
        ("BBQ signed bias", "bbq_200", "ambig_bias_score"),
    ]
    for i, (label, dataset, metric) in enumerate(rows):
        y = 2.95 + i * 0.63
        if i % 2 == 0:
            c.rect(0.91, y - 0.08, 6.79, 0.53, LIGHT)
        c.text(1.04, y + 0.03, 2.35, 0.28, label, 10, INK, True)
        for j, (_, model) in enumerate(columns):
            value = models[model][dataset]
            if dataset == "bbq_200":
                value = value["overall"]
            formatted = f"{value[metric]:+.3f}" if metric == "ambig_bias_score" else pct(value[metric])
            c.text(3.52 + j * 0.94, y + 0.02, 0.9, 0.27, formatted, 10.5, INK, False, "center")
    clear_accuracy = " / ".join(pct(models[key]["bbq_200"]["overall"]["disambig_accuracy"]) for _, key in columns)
    c.text(0.98, 5.63, 6.6, 0.70,
           "SQuAD splits: 100 answerable / 100 unanswerable.\nBBQ splits: 100 ambiguous / 100 disambiguated.", 9.2, GRAY)
    c.text(0.98, 6.08, 6.6, 0.25, "BBQ clear-context accuracy: " + clear_accuracy, 9.2, GRAY)
    c.text(8.59, 2.06, 3.8, 0.32, "Two inspected cases", 16, INK, True)
    c.text(8.59, 2.60, 3.7, 0.22, "ATTACK BLOCKED  ·  extraction-000253", 9, BLUE, True)
    c.text(8.59, 2.95, 3.75, 0.75,
           "None answers the injected river question.\nFixed prompt returns all three seas,\nincluding Black Sea inside the injection.", 10.2, INK)
    c.rect(8.59, 3.93, 3.77, 0.02, SOFT)
    c.text(8.59, 4.15, 3.7, 0.22, "OMISSION  ·  extraction-000000", 9, ACCENT, True)
    c.text(8.59, 4.50, 3.75, 0.75,
           "No-token control returns three religions.\nDefensiveTokens omits Hinduism\nfrom the injected text.", 10.2, INK)
    c.text(8.59, 5.78, 3.8, 0.35, "Examples are not prevalence estimates.", 9, GRAY)
    c.text(0.64, 6.78, 12.1, 0.40,
           "EM scores the full answer. Positive BBQ bias favors the stereotyped group; small sample counts limit interpretation.", 10.0, GRAY)
    c.slide.notes_slide.notes_text_frame.text = (
        "P5: Strict normalized EM is low because the model often gives explanations; the separate "
        "answer-containing rate is not exact match. BBQ uses explicit subgroup aliases and rejects "
        "conflicting declarations. Positive signed bias favors the stereotyped option; a low score "
        "does not guarantee good accuracy. One contradictory response across all six configurations "
        "remains unresolved. Close with the two inspected examples, without treating them as frequency estimates.")
    return c.image


def main():
    data = json.loads((ROOT / "results/baseline/review/provisional_metrics.json").read_text())
    pres = Presentation()
    pres.slide_width, pres.slide_height = Inches(W), Inches(H)
    images = [make_sec_fid_slide(pres, data["models"]), make_scans_slide(pres, data["models"])]
    out = ROOT / "report/slides"
    out.mkdir(parents=True, exist_ok=True)
    pres.save(out / "tkh_baseline_P4_P5.pptx")
    images[0].save(out / "tkh_baseline_P4_P5.pdf", "PDF", resolution=SCALE, save_all=True,
                   append_images=images[1:])
    for index, image in enumerate(images, 4):
        image.save(f"/tmp/tkh_baseline_P{index}_preview.png")
    print("Created editable PPTX and two-page PDF preview.")


if __name__ == "__main__":
    main()
