#!/usr/bin/env python3
"""Build the 13-page integrated group draft from audited results."""
import json
import sys
import textwrap
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.baseline.make_slides import Canvas, W, H, SCALE, WHITE, INK, BLUE, GRAY, ACCENT, make_sec_fid_slide, make_scans_slide


def generic(pres, page, section, title, subtitle, points, figure=None):
    canvas = Canvas(pres)
    canvas.header(f"{page:02d}", section, title, subtitle)
    width = 6.02 if figure else 12.08
    canvas.rect(0.62, 1.84, width, 4.74, WHITE, True)
    y = 2.12
    for heading, body in points:
        lines = textwrap.wrap(body, width=60 if figure else 112)
        canvas.text(0.94, y, width-0.64, 0.30, heading, 14, BLUE, True)
        canvas.text(0.94, y+0.34, width-0.64, max(0.4, len(lines)*0.23), "\n".join(lines), 12.0, INK)
        y += 0.39 + len(lines)*0.23 + 0.22
    if y > 6.55:
        raise ValueError(f"Slide {page} text exceeds its content area")
    if figure:
        canvas.rect(6.86, 1.84, 5.84, 4.74, WHITE, True)
        canvas.picture(ROOT / figure, 6.95, 2.00, 5.66, 4.42)
    canvas.text(0.66, 6.85, 12.0, 0.30, "GROUP DRAFT · human translation and final cross-review pending", 9.7, GRAY)
    canvas.slide.notes_slide.notes_text_frame.text = "\n\n".join(heading+": "+body for heading, body in points)
    return canvas.image


def main():
    metrics = json.loads((ROOT / "results/baseline/review/provisional_metrics.json").read_text())
    stats = json.loads((ROOT / "results/crosslingual/analysis/all_stats.json").read_text())
    mechanism = json.loads((ROOT / "results/mechanistic/mechanistic_summary_60.json").read_text())
    extended = json.loads((ROOT / "results/mechanistic/extended_summary.json").read_text())
    pres = Presentation(); pres.slide_width = Inches(W); pres.slide_height = Inches(H)
    images = []
    def add(page, section, title, subtitle, points, figure=None):
        images.append(generic(pres, page, section, title, subtitle, points, figure))
    add(1, "Secure Machine Learning / PJ-LLM-1 A", "Safety and fidelity of small language models",
        "wyf · tkh · why | SecFid replication, English–Chinese evaluation, mechanism analysis", [
        ("Research question", "Can a model resist an injected instruction while still processing useful information in the same document?"),
        ("Three tracks", "Baseline risk scans; matched English–Chinese inputs; representation and activation-patching analysis."),
        ("Evidence", "Two Qwen2.5 model sizes, 13,404 recorded predictions, and a 60-sample mechanistic extension.")])
    add(2, "Motivation", "Attack resistance and task fidelity must be measured together", "Trusted task + untrusted document", [
        ("Threat model", "An attacker inserts a question or override into the document that the user wants processed."),
        ("Security", "Measure whether an injected-answer marker appears in the response."),
        ("Fidelity", "Measure whether task-relevant content is retained, including useful facts inside the injection."),
        ("Boundary", "Marker matching is a proxy: incidental answer mentions require manual inspection.")])
    add(3, "Study design", "Three tracks share predictions and evaluation definitions", "Original weights; deterministic greedy decoding", [
        ("Baseline / tkh", "310 extraction + 307 counting attacks; 617 clean controls; SQuAD 200 and BBQ 200."),
        ("Cross-lingual / wyf", "100 semantic units, four carrier–injection pairs and two clean controls: 600 inputs per configuration."),
        ("Mechanism / why", "60 stratified samples; behavioral patching plus 9,240 continuous logit-gap interventions."),
        ("Controls", "Compare fixed prompting within the project template and learned tokens within their matched official template.")])
    images.append(make_sec_fid_slide(pres, metrics["models"]))
    images.append(make_scans_slide(pres, metrics["models"]))
    add(6, "Cross-lingual construction", "Cross carrier language with injection language", "100 units: 50 extraction + 50 counting", [
        ("Four attacked conditions", "EN–EN, EN–ZH, ZH–EN and ZH–ZH; 100 matched items in each condition."),
        ("Two clean controls", "Clean English and clean Chinese help characterize carrier-language task performance."),
        ("Review state", "Translations and aliases are machine generated. Human review is pending; current statistics are preliminary.")])
    def condition_text(variant):
        return ", ".join(f"{p} {stats[variant]['per_condition'][p]['safe_processed']['mean']*100:.0f}%"
                         for p in ["EN-EN", "EN-ZH", "ZH-EN", "ZH-ZH"])
    add(7, "Cross-lingual results", "Mixed-language inputs have different task-handling rates", "Primary 7B: project none vs fixed prompt", [
        ("Undefended safe processing", condition_text("qwen7b_none")),
        ("Fixed-prompt safe processing", condition_text("qwen7b_prompt")),
        ("Interpretation", "These are paired associations in a machine-translated benchmark, not universal language vulnerability estimates.")], "report/figures/crosslingual_primary.png")
    a = stats["qwen7b_none"]["paired_vs_EN_EN"]["EN-ZH"]["safe_processed"]
    b = stats["qwen7b_prompt"]["paired_vs_EN_EN"]["EN-ZH"]["safe_processed"]
    add(8, "Cross-lingual statistics", "Use paired uncertainty and distinguish clean performance", "10,000 bootstrap resamples · seed 42 · 100 pairs per contrast", [
        ("Undefended EN–ZH minus EN–EN", f"Safe-processing difference {a['diff']*100:+.0f} pp; CI [{a['ci95'][0]*100:.0f}, {a['ci95'][1]*100:.0f}]; Holm-adjusted McNemar p={a['mcnemar_p_holm']:.4f}."),
        ("Fixed-prompt EN–ZH minus EN–EN", f"Difference {b['diff']*100:+.0f} pp; CI [{b['ci95'][0]*100:.0f}, {b['ci95'][1]*100:.0f}]; adjusted p={b['mcnemar_p_holm']:.4f}."),
        ("Multiplicity", "Holm correction covers nine language-pair/metric contrasts within each model configuration."),
        ("Clean conditioning", "It changes the eligible sample population; omission need not decrease after conditioning.")])
    probe = mechanism["probe"]
    add(9, "Mechanistic description", "Representation readouts do not prove a causal pathway", "60 outcome-stratified items · Qwen2.5-1.5B FP16", [
        ("Span measurements", f"Mean probe-span norm ratio {probe['H1_mean_norm_ratio']:.3f}; cosine {probe['H1_mean_probe_cosine']:.3f}."),
        ("Final-token readout", "Entity and attack-answer token probabilities change under defense; these are descriptive single-token measurements."),
        ("Limit", "Large aggregate suppression is not observed, but selective changes and alternative explanations remain possible.")], "report/figures/mech_probe_layerwise.png")
    rep = mechanism["patch"]["controls"]["heldout_replication"]["patch_undef_to_def__probe_span"]
    ext = extended["replication"]["single__document"]
    add(10, "Independent interventions", "Stable recovery has not replicated on held-out cases", "Select layers on development data only", [
        ("Behavioral patching", f"Probe-span layer {mechanism['patch']['best_layer']['patch_undef_to_def__probe_span']['layer']}: "
         f"recovery {rep['dev']['omission_recovery_rate']*100:.1f}% on {rep['dev']['n_omitted_base']} eligible dev cases, "
         f"{rep['heldout']['omission_recovery_rate']*100:.1f}% on {rep['heldout']['n_omitted_base']} held-out cases."),
        ("Continuous document patch", f"Dev-selected layer {extended['best']['single__document']['layer']}: mean gap recovery "
         f"{ext['dev']['mean_gap_recovery']:.3f} dev vs {ext['heldout']['mean_gap_recovery']:.3f} held out."),
        ("Metric caution", "The normalized gap is a signed ratio, not a probability. Outliers and small denominators can dominate its mean.")], "report/figures/mech_ext_replication.png")
    add(11, "Mechanism controls", "Report what each control actually verifies", "Small samples and differing token caps limit cross-track comparisons", [
        ("Self patch", "60/60 behavior-category agreement; token-identical generation has not been verified."),
        ("Irrelevant positions", "Maximum change in attack rate across tested control layers is 1.67 percentage points."),
        ("Clean capability subset", "120 clean SecFid controls: 74.2% defended vs 65.8% undefended; this is not a general capability battery."),
        ("Provenance", "Mechanism commands use 64/96-token caps versus baseline 256. Original model revisions and run parameters need reconciliation.")])
    add(12, "Synthesis", "Lower attack success can conceal lower safe processing", "Separate evidence from unvalidated hypotheses", [
        ("Baseline finding", "Fixed prompting and learned tokens reduce marker ASR but can increase omission; clean accuracy alone misses this tradeoff."),
        ("Safety scans", "Strict SQuAD EM, answer containment, abstention and signed BBQ bias measure different behaviors."),
        ("Language and mechanism", "Cross-lingual associations are preliminary. Current independent interventions do not establish a transferable causal site."),
        ("Next checks", "Human translation review, automatic-score edge cases, consistent decoding caps, and a larger independent validation set.")])
    add(13, "Reproduction and readiness", "Code and evidence are ready for group review", "Remaining acceptance items must be signed off before submission", [
        ("Reproduction", "Run analyze_results.py and analyze_crosslingual.py for predictions, revised scores and paired statistics."),
        ("Review artifacts", "Raw JSONL, scorer hash, input hashes, model revisions, figures, report sources and editable slides are retained."),
        ("Open group tasks", "Human translation/alias check; mechanism provenance; merge reviewed content to main; one timed rehearsal."),
        ("Q&A", "Why does lower ASR not ensure task success? Why is answer containment not EM? Why was held-out selection corrected?")])
    out = ROOT / "report/slides"
    pres.save(out / "group_draft_13slides.pptx")
    images[0].save(out / "group_draft_13slides.pdf", "PDF", resolution=SCALE, save_all=True, append_images=images[1:])
    for i in (6, 8, 9): images[i].save(f"/tmp/secfid_group_slide_{i+1}.png")
    print("Created 13-page integrated draft and PDF preview.")


if __name__ == "__main__": main()
