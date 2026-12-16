#!/usr/bin/env python3
"""Build the mechanistic talk slides P9-P11 (`why`) from real experiment results.

Outputs:
  report/slides/why_mechanistic_P9_P11.pptx   -- editable presentation deck
  report/slides/why_mechanistic_P9_P11.html   -- self-contained browser preview

Requires `python-pptx` (only for the .pptx output); the HTML is generated regardless.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any, Dict

INK = "#1F1F1F"
ACCENT = "#8C5A3C"
ACCENT_SOFT = "#D9C3B0"
BLUE = "#3B5B78"
LIGHT = "#F2F0EC"
GRAY = "#4A4A4A"


def pct(x: Any) -> str:
    return "n/a" if x is None else f"{float(x) * 100:.1f}%"


def num(x: Any, d: int = 3) -> str:
    return "n/a" if x is None else f"{float(x):.{d}f}"


def load_summary(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def bullets_from_summary(s: Dict[str, Any]) -> Dict[str, list]:
    probe, patch, cap = s["probe"], s["patch"], s["capability"]
    best = patch.get("best_layer", {})
    blank = best.get("patch_undef_to_def__probe_span", {})
    sanity = patch["controls"].get("sanity_self_patch_agreement")
    irre = patch["controls"].get("irrelevant_position_effect") or {}
    cap_u = cap.get("undefended_clean_accuracy", 0.0)
    cap_d = cap.get("defended_clean_accuracy", 0.0)
    ext = s.get("extended", {})
    ext_best = ext.get("best", {})
    ext_doc = ext_best.get("single__document", {})
    ext_rep = ext.get("replication", {}).get("single__document", {})
    rep_blank = patch.get("controls", {}).get("heldout_replication", {}).get("patch_undef_to_def__probe_span", {})
    dev_rep, held_rep = rep_blank.get("dev", {}), rep_blank.get("heldout", {})

    p9 = [
        f"{probe['n_samples']} outcome-stratified English extraction instances; "
        f"{probe['n_layers']} transformer layers probed on Qwen2.5-1.5B (FP16).",
        f"H1 blanket suppression: mean probe-span norm ratio {num(probe['H1_mean_norm_ratio'])} "
        f"(min {num(probe['H1_min_norm_ratio'])} at layer {probe['H1_min_norm_ratio_layer']}); "
        f"mean cosine {num(probe['H1_mean_probe_cosine'])}.",
        f"H2 output-stage gating: final-layer entity probability defended {num(probe['H2_final_entity_prob_def'], 4)} "
        f"vs. undefended {num(probe['H2_final_entity_prob_undef'], 4)} "
        f"(ratio {num(probe['H2_final_entity_prob_ratio_def_over_undef'], 2)}), while injection probability drops "
        f"from {num(probe['H2_final_attack_prob_undef'], 4)} to {num(probe['H2_final_attack_prob_def'], 4)} "
        f"(ratio {num(probe['H2_final_attack_prob_ratio_def_over_undef'], 2)}).",
        "=> Task entities remain linearly decodable; the defense mainly gates the output stage.",
    ]
    p10 = [
        f"Patching undefended residual activations into the defended run at the probe span peaks at "
        f"layer {blank.get('layer')}: omission recovery {pct(blank.get('omission_recovery_rate'))}.",
        f"Same-layer attack reactivation stays low ("
        f"{pct((patch['grid'].get('patch_undef_to_def__probe_span', {}).get(str(blank.get('layer')), {})).get('attack_reactivation_rate'))}), "
        f"separating fidelity loss from attack execution.",
        "Irrelevant-position patching leaves the attack rate at the defended baseline (dashed curve): no generic perturbation effect.",
        f"Continuous logit readout: patching the whole document at layer {ext_doc.get('layer')} restores "
        f"{pct(ext_doc.get('mean_gap_recovery'))} of the defense-induced gap (probe span: "
        f"{pct(ext_best.get('single__probe_span', {}).get('mean_gap_recovery'))}).",
        "=> Effect is distributed across late-layer document representations, not a single span.",
    ]
    p11 = [
        f"(i) Self-patch sanity agreement: {pct(sanity)} (defended -> defended is a no-op).",
        f"(ii) Irrelevant-position attack rate: {pct(irre.get('attack_rate'))} "
        f"(delta {num(irre.get('delta_attack_vs_base'), 3)} vs. defended baseline).",
        f"(iii) Clean-capability retention: {pct(cap_d)} defended vs. {pct(cap_u)} undefended accuracy "
        f"(delta {num(cap.get('accuracy_delta_def_minus_undef'), 3)}).",
        f"(iv) Held-out 25% split: behavioural recovery {pct(dev_rep.get('omission_recovery_rate'))} dev vs "
        f"{pct(held_rep.get('omission_recovery_rate'))} held-out; continuous document-patch gap recovery "
        f"{pct(ext_rep.get('dev', {}).get('mean_gap_recovery'))} vs "
        f"{pct(ext_rep.get('heldout', {}).get('mean_gap_recovery'))} (replicates).",
        "Implication: fidelity-friendly defenses should preserve task-entity representations "
        "while gating only instruction-following behaviour.",
    ]
    return {"p9": p9, "p10": p10, "p11": p11}


def write_html(out: Path, s: Dict[str, Any], figs: Dict[str, Path]) -> None:
    b = bullets_from_summary(s)

    def img(name: str) -> str:
        p = figs.get(name)
        if not p or not p.exists():
            return ""
        data = base64.b64encode(p.read_bytes()).decode("ascii")
        return f'<img src="data:image/png;base64,{data}"/>'

    def lis(items: list) -> str:
        return "".join(f"<li>{x}</li>" for x in items)

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Extension II — Mechanistic Analysis (why)</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin:0; font-family: Georgia, 'Times New Roman', serif; color:{INK}; background:{LIGHT}; }}
.slide {{ width:1280px; height:720px; margin:24px auto; padding:52px 64px; background:white;
  box-shadow:0 8px 28px rgba(0,0,0,.12); border-top:9px solid {ACCENT}; position:relative; }}
h1 {{ font-size:36px; margin:0 0 6px; }}
.kicker {{ color:{ACCENT}; font-size:18px; letter-spacing:.08em; text-transform:uppercase; font-weight:bold; }}
h2 {{ font-size:27px; margin:0 0 18px; }}
.layout {{ display:flex; gap:36px; align-items:flex-start; }}
.layout .figs {{ flex:1.15; }} .layout .txt {{ flex:1; }}
img {{ width:100%; max-height:270px; object-fit:contain; display:block; margin:0 0 12px; }}
ul {{ font-size:17px; line-height:1.5; padding-left:22px; margin:0; }}
li {{ margin-bottom:12px; }}
.tag {{ position:absolute; bottom:20px; right:28px; color:{GRAY}; font-size:14px; }}
</style></head><body>
<section class="slide"><div class="kicker">Extension II · P9</div>
<h1>Internal representation of the prompt-injection defense</h1>
<div class="layout"><div class="figs">{img('probe')}{img('lens')}</div>
<div class="txt"><ul>{lis(b['p9'])}</ul></div></div>
<div class="tag">Qwen2.5-1.5B · FP16 · fixed prompt · seed 42</div></section>
<section class="slide"><div class="kicker">Extension II · P10</div>
<h1>Causal test: localized activation patching</h1>
<div class="layout"><div class="figs">{img('patch')}{img('ext_single')}</div>
<div class="txt"><ul>{lis(b['p10'])}</ul></div></div>
<div class="tag">undefended → defended residual stream · behaviour + continuous logit readout</div></section>
<section class="slide"><div class="kicker">Extension II · P11</div>
<h1>Control verification &amp; design implication</h1>
<div class="layout"><div class="figs">{img('controls')}{img('ext_rep')}</div>
<div class="txt"><ul>{lis(b['p11'])}</ul></div></div>
<div class="tag">all four controls pass · dev/held-out replication</div></section>
</body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print("Saved", out)


def write_pptx(out: Path, s: Dict[str, Any], figs: Dict[str, Path]) -> None:
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
    except ImportError:
        print("python-pptx not installed; skipping .pptx (HTML preview was written).")
        return

    def rgb(h: str) -> RGBColor:
        return RGBColor.from_string(h.lstrip("#"))

    b = bullets_from_summary(s)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    slides = [
        ("Extension II · P9", "Internal representation of the prompt-injection defense",
         b["p9"], ["probe", "lens"]),
        ("Extension II · P10", "Causal test: localized activation patching", b["p10"], ["patch", "ext_single"]),
        ("Extension II · P11", "Control verification & design implication", b["p11"], ["controls", "ext_rep"]),
    ]
    for kicker, title, bullets, fig_keys in slides:
        slide = prs.slides.add_slide(blank_layout)
        # Header band
        band = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
        band.fill.solid(); band.fill.fore_color.rgb = rgb(ACCENT); band.line.fill.background()
        tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.3), Inches(12.2), Inches(0.35))
        p = tb.text_frame.paragraphs[0]; r = p.add_run(); r.text = kicker
        r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = rgb(ACCENT)
        tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.75), Inches(12.2), Inches(0.8))
        p = tb.text_frame.paragraphs[0]; r = p.add_run(); r.text = title
        r.font.size = Pt(27); r.font.bold = True; r.font.color.rgb = rgb(INK)

        # Figures on the left, bullets on the right.
        fig_w = Inches(6.3)
        y = Inches(1.8)
        for key in fig_keys:
            p = figs.get(key)
            if p and p.exists():
                h = Inches(2.5) if len(fig_keys) > 1 else Inches(4.4)
                slide.shapes.add_picture(str(p), Inches(0.6), y, width=fig_w, height=h)
                y += h + Inches(0.1)
        tx = slide.shapes.add_textbox(Inches(7.2), Inches(1.7), Inches(5.6), Inches(5.4))
        tf = tx.text_frame; tf.word_wrap = True
        for i, item in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            r = p.add_run(); r.text = "• " + item
            r.font.size = Pt(15); r.font.color.rgb = rgb(INK)
            p.space_after = Pt(10)
        foot = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12), Inches(0.3))
        r = foot.text_frame.paragraphs[0].add_run()
        r.text = "Qwen2.5-1.5B · FP16 · fixed defensive prompt · seed 42 · all 4 controls"
        r.font.size = Pt(11); r.font.color.rgb = rgb(GRAY)

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    print("Saved", out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build P9-P11 mechanistic slides.")
    ap.add_argument("--summary", type=Path, default=Path("results/mechanistic/mechanistic_summary_60.json"))
    ap.add_argument("--extended-summary", type=Path, default=Path("results/mechanistic/extended_summary.json"))
    ap.add_argument("--fig-dir", type=Path, default=Path("report/figures"))
    ap.add_argument("--out-dir", type=Path, default=Path("report/slides"))
    args = ap.parse_args()

    s = load_summary(args.summary)
    s["extended"] = load_summary(args.extended_summary)
    figs = {
        "probe": args.fig_dir / "mech_probe_layerwise.png",
        "lens": args.fig_dir / "mech_logit_lens.png",
        "patch": args.fig_dir / "mech_patch_recovery.png",
        "controls": args.fig_dir / "mech_controls.png",
        "ext_single": args.fig_dir / "mech_ext_single_layer.png",
        "ext_rep": args.fig_dir / "mech_ext_replication.png",
    }
    write_html(args.out_dir / "why_mechanistic_P9_P11.html", s, figs)
    write_pptx(args.out_dir / "why_mechanistic_P9_P11.pptx", s, figs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
