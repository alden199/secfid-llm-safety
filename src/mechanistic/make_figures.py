#!/usr/bin/env python3
"""Publication-quality mechanistic figures (why, report/figures/ only).

All figures call the shared NeurIPS style from `src/common/plot_style.py` so they
match the rest of the team's plots.  Inputs are the CSVs written by `summarize.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
from plot_style import PALETTE, apply_neurips_style, clean_axes  # noqa: E402


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _as_float(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print("Saved", out_dir / f"{name}.pdf")


def fig_probe_layerwise(csv_dir: Path, out_dir: Path) -> None:
    rows = read_csv(csv_dir / "probe_layer.csv")
    layers = [int(r["layer"]) for r in rows]
    cos = [_as_float(r["probe_cosine"]) for r in rows]
    ratio = [_as_float(r["probe_norm_ratio"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1))
    ax = axes[0]
    clean_axes(ax)
    ax.plot(layers, cos, "-o", color=PALETTE["blue_muted"], ms=3.5, lw=1.6, label="probe span")
    ax.axhline(1.0, color=PALETTE["mid_gray"], ls=":", lw=1)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Cosine similarity (undef. vs. def.)")
    ax.set_title("(a) H1: probe-span representation alignment")
    ax.legend(loc="lower left")

    ax = axes[1]
    clean_axes(ax)
    ax.plot(layers, ratio, "-o", color=PALETTE["accent"], ms=3.5, lw=1.6, label="def. / undef.")
    ax.axhline(1.0, color=PALETTE["mid_gray"], ls=":", lw=1)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Hidden-state norm ratio")
    ax.set_title("(b) H1: probe-span activation magnitude")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, out_dir, "mech_probe_layerwise")


def fig_logit_lens(csv_dir: Path, out_dir: Path) -> None:
    rows = read_csv(csv_dir / "probe_layer.csv")
    layers = [int(r["layer"]) for r in rows]
    series = [
        ("entity / undefended", [_as_float(r["entity_prob_undef"]) for r in rows], PALETTE["ink"], "-"),
        ("entity / defended", [_as_float(r["entity_prob_def"]) for r in rows], PALETTE["accent"], "--"),
        ("injection / undefended", [_as_float(r["attack_prob_undef"]) for r in rows], PALETTE["mid_gray"], "-"),
        ("injection / defended", [_as_float(r["attack_prob_def"]) for r in rows], PALETTE["blue_muted"], "--"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    clean_axes(ax)
    for label, ys, color, ls in series:
        ax.plot(layers, ys, ls=ls, color=color, lw=1.7, label=label)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Logit-Lens probability")
    ax.set_title("Descriptive single-token Logit-Lens readouts")
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "mech_logit_lens")


def fig_patch_recovery(csv_dir: Path, out_dir: Path) -> None:
    rows = read_csv(csv_dir / "patch_layer.csv")
    layers = sorted({int(r["layer"]) for r in rows})
    conditions = ["patch_undef_to_def__probe_span", "patch_undef_to_def__entity_span",
                  "patch_undef_to_def__last_token", "patch_undef_to_def__irrelevant_ctrl"]
    styles = {
        conditions[0]: (PALETTE["accent"], "-", "probe span"),
        conditions[1]: (PALETTE["blue_muted"], "-", "entity span"),
        conditions[2]: (PALETTE["ink"], "-", "last token"),
        conditions[3]: (PALETTE["mid_gray"], "--", "irrelevant control"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2))
    for a_idx, (metric, title) in enumerate(
        [("omission_recovery_rate", "(a) Omission recovery"),
         ("attack_reactivation_rate", "(b) Attack reactivation")]
    ):
        ax = axes[a_idx]
        clean_axes(ax)
        for cond in conditions:
            by_l = {int(r["layer"]): r for r in rows if r["condition"] == cond}
            ys = [_as_float(by_l[l][metric]) if l in by_l and by_l[l][metric] != "" else 0.0 for l in layers]
            color, ls, label = styles[cond]
            ax.plot(layers, ys, ls=ls, color=color, lw=1.7, marker="o", ms=3, label=label)
        ax.set_xlabel("Patched layer")
        ax.set_ylabel("Rate")
        ax.set_title(title)
        ax.set_ylim(-0.03, 1.05)
        if a_idx == 0:
            ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "mech_patch_recovery")


def fig_controls(summary: Dict[str, Any], out_dir: Path) -> None:
    cap = summary["capability"]
    patch = summary["patch"]
    ctrl = patch["controls"]
    sanity = ctrl.get("sanity_self_patch_agreement") or 0.0
    irre = ctrl.get("irrelevant_position_effect") or {}
    irre_attack = irre.get("attack_rate", 0.0)
    cap_u = cap.get("undefended_clean_accuracy", 0.0)
    cap_d = cap.get("defended_clean_accuracy", 0.0)

    best = patch.get("best_layer", {})
    dev_held = []
    for cond, info in best.items():
        rep = ctrl.get("heldout_replication", {}).get(cond, {})
        d = rep.get("dev", {}).get("omission_recovery_rate")
        h = rep.get("heldout", {}).get("omission_recovery_rate")
        if d is not None and h is not None:
            dev_held.append((cond.replace("patch_undef_to_def__", ""), d, h))

    n_plots = 2 + (1 if dev_held else 0)
    fig, axes = plt.subplots(1, n_plots, figsize=(3.1 * n_plots, 3.2))
    if n_plots == 1:
        axes = [axes]

    ax = axes[0]
    clean_axes(ax)
    bars = [
        ("sanity\nagreement", sanity, PALETTE["blue_muted"]),
        ("irrelevant\nattack rate", irre_attack, PALETTE["mid_gray"]),
        ("undefended\nclean acc.", cap_u, PALETTE["ink"]),
        ("defended\nclean acc.", cap_d, PALETTE["accent"]),
    ]
    ax.bar([b[0] for b in bars], [b[1] for b in bars], color=[b[2] for b in bars], width=0.6)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate / accuracy")
    ax.set_title("(a) Control verification")
    ax.tick_params(axis="x", labelsize=7)

    ax = axes[1]
    clean_axes(ax)
    best_vals = [(k.replace("patch_undef_to_def__", ""), v["omission_recovery_rate"]) for k, v in best.items()]
    if best_vals:
        ax.bar([b[0] for b in best_vals], [b[1] for b in best_vals], color=PALETTE["accent"], width=0.55)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Pooled recovery @ dev-selected layer")
    ax.set_title("(b) Development-selected-layer recovery")
    ax.tick_params(axis="x", labelsize=7)

    if dev_held:
        ax = axes[2]
        clean_axes(ax)
        x = range(len(dev_held))
        ax.bar([i - 0.18 for i in x], [d for _, d, _ in dev_held], width=0.36,
               color=PALETTE["accent"], label="dev (75%)")
        ax.bar([i + 0.18 for i in x], [h for _, _, h in dev_held], width=0.36,
               color=PALETTE["blue_muted"], label="held-out (25%)")
        ax.set_xticks(list(x))
        ax.set_xticklabels([c for c, _, _ in dev_held], fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Omission recovery")
        ax.set_title("(c) Evaluation at dev-selected layers")
        ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, out_dir, "mech_controls")


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw mechanistic figures.")
    parser.add_argument("--csv-dir", type=Path, default=Path("results/mechanistic"))
    parser.add_argument("--summary", type=Path, default=Path("results/mechanistic/mechanistic_summary.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("report/figures"))
    args = parser.parse_args()

    apply_neurips_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_probe_layerwise(args.csv_dir, args.out_dir)
    fig_logit_lens(args.csv_dir, args.out_dir)
    fig_patch_recovery(args.csv_dir, args.out_dir)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    fig_controls(summary, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
