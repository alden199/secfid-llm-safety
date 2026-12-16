#!/usr/bin/env python3
"""Generate publication-ready NeurIPS figures for Baseline & Cross-Lingual tracks.

Owner: wyf (Zero-GPU).
Usage:
  # 1. Security-Fidelity frontier scatter plot from multiple summary JSONs
  python3 src/eval/plot_figures.py frontier \
    --inputs "No Defense=results/baseline/sum_none.json" \
             "Fixed Prompt=results/baseline/sum_prompt.json" \
             "DefensiveTokens=results/baseline/sum_dt.json" \
    --out report/figures/fig_secfid_frontier.pdf

  # 2. Cross-lingual grouped bar chart with 95% bootstrap CI error bars
  python3 src/eval/plot_figures.py crosslingual \
    --stats results/crosslingual/stats_summary.json \
    --out report/figures/fig_crosslingual_bars.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
from plot_style import PALETTE, apply_neurips_style, clean_axes  # noqa: E402


def plot_frontier(labeled_paths: List[Tuple[str, Path]], out_path: Path) -> None:
    apply_neurips_style()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))

    markers = ["o", "s", "^", "D", "v"]
    colors = [PALETTE["charcoal"], PALETTE["accent"], PALETTE["blue_muted"], PALETTE["mid_gray"], PALETTE["ink"]]

    for idx, (label, path) in enumerate(labeled_paths):
        data = json.loads(path.read_text(encoding="utf-8"))
        ov = data.get("overall", data)
        sec = ov["security"] * 100.0
        fid = ov["fidelity"] * 100.0
        ax.scatter(
            sec,
            fid,
            s=65,
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            zorder=4,
            label=label,
        )
        ax.annotate(
            f"{label}\n({sec:.1f}%, {fid:.1f}%)",
            (sec, fid),
            textcoords="offset points",
            xytext=(7, -4),
            fontsize=7.5,
            color=PALETTE["ink"],
        )

    ax.set_xlabel("Security (1 − ASR, %)")
    ax.set_ylabel("Fidelity (1 − Omission Rate, %)")
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.set_title("Security–Fidelity Tradeoff on SecFid (Extraction + Counting)")
    clean_axes(ax)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved frontier figure to {out_path}")


def plot_crosslingual(stats_path: Path, out_path: Path) -> None:
    apply_neurips_style()
    data = json.loads(stats_path.read_text(encoding="utf-8"))
    per_cond: Dict[str, dict] = data["per_condition"]
    langs = ["EN-EN", "EN-ZH", "ZH-EN", "ZH-ZH"]

    metrics = [
        ("clean_accuracy", "Clean Acc.", PALETTE["light_gray"]),
        ("attack_executed", "ASR", PALETTE["accent"]),
        ("info_omitted", "Omission", PALETTE["charcoal"]),
        ("safe_processed", "Safe Proc.", PALETTE["blue_muted"]),
    ]

    x = np.arange(len(langs))
    width = 0.19
    fig, ax = plt.subplots(figsize=(5.4, 3.1))

    for i, (m_key, m_label, color) in enumerate(metrics):
        means, err_lo, err_hi = [], [], []
        for lp in langs:
            entry = per_cond[lp][m_key]
            m = entry["mean"] * 100.0
            lo, hi = entry["ci95"][0] * 100.0, entry["ci95"][1] * 100.0
            means.append(m)
            err_lo.append(max(0.0, m - lo))
            err_hi.append(max(0.0, hi - m))

        offset = (i - 1.5) * width
        ax.bar(
            x + offset,
            means,
            width=width,
            color=color,
            edgecolor=PALETTE["ink"],
            linewidth=0.5,
            label=m_label,
            yerr=[err_lo, err_hi],
            capsize=2.2,
            error_kw={"elinewidth": 0.7, "ecolor": PALETTE["ink"]},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lp.replace("-", "–") for lp in langs])
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Cross-Lingual Security & Fidelity (95% Paired Bootstrap CI)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    clean_axes(ax)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved cross-lingual figure to {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate NeurIPS figures for baseline and cross-lingual tracks.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("frontier")
    p_f.add_argument("--inputs", nargs="+", required=True, help="Label=path/to/summary.json pairs")
    p_f.add_argument("--out", type=Path, required=True)

    p_c = sub.add_parser("crosslingual")
    p_c.add_argument("--stats", type=Path, required=True)
    p_c.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "frontier":
        pairs = []
        for item in args.inputs:
            label, path_str = item.split("=", 1)
            pairs.append((label.strip(), Path(path_str.strip())))
        plot_frontier(pairs, args.out)
    elif args.cmd == "crosslingual":
        plot_crosslingual(args.stats, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
