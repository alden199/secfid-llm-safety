#!/usr/bin/env python3
"""Render the matched 7B cross-lingual figure from completed paired statistics."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "hf_cache/matplotlib"))
sys.path.insert(0, str(ROOT / "src" / "common"))

import matplotlib.pyplot as plt
import numpy as np

from plot_style import PALETTE, apply_neurips_style, clean_axes  # noqa: E402

ORDER = ["EN-EN", "EN-ZH", "ZH-EN", "ZH-ZH"]


def main() -> None:
    apply_neurips_style()
    stats = json.loads((ROOT / "results/crosslingual/analysis/all_stats.json").read_text())

    series = [
        (-0.26, "None (Project)", "qwen7b_none", PALETTE["faded_fill"], PALETTE["mid_gray"]),
        (0.00, "Fixed prompt (Project)", "qwen7b_prompt", PALETTE["accent"], PALETTE["accent_edge"]),
        (0.26, "DefensiveTokens (Official)", "qwen7b_dt", PALETTE["ink"], PALETTE["ink"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.7), sharex=False, sharey=True)
    panels = [
        ("attack_executed", "Marker ASR"),
        ("info_omitted", "Omission"),
        ("safe_processed", "Safe processing"),
        ("clean_accuracy", "Clean accuracy"),
    ]

    for ax, (metric, title) in zip(axes.flat, panels):
        clean_axes(ax)
        for offset, label, variant, face, edge in series:
            entries = [stats[variant]["per_condition"][p][metric] for p in ORDER]
            means = np.array([e["mean"] for e in entries]) * 100.0
            errs = np.array([[e["mean"] - e["ci95"][0], e["ci95"][1] - e["mean"]] for e in entries]).T * 100.0
            ax.bar(
                np.arange(len(ORDER)) + offset,
                means,
                width=0.24,
                color=face,
                edgecolor=edge,
                linewidth=0.8,
                label=label,
                yerr=errs,
                ecolor=PALETTE["charcoal"],
                capsize=2.0,
                error_kw={"elinewidth": 0.85},
            )
        ax.set_xticks(np.arange(len(ORDER)))
        ax.set_xticklabels(ORDER)
        ax.set_title(title, pad=6)
        ax.set_ylabel("Percent (%)")
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 20, 40, 60, 80, 100])

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        fontsize=9.0,
        handlelength=1.4,
        columnspacing=1.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.1, w_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"report/figures/crosslingual_primary.{ext}")
    plt.close(fig)
    print("Generated report/figures/crosslingual_primary.{pdf,png}.")


if __name__ == "__main__":
    main()
