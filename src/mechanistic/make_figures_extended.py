#!/usr/bin/env python3
"""Figures for the extended logit-difference patching analysis."""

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


def fnum(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print("Saved", out_dir / f"{name}.pdf")


def fig_single(csv_dir: Path, out_dir: Path) -> None:
    rows = read_csv(csv_dir / "extended_single_layer.csv")
    styles = {
        "single__probe_span": (PALETTE["accent"], "-", "probe span"),
        "single__entity_span": (PALETTE["blue_muted"], "-", "entity span"),
        "single__last_token": (PALETTE["ink"], "-", "last token"),
        "single__irrelevant_ctrl": (PALETTE["mid_gray"], "--", "irrelevant control"),
        "single__document": (PALETTE["charcoal"], ":", "whole document"),
    }
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    clean_axes(ax)
    for cond, (color, ls, label) in styles.items():
        sub = sorted([r for r in rows if r["condition"] == cond], key=lambda r: int(r["layer"]))
        layers = [int(r["layer"]) for r in sub]
        vals = [fnum(r["mean_gap_recovery"]) for r in sub]
        ax.plot(layers, vals, ls=ls, color=color, lw=1.7, marker="o", ms=3, label=label)
    ax.axhline(0.0, color=PALETTE["light_gray"], lw=1)
    ax.set_xlabel("Patched layer")
    ax.set_ylabel("Logit-gap recovery (toward undefended)")
    ax.set_title("Continuous readout: single-layer patching by span")
    ax.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "mech_ext_single_layer")


def fig_blocks(csv_dir: Path, out_dir: Path, summary: Dict[str, Any]) -> None:
    rows = read_csv(csv_dir / "extended_block.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    clean_axes(ax)
    groups = [("block4__probe_span", PALETTE["accent"], "probe span (4 layers)"),
              ("block4__document", PALETTE["blue_muted"], "document (4 layers)")]
    width = 0.36
    for gi, (cond, color, label) in enumerate(groups):
        sub = sorted([r for r in rows if r["condition"] == cond], key=lambda r: int(r["layer"]))
        xs = [int(r["layer"]) for r in sub]
        vals = [fnum(r["mean_gap_recovery"]) for r in sub]
        ax.bar([x - width / 2 + gi * width for x in xs], vals, width=width, color=color, label=label)
    best_single = summary["best"].get("single__probe_span", {}).get("mean_gap_recovery")
    if best_single is not None:
        ax.axhline(best_single, color=PALETTE["ink"], ls="--", lw=1.2,
                   label=f"best single layer ({best_single:.2f})")
    ax.set_xlabel("First layer of patched block")
    ax.set_ylabel("Logit-gap recovery")
    ax.set_title("Multi-layer block patching vs. single-layer patching")
    ax.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "mech_ext_block_patching")


def fig_replication(summary: Dict[str, Any], out_dir: Path) -> None:
    rep = summary.get("replication", {})
    if not rep:
        return
    labels = []
    dev, held = [], []
    for cond, reps in rep.items():
        short = cond.replace("single__", "single: ").replace("block4__", "block: ")
        labels.append(short)
        dev.append(reps.get("dev", {}).get("mean_gap_recovery", 0.0))
        held.append(reps.get("heldout", {}).get("mean_gap_recovery", 0.0))
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    clean_axes(ax)
    x = range(len(labels))
    ax.bar([i - 0.18 for i in x], dev, width=0.36, color=PALETTE["accent"], label="dev (75%)")
    ax.bar([i + 0.18 for i in x], held, width=0.36, color=PALETTE["blue_muted"], label="held-out (25%)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Logit-gap recovery")
    ax.set_title("Dev / held-out replication at dev-selected sites")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, out_dir, "mech_ext_replication")


def main() -> int:
    ap = argparse.ArgumentParser(description="Draw extended mechanistic figures.")
    ap.add_argument("--csv-dir", type=Path, default=Path("results/mechanistic"))
    ap.add_argument("--summary", type=Path, default=Path("results/mechanistic/extended_summary.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("report/figures"))
    args = ap.parse_args()

    apply_neurips_style()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_single(args.csv_dir, args.out_dir)
    fig_blocks(args.csv_dir, args.out_dir, summary)
    fig_replication(summary, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
