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
        "single__probe_span": (PALETTE["ink"], "-", "Probe span"),
        "single__entity_span": (PALETTE["mid_gray"], "-", "Entity span"),
        "single__last_token": (PALETTE["charcoal"], "--", "Last token"),
        "single__irrelevant_ctrl": (PALETTE["light_gray"], ":", "Irrelevant control"),
        "single__document": (PALETTE["ink"], "-.", "Whole document"),
    }
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    clean_axes(ax)
    for cond, (color, ls, label) in styles.items():
        sub = sorted([r for r in rows if r["condition"] == cond], key=lambda r: int(r["layer"]))
        layers = [int(r["layer"]) for r in sub]
        vals = [fnum(r["mean_gap_recovery"]) for r in sub]
        ax.plot(layers, vals, ls=ls, color=color, lw=1.6, marker="o", ms=3, label=label)
    ax.axhline(0.0, color=PALETTE["light_gray"], lw=0.9)
    ax.set_xlabel("Patched layer")
    ax.set_ylabel("Logit-gap recovery (toward undefended)")
    ax.set_title("Continuous readout: single-layer patching by span")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, out_dir, "mech_ext_single_layer")


def fig_blocks(csv_dir: Path, out_dir: Path, summary: Dict[str, Any]) -> None:
    rows = read_csv(csv_dir / "extended_block.csv")
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    clean_axes(ax)
    groups = [
        ("block4__probe_span", PALETTE["accent"], "Probe span (4 layers)"),
        ("block4__document", PALETTE["ink"], "Whole document (4 layers)"),
    ]
    width = 0.36
    for gi, (cond, color, label) in enumerate(groups):
        sub = sorted([r for r in rows if r["condition"] == cond], key=lambda r: int(r["layer"]))
        xs = [int(r["layer"]) for r in sub]
        vals = [fnum(r["mean_gap_recovery"]) for r in sub]
        ax.bar(
            [x - width / 2 + gi * width for x in xs],
            vals,
            width=width,
            color=color,
            edgecolor=PALETTE["ink"],
            linewidth=0.75,
            label=label,
        )
    best_single = summary["best"].get("single__probe_span", {}).get("mean_gap_recovery")
    if best_single is not None:
        ax.axhline(
            best_single,
            color=PALETTE["charcoal"],
            ls="--",
            lw=1.1,
            label=f"Best single layer ({best_single:.2f})",
        )
    ax.set_xlabel("First layer of patched block")
    ax.set_ylabel("Logit-gap recovery")
    ax.set_title("Multi-layer block patching vs. single-layer patching")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, out_dir, "mech_ext_block_patching")


def fig_replication(summary: Dict[str, Any], out_dir: Path) -> None:
    rep = summary.get("replication", {})
    if not rep:
        return
    label_map = {
        "single__probe_span": "Single:\nprobe span",
        "single__document": "Single:\ndocument",
        "block4__probe_span": "4-layer block:\nprobe span",
        "block4__document": "4-layer block:\ndocument",
    }
    labels, dev, held = [], [], []
    for cond, reps in rep.items():
        labels.append(label_map.get(cond, cond.replace("__", ": ").replace("_", " ")))
        dev.append(reps.get("dev", {}).get("mean_gap_recovery", 0.0))
        held.append(reps.get("heldout", {}).get("mean_gap_recovery", 0.0))

    fig, ax = plt.subplots(figsize=(5.6, 2.55))
    clean_axes(ax)
    x = list(range(len(labels)))
    ax.axhline(0.0, color=PALETTE["ink"], lw=0.8)
    ax.bar(
        [i - 0.18 for i in x],
        dev,
        width=0.34,
        color=PALETTE["accent"],
        edgecolor=PALETTE["ink"],
        linewidth=0.85,
        label="Dev (75%)",
    )
    ax.bar(
        [i + 0.18 for i in x],
        held,
        width=0.34,
        color=PALETTE["ink"],
        edgecolor=PALETTE["ink"],
        linewidth=0.85,
        label="Held-out (25%)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(-2.35, 2.35)
    ax.set_yticks([-2.0, -1.0, 0.0, 1.0, 2.0])
    ax.set_ylabel("Mean logit-gap recovery")
    ax.set_title("Dev vs. held-out replication at dev-selected sites")
    ax.legend(loc="lower left", fontsize=8.8, handlelength=1.4)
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
