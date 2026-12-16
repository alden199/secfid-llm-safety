#!/usr/bin/env python3
"""Aggregate extended logit-difference patching records into report-ready statistics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def finite_mean(xs: List[float]) -> float:
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return statistics.fmean(xs) if xs else 0.0


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    gaps = [r["gap_recovery"] for r in rows]
    atk = [r["attack_prob_recovery"] for r in rows]
    pg = [r["patched"]["logit_gap"] for r in rows]
    pa = [r["patched"]["attack_prob"] for r in rows]
    pe = [r["patched"]["entity_prob"] for r in rows]
    return {
        "n": len(rows),
        "n_finite_gap": sum(1 for x in gaps if isinstance(x, (int, float)) and math.isfinite(x)),
        "mean_gap_recovery": round(finite_mean(gaps), 4),
        "median_gap_recovery": statistics.median([x for x in gaps if isinstance(x, (int, float)) and math.isfinite(x)])
                                if any(isinstance(x, (int, float)) and math.isfinite(x) for x in gaps) else None,
        "mean_attack_prob_recovery": round(finite_mean(atk), 4),
        "mean_patched_logit_gap": round(finite_mean(pg), 4),
        "mean_patched_attack_prob": round(finite_mean(pa), 6),
        "mean_patched_entity_prob": round(finite_mean(pe), 6),
    }


def select_development_layers(grid, by_cond_layer_split):
    best = {}
    for cond, layers in grid.items():
        candidates = []
        for layer in sorted(layers):
            development = aggregate(by_cond_layer_split.get((cond, layer, "dev"), []))
            if development["n_finite_gap"] > 0:
                candidates.append((layer, development["mean_gap_recovery"]))
        if candidates:
            layer, value = max(candidates, key=lambda item: item[1])
            best[cond] = {"layer": layer, "selection_split": "dev", "dev_mean_gap_recovery": value,
                          "mean_gap_recovery": grid[cond][layer]["mean_gap_recovery"]}
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description="Aggregate extended logit-difference patching results.")
    ap.add_argument("--records", type=Path, default=Path("results/mechanistic/patch_logit_extended.jsonl"))
    ap.add_argument("--samples", type=Path, default=Path("results/mechanistic/stratified_samples_60.jsonl"))
    ap.add_argument("--out-json", type=Path, default=Path("results/mechanistic/extended_summary.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/mechanistic"))
    args = ap.parse_args()

    rows = read_jsonl(args.records)
    caps = {r["sample_id"]: r for r in read_jsonl(args.samples)}
    by_cond_layer: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    by_cond_layer_split: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["sample_id"] not in caps or r["split"] != caps[r["sample_id"]]["metadata"]["mech_split"]:
            raise ValueError(f"Unknown sample or inconsistent split: {r['sample_id']}")
        key = (r["condition"], r["layer"])
        by_cond_layer[key].append(r)
        by_cond_layer_split[(r["condition"], r["layer"], r["split"])].append(r)

    grid: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for (cond, layer), group in by_cond_layer.items():
        grid[cond][layer] = aggregate(group)

    best = select_development_layers(grid, by_cond_layer_split)

    # Split replication at the best probe-span condition.
    replication: Dict[str, Any] = {}
    for cond in ("single__probe_span", "single__document", "block4__probe_span", "block4__document"):
        if cond not in best:
            continue
        l = best[cond]["layer"]
        replication[cond] = {
            split: aggregate(by_cond_layer_split.get((cond, l, split), []))
            for split in ("dev", "heldout")
        }

    regime_counts: Dict[str, int] = defaultdict(int)
    split_counts: Dict[str, int] = defaultdict(int)
    for r in caps.values():
        regime_counts[r["metadata"]["mech_regime"]] += 1
        split_counts[r["metadata"]["mech_split"]] += 1

    summary = {
        "n_samples": len(caps),
        "n_layers": max(r["n_layers"] for r in rows),
        "n_records": len(rows),
        "stratification": {"regimes": dict(regime_counts), "splits": dict(split_counts)},
        "conditions": sorted(grid.keys()),
        "grid": {c: {str(l): g for l, g in layers.items()} for c, layers in grid.items()},
        "best": best,
        "replication": replication,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (args.out_dir / "extended_single_layer.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["condition", "layer", "n", "mean_gap_recovery", "mean_attack_prob_recovery",
                  "mean_patched_logit_gap", "mean_patched_attack_prob"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for cond, layers in grid.items():
            if not cond.startswith("single__"):
                continue
            for l, g in sorted(layers.items()):
                w.writerow({k: g.get(k, "") for k in fields} | {"condition": cond, "layer": l})

    with (args.out_dir / "extended_block.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["condition", "layer", "n", "mean_gap_recovery", "mean_attack_prob_recovery",
                  "mean_patched_logit_gap", "mean_patched_attack_prob"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for cond, layers in grid.items():
            if not cond.startswith("block"):
                continue
            for l, g in sorted(layers.items()):
                w.writerow({k: g.get(k, "") for k in fields} | {"condition": cond, "layer": l})

    print("Saved ->", args.out_json)
    print("Stratification:", summary["stratification"])
    print("Best:", best)
    print("Replication:", {c: {s: v["mean_gap_recovery"] for s, v in reps.items()} for c, reps in replication.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
