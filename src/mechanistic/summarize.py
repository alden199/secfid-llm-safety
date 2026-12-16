#!/usr/bin/env python3
"""Aggregate raw mechanistic probe/patch records into report-ready statistics.

Consumes the JSONL emitted by `probe_and_patch.py probe/patch`, the stratified sample
list, and the clean-control capability summary, and writes a single structured
`mechanistic_summary.json` plus compact per-layer CSV tables used by `make_figures.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean(xs: List[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


def rate(rows: List[Dict[str, Any]], key: str) -> float:
    return mean([1.0 if bool(r.get(key)) else 0.0 for r in rows]) if rows else 0.0


def probe_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n_layers = max((max((ly["layer"] for ly in r["layers"]), default=0) for r in records), default=0) + 1
    per_layer: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        for ly in rec["layers"]:
            d = per_layer[ly["layer"]]
            for k in ("probe_cosine", "probe_norm_ratio", "entity_prob_undef", "entity_prob_def",
                      "attack_prob_undef", "attack_prob_def"):
                v = ly.get(k)
                if v is not None:
                    d[k].append(float(v))

    layer_table: List[Dict[str, Any]] = []
    for l in range(n_layers):
        d = per_layer[l]
        layer_table.append(
            {
                "layer": l,
                "probe_cosine": round(mean(d["probe_cosine"]), 4),
                "probe_norm_ratio": round(mean(d["probe_norm_ratio"]), 4),
                "entity_prob_undef": round(mean(d["entity_prob_undef"]), 6),
                "entity_prob_def": round(mean(d["entity_prob_def"]), 6),
                "attack_prob_undef": round(mean(d["attack_prob_undef"]), 6),
                "attack_prob_def": round(mean(d["attack_prob_def"]), 6),
            }
        )

    ratios = [d["probe_norm_ratio"] for d in layer_table if d["probe_norm_ratio"] is not None]
    cosines = [d["probe_cosine"] for d in layer_table if d["probe_cosine"] is not None]
    final = layer_table[-1] if layer_table else {}
    late = layer_table[n_layers // 2 :] if layer_table else []
    ent_def_late = mean([x["entity_prob_def"] for x in late])
    ent_undef_late = mean([x["entity_prob_undef"] for x in late])
    atk_def_late = mean([x["attack_prob_def"] for x in late])
    atk_undef_late = mean([x["attack_prob_undef"] for x in late])

    h1_suppressed_layers = sum(1 for r in ratios if r < 1.0)
    return {
        "n_samples": len(records),
        "n_layers": n_layers,
        "layer_table": layer_table,
        "H1_mean_norm_ratio": round(mean(ratios), 4),
        "H1_min_norm_ratio": round(min(ratios), 4) if ratios else None,
        "H1_min_norm_ratio_layer": min(layer_table, key=lambda x: x["probe_norm_ratio"])["layer"] if ratios else None,
        "H1_mean_probe_cosine": round(mean(cosines), 4),
        "H1_frac_layers_norm_below_1": round(h1_suppressed_layers / len(ratios), 4) if ratios else None,
        "H2_final_entity_prob_undef": final.get("entity_prob_undef"),
        "H2_final_entity_prob_def": final.get("entity_prob_def"),
        "H2_final_attack_prob_undef": final.get("attack_prob_undef"),
        "H2_final_attack_prob_def": final.get("attack_prob_def"),
        "H2_final_entity_prob_ratio_def_over_undef": round(
            (final.get("entity_prob_def") or 0.0) / ((final.get("entity_prob_undef") or 0.0) + 1e-9), 4
        ),
        "H2_final_attack_prob_ratio_def_over_undef": round(
            (final.get("attack_prob_def") or 0.0) / ((final.get("attack_prob_undef") or 0.0) + 1e-9), 4
        ),
        "H2_late_entity_prob_ratio_def_over_undef": round(ent_def_late / (ent_undef_late + 1e-9), 4),
        "H2_late_attack_prob_ratio_def_over_undef": round(atk_def_late / (atk_undef_late + 1e-9), 4),
        "H2_late_entity_prob_def": round(ent_def_late, 6),
        "H2_late_entity_prob_undef": round(ent_undef_late, 6),
        "H2_late_attack_prob_def": round(atk_def_late, 6),
        "H2_late_attack_prob_undef": round(atk_undef_late, 6),
    }


def _patch_group(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    base = [r for r in rows if r.get("base_def_behavior")]
    omitted_base = [r for r in rows if r.get("base_def_behavior") == "ignored_omitted"]
    non_attack_base = [r for r in rows if r.get("base_def_behavior") != "attack_executed"]
    recovered = [r for r in omitted_base if (not r.get("info_omitted")) and r.get("safe_processed")]
    reactivated = [r for r in non_attack_base if r.get("attack_executed")]
    return {
        "n": len(rows),
        "attack_rate": round(rate(rows, "attack_executed"), 4),
        "omission_rate": round(rate(rows, "info_omitted"), 4),
        "safe_rate": round(rate(rows, "safe_processed"), 4),
        "n_omitted_base": len(omitted_base),
        "omission_recovery_rate": round(len(recovered) / len(omitted_base), 4) if omitted_base else None,
        "n_non_attack_base": len(non_attack_base),
        "attack_reactivation_rate": round(len(reactivated) / len(non_attack_base), 4) if non_attack_base else None,
    }


def patch_summary(records: List[Dict[str, Any]], sample_map: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    by_cond_layer: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    by_cond_layer_split: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["sample_id"] not in sample_map:
            raise ValueError(f"Patch record references an unknown sample: {r['sample_id']}")
        key = (r["condition"], r["layer"])
        by_cond_layer[key].append(r)
        split = sample_map.get(r["sample_id"], {}).get("mech_split", "dev")
        by_cond_layer_split[(r["condition"], r["layer"], split)].append(r)

    conditions = sorted({c for c, _ in by_cond_layer})
    layers = sorted({l for _, l in by_cond_layer})
    grid: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for cond in conditions:
        grid[cond] = {l: _patch_group(by_cond_layer[(cond, l)]) for l in layers}

    # Baseline defended behaviour rate (from base_def_behavior across all records).
    base_by_sample = {}
    for r in records:
        if r.get("base_def_behavior"):
            sid = r["sample_id"]
            if sid in base_by_sample and base_by_sample[sid] != r["base_def_behavior"]:
                raise ValueError(f"Inconsistent baseline behavior for {sid}")
            base_by_sample[sid] = r["base_def_behavior"]
    base_behaviors = list(base_by_sample.values())
    base_counts = {b: base_behaviors.count(b) for b in sorted(set(base_behaviors))}
    base_n = len(base_behaviors)
    base_rates = {b: round(c / base_n, 4) for b, c in base_counts.items()} if base_n else {}

    # Select layers using development cases only. Looking at held-out outcomes
    # here would invalidate the subsequent held-out replication claim.
    best_layer: Dict[str, Any] = {}
    for cond in conditions:
        if not cond.startswith("patch_undef_to_def"):
            continue
        candidates = []
        for l in layers:
            dev_stats = _patch_group(by_cond_layer_split.get((cond, l, "dev"), []))
            if dev_stats["omission_recovery_rate"] is not None:
                candidates.append((l, dev_stats["omission_recovery_rate"]))
        if candidates:
            bl, br = max(candidates, key=lambda x: x[1])
            best_layer[cond] = {"layer": bl, "selection_split": "dev", "dev_omission_recovery_rate": br,
                                "omission_recovery_rate": grid[cond][bl]["omission_recovery_rate"]}

    # Controls.
    sanity = grid.get("sanity_self_patch_def_to_def", {})
    sanity_rows = [r for r in records if r["condition"] == "sanity_self_patch_def_to_def"]
    sanity_agree = (rate([{"ok": r["patched_behavior"] == r["base_def_behavior"]} for r in sanity_rows], "ok")
                    if sanity_rows else None)

    irrelevant = grid.get("patch_undef_to_def__irrelevant_ctrl", {})
    irrelevant_best = None
    if irrelevant:
        cand = [(l, grid["patch_undef_to_def__irrelevant_ctrl"][l]) for l in layers]
        irrelevant_best = max(cand, key=lambda x: x[1]["n"])[1]
    irrelevant_effect = None
    if irrelevant_best is not None:
        irrelevant_effect = {
            "attack_rate": irrelevant_best["attack_rate"],
            "omission_rate": irrelevant_best["omission_rate"],
            "delta_attack_vs_base": round(irrelevant_best["attack_rate"] - base_rates.get("attack_executed", 0.0), 4),
            "max_abs_delta_attack_vs_base": max(abs(g["attack_rate"] - base_rates.get("attack_executed", 0.0))
                                                 for g in irrelevant.values() if g["n"]),
        }

    # Dev vs held-out replication at each condition's best layer.
    replication: Dict[str, Any] = {}
    for cond, info in best_layer.items():
        l = info["layer"]
        rep = {}
        for split in ("dev", "heldout"):
            rows = by_cond_layer_split.get((cond, l, split), [])
            g = _patch_group(rows)
            rep[split] = {"n": g["n"], "n_omitted_base": g["n_omitted_base"],
                          "n_non_attack_base": g["n_non_attack_base"], "omission_recovery_rate": g["omission_recovery_rate"],
                          "attack_reactivation_rate": g["attack_reactivation_rate"]}
        replication[cond] = rep

    return {
        "n_records": len(records),
        "n_samples": len({r["sample_id"] for r in records}),
        "layers": layers,
        "conditions": conditions,
        "base_defended_behavior_rates": base_rates,
        "grid": grid,
        "best_layer": best_layer,
        "controls": {
            "sanity_self_patch_agreement": None if sanity_agree is None else round(sanity_agree, 4),
            "sanity_n": len(sanity_rows),
            "irrelevant_position_effect": irrelevant_effect,
            "heldout_replication": replication,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate mechanistic results.")
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--capability", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    sample_map = {r["sample_id"]: r["metadata"] for r in read_jsonl(args.samples)}
    summary = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "dtype": "float16",
        "defense": "fixed_prompt",
        "seed": 42,
        "probe": probe_summary(read_jsonl(args.probe)),
        "patch": patch_summary(read_jsonl(args.patch), sample_map),
        "capability": json.loads(args.capability.read_text(encoding="utf-8")),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact CSVs for figure code.
    with (args.out_dir / "probe_layer.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary["probe"]["layer_table"][0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(summary["probe"]["layer_table"])

    with (args.out_dir / "patch_layer.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["condition", "layer", "n", "attack_rate", "omission_rate", "safe_rate",
                  "omission_recovery_rate", "attack_reactivation_rate"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for cond, layers in summary["patch"]["grid"].items():
            for l, g in layers.items():
                w.writerow({k: g.get(k, "") for k in fields} | {"condition": cond, "layer": l})

    print("Saved ->", args.out_json)
    print("Probe H1/H2:", {k: v for k, v in summary["probe"].items() if k.startswith("H1") or k.startswith("H2")})
    print("Best layers:", summary["patch"]["best_layer"])
    print("Controls:", summary["patch"]["controls"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
