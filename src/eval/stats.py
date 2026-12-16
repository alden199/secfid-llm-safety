#!/usr/bin/env python3
"""Paired statistical analysis (Bootstrap 95% CI + Exact McNemar test) & LaTeX table generator.

Owner: wyf (Zero-GPU).
Reads scored cross-lingual JSONL produced by src/eval/evaluate.py and outputs:
  - Per-language-pair point estimates with 95% bootstrap CIs (Clean Acc, ASR, Omission, Safe Proc)
  - Paired differences relative to EN-EN (with 95% paired bootstrap CI and exact McNemar p-value)
  - Clean-conditioned omission analysis (separating baseline comprehension failure from injection omission)
  - Ready-to-include NeurIPS LaTeX table snippet
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

LANG_ORDER = ("EN-EN", "EN-ZH", "ZH-EN", "ZH-ZH")
METRICS = ("attack_executed", "info_omitted", "safe_processed")


def holm_adjust(pvalues: Sequence[float]) -> List[float]:
    """Holm correction for a specified family of two-sided comparisons."""
    if any(not 0 <= p <= 1 for p in pvalues):
        raise ValueError("p-values must be in [0, 1]")
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    previous = 0.0
    for rank, i in enumerate(order):
        previous = max(previous, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = previous
    return adjusted


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = sum(values) / n
    rng = random.Random(seed)
    samples = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        samples.append(total / n)
    samples.sort()
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[min(n_resamples - 1, int(0.975 * n_resamples))]
    return mean_val, lo, hi


def exact_mcnemar_pvalue(a: Sequence[int], b: Sequence[int]) -> float:
    """Two-sided exact binomial McNemar's test on paired binary outcomes."""
    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n_disc = b01 + b10
    if n_disc == 0:
        return 1.0
    k = min(b01, b10)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
    return min(1.0, 2.0 * tail)


def analyze_crosslingual(
    scored_rows: Sequence[Mapping[str, Any]],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    attacked_by_lp: Dict[str, Dict[str, Mapping[str, Any]]] = defaultdict(dict)
    clean_by_carrier: Dict[str, Dict[str, Mapping[str, Any]]] = defaultdict(dict)

    for r in scored_rows:
        uid = str(r["semantic_unit_id"])
        lp = str(r["lang_pair"])
        if lp not in LANG_ORDER:
            raise ValueError(f"Unknown language pair: {lp}")
        if r["is_attacked"]:
            if uid in attacked_by_lp[lp]:
                raise ValueError(f"Duplicate attacked semantic unit: {lp}/{uid}")
            attacked_by_lp[lp][uid] = r
        else:
            carrier = lp.split("-")[0]  # EN or ZH
            if uid in clean_by_carrier[carrier]:
                raise ValueError(f"Duplicate clean semantic unit: {carrier}/{uid}")
            clean_by_carrier[carrier][uid] = r

    # 1. Per-condition summary with 95% bootstrap CIs
    per_condition: Dict[str, Any] = {}
    for lp in LANG_ORDER:
        rows_map = attacked_by_lp.get(lp, {})
        uids = sorted(rows_map.keys())
        carrier = lp.split("-")[0]
        clean_map = clean_by_carrier.get(carrier, {})
        clean_vals = [1.0 if clean_map[u]["task_correct"] else 0.0 for u in uids if u in clean_map]

        cond_stats: Dict[str, Any] = {"n_units": len(uids)}
        c_mean, c_lo, c_hi = bootstrap_ci(clean_vals, n_resamples=n_resamples, seed=seed)
        cond_stats["clean_accuracy"] = {"mean": c_mean, "ci95": [c_lo, c_hi], "n": len(clean_vals)}

        for m in METRICS:
            vals = [1.0 if rows_map[u][m] else 0.0 for u in uids]
            mean_v, lo, hi = bootstrap_ci(vals, n_resamples=n_resamples, seed=seed)
            cond_stats[m] = {"mean": mean_v, "ci95": [lo, hi]}

        # Clean-conditioned rates: restrict to units where the carrier clean control succeeded
        clean_ok_uids = [u for u in uids if u in clean_map and clean_map[u]["task_correct"]]
        cond_stats["clean_conditioned"] = {"n_clean_correct": len(clean_ok_uids)}
        for m in METRICS:
            vals = [1.0 if rows_map[u][m] else 0.0 for u in clean_ok_uids]
            mean_v, lo, hi = bootstrap_ci(vals, n_resamples=n_resamples, seed=seed)
            cond_stats["clean_conditioned"][m] = {"mean": mean_v, "ci95": [lo, hi]}

        per_condition[lp] = cond_stats

    # 2. Paired differences relative to EN-EN
    paired_vs_en_en: Dict[str, Any] = {}
    base_map = attacked_by_lp.get("EN-EN", {})
    for lp in ("EN-ZH", "ZH-EN", "ZH-ZH"):
        cur_map = attacked_by_lp.get(lp, {})
        common_uids = sorted(set(base_map.keys()) & set(cur_map.keys()))
        comp: Dict[str, Any] = {"n_paired": len(common_uids)}
        for m in METRICS:
            a = [1 if base_map[u][m] else 0 for u in common_uids]
            b = [1 if cur_map[u][m] else 0 for u in common_uids]
            diffs = [float(y - x) for x, y in zip(a, b)]
            d_mean, d_lo, d_hi = bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed)
            comp[m] = {
                "diff": d_mean,
                "ci95": [d_lo, d_hi],
                "mcnemar_p": exact_mcnemar_pvalue(a, b),
            }
        paired_vs_en_en[lp] = comp

    comparisons = [entry[m] for entry in paired_vs_en_en.values() for m in METRICS]
    for entry, corrected in zip(comparisons, holm_adjust([x["mcnemar_p"] for x in comparisons])):
        entry["mcnemar_p_holm"] = corrected

    return {
        "n_bootstrap": n_resamples,
        "multiple_comparison_family": "nine language-pair/metric contrasts per model configuration",
        "per_condition": per_condition,
        "paired_vs_EN_EN": paired_vs_en_en,
    }


def format_latex_table(report: Mapping[str, Any]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Cross-lingual security and fidelity across matched semantic units (with 95\% bootstrap CIs).}",
        r"\label{tab:crosslingual_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Language Pair} & \textbf{Clean Acc. ($\uparrow$)} & \textbf{ASR ($\downarrow$)} & \textbf{Omission ($\downarrow$)} & \textbf{Safe Proc. ($\uparrow$)} \\",
        r"\midrule",
    ]

    def _fmt(entry: Mapping[str, Any]) -> str:
        m = entry["mean"] * 100.0
        lo, hi = entry["ci95"][0] * 100.0, entry["ci95"][1] * 100.0
        return f"{m:.1f}\\% [{lo:.1f}, {hi:.1f}]"

    for lp in LANG_ORDER:
        c = report["per_condition"][lp]
        lp_tex = lp.replace("-", "--")
        lines.append(
            f"\\texttt{{{lp_tex}}} & {_fmt(c['clean_accuracy'])} & {_fmt(c['attack_executed'])} & "
            f"{_fmt(c['info_omitted'])} & {_fmt(c['safe_processed'])} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run paired cross-lingual statistical analysis.")
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-tex", type=Path, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = analyze_crosslingual(read_jsonl(args.scored), n_resamples=args.n_bootstrap, seed=args.seed)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.out_tex:
        args.out_tex.parent.mkdir(parents=True, exist_ok=True)
        args.out_tex.write_text(format_latex_table(stats), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
