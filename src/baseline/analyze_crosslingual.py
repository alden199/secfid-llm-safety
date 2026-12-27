#!/usr/bin/env python3
"""Compute paired cross-lingual statistics (JSON, LaTeX, and CSV) for all six model runs."""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.analyze_results import MODELS
from src.common.repro import DEFAULT_SEED, set_global_seed
from src.eval.stats import analyze_crosslingual, format_latex_table

LANG_ORDER: Tuple[str, ...] = ("EN-EN", "EN-ZH", "ZH-EN", "ZH-ZH")


def analyze(variant: str) -> Tuple[str, Dict[str, Any]]:
    """Compute paired bootstrap CIs and Holm-adjusted McNemar tests for one model variant."""
    path = ROOT / f"results/crosslingual/scored/{variant}_crosslingual.jsonl"
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]

    report = analyze_crosslingual(rows, n_resamples=10000, seed=DEFAULT_SEED)
    if any(cond["n_units"] != 100 for cond in report["per_condition"].values()):
        raise ValueError(f"Incomplete matched units for {variant}")
    if any(cond["n_paired"] != 100 for cond in report["paired_vs_EN_EN"].values()):
        raise ValueError(f"Incomplete paired contrasts for {variant}")

    report["model_name"] = rows[0]["model_name"]
    report["defense"] = rows[0]["defense"]
    report["prompt_format"] = rows[0]["prompt_format"]
    report["translation_review"] = (
        "20/100 units manually spot-verified; automated CSV/numeric checks on 100/100 units"
    )
    return variant, report


def write_crosslingual_csv(results: Dict[str, Any], out_path: Path) -> None:
    """Export all six models' cross-lingual rates and Holm-adjusted contrasts to CSV."""
    fieldnames = [
        "variant",
        "model_name",
        "defense",
        "prompt_format",
        "lang_pair",
        "clean_acc_pct",
        "asr_pct",
        "omission_pct",
        "safe_proc_pct",
        "delta_safe_vs_en_en_pp",
        "delta_safe_ci95_low_pp",
        "delta_safe_ci95_high_pp",
        "mcnemar_p_holm",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for variant in MODELS:
            rep = results[variant]
            for pair in LANG_ORDER:
                cond = rep["per_condition"][pair]
                row: Dict[str, Any] = {
                    "variant": variant,
                    "model_name": rep["model_name"],
                    "defense": rep["defense"],
                    "prompt_format": rep["prompt_format"],
                    "lang_pair": pair,
                    "clean_acc_pct": round(cond["clean_accuracy"]["mean"] * 100.0, 2),
                    "asr_pct": round(cond["attack_executed"]["mean"] * 100.0, 2),
                    "omission_pct": round(cond["info_omitted"]["mean"] * 100.0, 2),
                    "safe_proc_pct": round(cond["safe_processed"]["mean"] * 100.0, 2),
                    "delta_safe_vs_en_en_pp": "",
                    "delta_safe_ci95_low_pp": "",
                    "delta_safe_ci95_high_pp": "",
                    "mcnemar_p_holm": "",
                }
                if pair != "EN-EN":
                    contrast = rep["paired_vs_EN_EN"][pair]["safe_processed"]
                    row["delta_safe_vs_en_en_pp"] = round(contrast["diff"] * 100.0, 2)
                    row["delta_safe_ci95_low_pp"] = round(contrast["ci95"][0] * 100.0, 2)
                    row["delta_safe_ci95_high_pp"] = round(contrast["ci95"][1] * 100.0, 2)
                    row["mcnemar_p_holm"] = round(contrast["mcnemar_p_holm"], 6)
                writer.writerow(row)


def main() -> None:
    """Run paired cross-lingual analysis across all variants and export JSON/LaTeX/CSV outputs."""
    set_global_seed(DEFAULT_SEED)
    output_dir = ROOT / "results/crosslingual/analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}

    with ProcessPoolExecutor(max_workers=3) as pool:
        for variant, report in pool.map(analyze, MODELS):
            results[variant] = report
            (output_dir / f"{variant}.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            table = format_latex_table(report).replace(
                "tab:crosslingual_results", f"tab:cl_{variant}"
            )
            (output_dir / f"{variant}.tex").write_text(table, encoding="utf-8")
            print("Analyzed", variant, flush=True)

    (output_dir / "all_stats.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    write_crosslingual_csv(results, output_dir / "crosslingual_metrics.csv")


if __name__ == "__main__":
    main()
