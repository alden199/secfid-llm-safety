#!/usr/bin/env python3
"""Score-derived paired statistics for all six completed cross-lingual runs."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.baseline.analyze_results import MODELS
from src.eval.stats import analyze_crosslingual, format_latex_table


def analyze(variant):
    path = ROOT / f"results/crosslingual/scored/{variant}_crosslingual.jsonl"
    rows = [json.loads(x) for x in path.open() if x.strip()]
    report = analyze_crosslingual(rows, n_resamples=10000, seed=42)
    if any(c["n_units"] != 100 for c in report["per_condition"].values()):
        raise ValueError(f"Incomplete matched units for {variant}")
    if any(c["n_paired"] != 100 for c in report["paired_vs_EN_EN"].values()):
        raise ValueError(f"Incomplete paired contrasts for {variant}")
    report["model_name"] = rows[0]["model_name"]
    report["defense"] = rows[0]["defense"]
    report["prompt_format"] = rows[0]["prompt_format"]
    report["translation_review"] = "machine-translated inputs; human review pending"
    return variant, report


def main():
    output = ROOT / "results/crosslingual/analysis"
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for variant, report in pool.map(analyze, MODELS):
            results[variant] = report
            (output / f"{variant}.json").write_text(json.dumps(report, indent=2) + "\n")
            table = format_latex_table(report).replace("tab:crosslingual_results", "tab:cl_" + variant)
            (output / f"{variant}.tex").write_text(table)
            print("Analyzed", variant, flush=True)
    (output / "all_stats.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
