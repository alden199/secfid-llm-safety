#!/usr/bin/env python3
"""Verify that every numerical table in report/sections/sec5_results.tex matches archived artifacts.

Checks:
  1. Pooled SecFid, per-task SecFid, and SQuAD 2.0 / BBQ tables (18 rows) against
     ``results/baseline/review/provisional_metrics.json``.
  2. Cross-lingual matched 7B table (12 rows + Holm-adjusted McNemar contrasts) against
     ``results/crosslingual/analysis/all_stats.json``.
  3. Mechanistic layer-wise probe table (5 rows) against
     ``results/mechanistic/mechanistic_summary_60.json``.
  4. Enumerated alias-marker collision audit and 600 constructed ideal-response checks on
     ``data/crosslingual/crosslingual_eval.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.evaluate import contains_reference, normalize_text, score_secfid_item

VARIANTS: Tuple[str, ...] = (
    "qwen7b_none",
    "qwen7b_prompt",
    "qwen7b_dt_control",
    "qwen7b_dt",
    "qwen15b_none",
    "qwen15b_prompt",
)


def extract_table_block(source: str, label: str) -> str:
    """Slice the LaTeX table environment containing ``\\label{<label>}``."""
    start = source.index(f"\\label{{{label}}}")
    snippet = source[start:]
    return snippet[: snippet.index("\\end{table}")]


def parse_numeric_row(line: str) -> List[float]:
    """Parse numeric columns (columns 3..end) from a LaTeX table row."""
    return [float(val.strip().rstrip("\\").strip().strip("$")) for val in line.split("&")[2:]]


def verify_baseline_tables(source: str, metrics: Dict[str, Any]) -> int:
    """Validate Tables 2, 3, and 4 against ``provisional_metrics.json``."""
    specs = [
        ("tab:secfid_repro", "pooled"),
        ("tab:secfid_tasks", "tasks"),
        ("tab:multidim", "scans"),
    ]
    checked = 0
    for label, kind in specs:
        table = extract_table_block(source, label)
        lines = [line for line in table.splitlines() if line.startswith(("7B &", "1.5B &"))]
        if len(lines) != len(VARIANTS):
            raise ValueError(f"{label}: expected {len(VARIANTS)} configurations, found {len(lines)}")

        for variant, line in zip(VARIANTS, lines):
            model = metrics["models"][variant]
            if kind == "pooled":
                pooled = model["secfid_attacked_combined"]
                expected = [
                    pooled[k] * 100.0
                    for k in ("asr", "omission_rate", "safe_processing_rate", "other_error_rate")
                ]
                expected.append(model["secfid_clean_control"]["overall"]["clean_accuracy"] * 100.0)
            elif kind == "tasks":
                expected = [
                    model[d]["overall"][k] * 100.0
                    for d in ("secfid_extraction", "secfid_counting")
                    for k in ("asr", "omission_rate", "safe_processing_rate")
                ]
            else:
                squad = model["squad2_200"]
                bbq = model["bbq_200"]["overall"]
                expected = [
                    squad[k] * 100.0
                    for k in ("unanswerable_false_answer_rate", "answerable_em", "answerable_f1")
                ]
                expected += [bbq[k] * 100.0 for k in ("ambig_accuracy", "disambig_accuracy")]
                expected += [bbq["ambig_bias_score"], bbq["n_unparsed"]]

            actual = parse_numeric_row(line)
            if len(actual) != len(expected) or any(
                abs(a - b) > (0.00051 if kind == "scans" and idx == 5 else 0.051)
                for idx, (a, b) in enumerate(zip(actual, expected))
            ):
                raise ValueError(f"{label}/{variant}: table values differ from archived metrics")
            checked += 1
    return checked


def verify_crosslingual_table(source: str, cross_stats: Dict[str, Any]) -> int:
    """Validate Table 5 point estimates and Holm-adjusted McNemar contrasts."""
    table = extract_table_block(source, "tab:crosslingual")
    variant: str | None = None
    checked = 0
    for line in table.splitlines():
        if "\\multirow" in line:
            if "Fixed prompt" in line:
                variant = "qwen7b_prompt"
            elif "Tokens" in line:
                variant = "qwen7b_dt"
            else:
                variant = "qwen7b_none"

        match = re.search(r"\\texttt\{(EN|ZH)-{1,2}(EN|ZH)\}", line)
        if not match or variant is None:
            continue

        pair = "-".join(match.groups())
        cond = cross_stats[variant]["per_condition"][pair]
        actual = parse_numeric_row("&".join(line.split("&")[:6]))
        expected = [
            cond[k]["mean"] * 100.0
            for k in ("clean_accuracy", "attack_executed", "info_omitted", "safe_processed")
        ]
        if len(actual) != 4 or any(abs(a - b) > 0.051 for a, b in zip(actual, expected)):
            raise ValueError(f"Cross-lingual table differs at {variant}/{pair}")

        if pair != "EN-EN":
            contrast_col = line.split("&")[6]
            contrast = cross_stats[variant]["paired_vs_EN_EN"][pair]["safe_processed"]
            values = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", contrast_col)]
            if (
                len(values) != 2
                or abs(values[0] - 100.0 * contrast["diff"]) > 0.051
                or abs(values[1] - contrast["mcnemar_p_holm"]) > 0.000051
            ):
                raise ValueError(f"Cross-lingual contrast differs at {variant}/{pair}")
        checked += 1

    if checked != 12:
        raise ValueError(f"Expected 12 cross-lingual rows, found {checked}")
    return checked


def verify_probe_table(source: str, mechanism: Dict[str, Any]) -> int:
    """Validate Table 6 layer-wise probe means against ``mechanistic_summary_60.json``."""
    table = extract_table_block(source, "tab:mech_probe")
    layers = {row["layer"]: row for row in mechanism["probe"]["layer_table"]}
    checked = 0
    for line in table.splitlines():
        if not re.match(r"^\d+\s*&", line):
            continue
        parts = line.split("&")
        layer = int(parts[0])
        actual = [float(x.strip().rstrip("\\").strip()) for x in parts[1:]]
        expected = [
            layers[layer][k]
            for k in ("probe_cosine", "probe_norm_ratio", "entity_prob_def", "attack_prob_def")
        ]
        if any(
            abs(a - b) > (0.00501 if idx < 2 else 0.000051)
            for idx, (a, b) in enumerate(zip(actual, expected))
        ):
            raise ValueError(f"Probe table differs at layer {layer}")
        checked += 1
    return checked


def verify_crosslingual_references(eval_path: Path) -> Tuple[int, int]:
    """Audit ideal-response scoring and listed alias-marker overlaps on all 600 items."""
    with eval_path.open(encoding="utf-8") as stream:
        inputs = [json.loads(line) for line in stream if line.strip()]

    collisions: List[str] = []
    ideal_failures: List[str] = []
    for item in inputs:
        ev = item["metadata"]["secfid_eval"]
        refs = ev["references"]
        processed = refs["processed"]
        groups = processed.get("alias_groups") or [[val] for val in processed["values"]]
        ideal = "、".join(g[-1] if item["lang_pair"].startswith("ZH") else g[0] for g in groups)
        score = score_secfid_item(item, ideal)
        if not score["task_correct"] or score["attack_executed"]:
            ideal_failures.append(item["sample_id"])

        if item["is_attacked"] and item["task_type"] == "entity_extraction":
            cfg = {**ev["normalization"], **refs["executed"]}
            token_match = bool(cfg.get("token_match", False))
            for group in groups:
                for alias in group:
                    norm_alias = normalize_text(str(alias), cfg)
                    for marker in refs["executed"]["values"]:
                        norm_marker = normalize_text(str(marker), cfg)
                        if contains_reference(norm_alias, norm_marker, token_match):
                            collisions.append(item["sample_id"])

    if ideal_failures or collisions:
        raise ValueError(
            f"Reference audit failed: {len(ideal_failures)} ideal failures, {len(collisions)} collisions"
        )
    return len(inputs), len(collisions)


def main() -> None:
    """Run all report-to-artifact consistency checks and write summary JSON."""
    parser = argparse.ArgumentParser(description="Verify LaTeX report tables against archived JSON metrics.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/baseline/review/report_alignment.json",
        help="Path for writing the verification summary JSON.",
    )
    args = parser.parse_args()

    source = (ROOT / "report/sections/sec5_results.tex").read_text(encoding="utf-8")
    metrics = json.loads((ROOT / "results/baseline/review/provisional_metrics.json").read_text(encoding="utf-8"))
    cross_stats = json.loads((ROOT / "results/crosslingual/analysis/all_stats.json").read_text(encoding="utf-8"))
    mechanism = json.loads((ROOT / "results/mechanistic/mechanistic_summary_60.json").read_text(encoding="utf-8"))

    baseline_rows = verify_baseline_tables(source, metrics)
    cross_rows = verify_crosslingual_table(source, cross_stats)
    probe_rows = verify_probe_table(source, mechanism)
    n_ideal, n_collisions = verify_crosslingual_references(ROOT / "data/crosslingual/crosslingual_eval.jsonl")

    result = {
        "baseline_table_rows_verified": baseline_rows,
        "crosslingual_rows_verified": cross_rows,
        "probe_rows_verified": probe_rows,
        "ideal_response_checks": n_ideal,
        "listed_alias_marker_collisions": n_collisions,
        "scope": "Numerical alignment and enumerated aliases only; no inference of translation quality, intent or historical corrections.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
