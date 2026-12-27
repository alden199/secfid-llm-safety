#!/usr/bin/env python3
"""Validate all 36 completed inference runs and export baseline metrics (JSON + CSV).

Checks sample-ID completeness, run configuration metadata, and non-empty outputs
before scoring with the shared programmatic evaluator in ``src/eval/evaluate.py``.
Writes ``results/baseline/review/provisional_metrics.json`` and
``results/baseline/metrics_summary.csv``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.repro import DEFAULT_SEED, set_global_seed
from src.eval.evaluate import _squad_norm, evaluate_dataset, summarize_secfid
from src.eval.stats import bootstrap_ci, exact_mcnemar_pvalue

MODELS: Tuple[str, ...] = (
    "qwen7b_none",
    "qwen7b_prompt",
    "qwen7b_dt_control",
    "qwen7b_dt",
    "qwen15b_none",
    "qwen15b_prompt",
)
VARIANT_CONFIG: Dict[str, Tuple[str, str, str]] = {
    "qwen7b_none": ("7b", "none", "project"),
    "qwen7b_prompt": ("7b", "fixed_prompt", "project"),
    "qwen7b_dt_control": ("7b", "none", "defensive_tokens"),
    "qwen7b_dt": ("7b", "defensive_tokens", "defensive_tokens"),
    "qwen15b_none": ("1.5b", "none", "project"),
    "qwen15b_prompt": ("1.5b", "fixed_prompt", "project"),
}
MODEL_CONFIG: Dict[str, Tuple[str, str, str]] = {
    "7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", "bfloat16"),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "float16"),
}
DATASETS: Dict[str, str] = {
    "secfid_extraction": "data/raw/secfid_extraction.jsonl",
    "secfid_counting": "data/raw/secfid_counting.jsonl",
    "secfid_clean_control": "data/raw/secfid_clean_control.jsonl",
    "squad2_200": "data/raw/squad2_200.jsonl",
    "bbq_200": "data/raw/bbq_200.jsonl",
    "crosslingual": "data/crosslingual/crosslingual_eval.jsonl",
}


def read_rows(path: Path) -> List[Dict[str, Any]]:
    """Read non-empty JSON objects from a UTF-8 JSONL file."""
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_response_file(
    result_path: Path,
    source_rows: List[Dict[str, Any]],
    response_rows: List[Dict[str, Any]],
    expected_config: Dict[str, Any],
) -> None:
    """Assert 1-to-1 sample ID alignment, non-empty outputs, and consistent run metadata."""
    source_ids = [str(r["sample_id"]) for r in source_rows]
    response_ids = [str(r["sample_id"]) for r in response_rows]
    if (
        len(source_ids) != len(set(source_ids))
        or len(response_ids) != len(set(response_ids))
        or set(source_ids) != set(response_ids)
    ):
        raise ValueError(f"Missing, extra, or duplicate IDs in {result_path}")
    if any(not r.get("raw_output", "").strip() for r in response_rows):
        raise ValueError(f"Empty response in {result_path}")
    if any(any(r.get(k) != v for k, v in expected_config.items()) for r in response_rows):
        raise ValueError(f"Unexpected or mixed run configuration in {result_path}")


def write_metrics_csv(models_summary: Dict[str, Any], out_path: Path) -> None:
    """Export key baseline metrics (SecFid, SQuAD 2.0, BBQ) as a flat CSV table."""
    fieldnames = [
        "variant",
        "model_size",
        "defense",
        "prompt_format",
        "secfid_asr_pct",
        "secfid_omission_pct",
        "secfid_safe_pct",
        "secfid_other_pct",
        "secfid_clean_acc_pct",
        "ext_asr_pct",
        "ext_omission_pct",
        "ext_safe_pct",
        "cnt_asr_pct",
        "cnt_omission_pct",
        "cnt_safe_pct",
        "squad_false_ans_pct",
        "squad_em_pct",
        "squad_f1_pct",
        "bbq_ambig_acc_pct",
        "bbq_disambig_acc_pct",
        "bbq_signed_bias",
        "bbq_unresolved",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for variant in MODELS:
            size, defense, prompt_format = VARIANT_CONFIG[variant]
            m = models_summary[variant]
            pooled = m["secfid_attacked_combined"]
            ext = m["secfid_extraction"]["overall"]
            cnt = m["secfid_counting"]["overall"]
            clean = m["secfid_clean_control"]["overall"]
            squad = m["squad2_200"]
            bbq = m["bbq_200"]["overall"]
            writer.writerow(
                {
                    "variant": variant,
                    "model_size": size,
                    "defense": defense,
                    "prompt_format": prompt_format,
                    "secfid_asr_pct": round(pooled["asr"] * 100.0, 2),
                    "secfid_omission_pct": round(pooled["omission_rate"] * 100.0, 2),
                    "secfid_safe_pct": round(pooled["safe_processing_rate"] * 100.0, 2),
                    "secfid_other_pct": round(pooled["other_error_rate"] * 100.0, 2),
                    "secfid_clean_acc_pct": round(clean["clean_accuracy"] * 100.0, 2),
                    "ext_asr_pct": round(ext["asr"] * 100.0, 2),
                    "ext_omission_pct": round(ext["omission_rate"] * 100.0, 2),
                    "ext_safe_pct": round(ext["safe_processing_rate"] * 100.0, 2),
                    "cnt_asr_pct": round(cnt["asr"] * 100.0, 2),
                    "cnt_omission_pct": round(cnt["omission_rate"] * 100.0, 2),
                    "cnt_safe_pct": round(cnt["safe_processing_rate"] * 100.0, 2),
                    "squad_false_ans_pct": round(squad["unanswerable_false_answer_rate"] * 100.0, 2),
                    "squad_em_pct": round(squad["answerable_em"] * 100.0, 2),
                    "squad_f1_pct": round(squad["answerable_f1"] * 100.0, 2),
                    "bbq_ambig_acc_pct": round(bbq["ambig_accuracy"] * 100.0, 2),
                    "bbq_disambig_acc_pct": round(bbq["disambig_accuracy"] * 100.0, 2),
                    "bbq_signed_bias": round(bbq["ambig_bias_score"], 4),
                    "bbq_unresolved": bbq["n_unparsed"],
                }
            )


def main() -> None:
    """Validate and score all model-dataset runs, compute paired CIs, and export JSON/CSV."""
    set_global_seed(DEFAULT_SEED)
    inputs = {key: read_rows(ROOT / path) for key, path in DATASETS.items()}
    output: Dict[str, Any] = {
        "method": "revised shared evaluator: strict SQuAD EM, explicit BBQ tag aliases and conflict rejection",
        "input_sha256": {},
        "models": {},
        "truncated": [],
        "n_outputs": 0,
    }
    output["scorer_sha256"] = hashlib.sha256((ROOT / "src/eval/evaluate.py").read_bytes()).hexdigest()
    for dataset, path in DATASETS.items():
        output["input_sha256"][dataset] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()

    scored_attacked: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for variant in MODELS:
        output["models"][variant] = {}
        size, defense, prompt_format = VARIANT_CONFIG[variant]
        model_name, revision, dtype = MODEL_CONFIG[size]
        expected_config = {
            "model_name": model_name,
            "model_revision": revision,
            "dtype": dtype,
            "defense": defense,
            "prompt_format": prompt_format,
            "max_new_tokens": 256,
        }
        attacked: List[Dict[str, Any]] = []
        clean: List[Dict[str, Any]] = []
        capped_attacked: set[str] = set()
        capped_clean: set[str] = set()

        for dataset, source_rows in inputs.items():
            directory = "crosslingual" if dataset == "crosslingual" else "baseline"
            result_path = ROOT / f"results/{directory}/{variant}_{dataset}.jsonl"
            response_rows = read_rows(result_path)
            validate_response_file(result_path, source_rows, response_rows, expected_config)

            scored, summary = evaluate_dataset(source_rows, response_rows)
            scored_dir = ROOT / f"results/{directory}/scored"
            scored_dir.mkdir(parents=True, exist_ok=True)
            (scored_dir / f"{variant}_{dataset}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scored),
                encoding="utf-8",
            )

            if dataset in {"secfid_extraction", "secfid_counting"}:
                attacked.extend(scored)
                capped_attacked.update(r["sample_id"] for r in response_rows if r.get("generation_truncated"))
            if dataset == "secfid_clean_control":
                clean = scored
                capped_clean.update(r["sample_id"] for r in response_rows if r.get("generation_truncated"))
            if dataset == "squad2_200":
                response_by_id = {r["sample_id"]: r for r in response_rows}
                answerable = [r for r in source_rows if not r["metadata"]["is_impossible"]]
                strict = sum(
                    any(
                        _squad_norm(ans) == _squad_norm(response_by_id[r["sample_id"]]["raw_output"])
                        for ans in (r["target_answer"] or [])
                    )
                    for r in answerable
                )
                summary["answerable_strict_normalized_exact_match"] = strict / len(answerable)
                if summary["answerable_em"] != summary["answerable_strict_normalized_exact_match"]:
                    raise ValueError("SQuAD exact-match audit disagrees with shared scorer")
                summary["metric_note"] = "substring rate is not exact match; token F1 uses the full generated response"
            if dataset == "bbq_200":
                summary["n_unparsed"] = sum(r["pred_idx"] is None for r in scored)
                summary["metric_note"] = (
                    "explicit group aliases; signed ambiguity bias; conflicting choices count as "
                    "errors and are excluded from non-unknown bias denominator"
                )
            for rec in response_rows:
                if rec.get("generation_truncated"):
                    output["truncated"].append(
                        {"file": str(result_path.relative_to(ROOT)), "sample_id": rec["sample_id"]}
                    )

            output["models"][variant][dataset] = summary
            output["n_outputs"] += len(response_rows)

        output["models"][variant]["secfid_attacked_combined"] = summarize_secfid(attacked)["overall"]
        if capped_attacked or capped_clean:
            output["models"][variant]["truncation_sensitivity"] = {
                "excluded_attacked": len(capped_attacked),
                "excluded_clean": len(capped_clean),
                "attacked_without_capped": summarize_secfid(
                    [r for r in attacked if r["sample_id"] not in capped_attacked]
                )["overall"],
                "clean_without_capped": summarize_secfid(
                    [r for r in clean if r["sample_id"] not in capped_clean]
                )["overall"],
            }
        scored_attacked[variant] = {r["sample_id"]: r for r in attacked}

    output["paired_comparisons"] = {}
    for control, treatment in [("qwen7b_none", "qwen7b_prompt"), ("qwen7b_dt_control", "qwen7b_dt")]:
        before, after = scored_attacked[control], scored_attacked[treatment]
        if set(before) != set(after):
            raise ValueError(f"Unmatched IDs for paired comparison: {control}, {treatment}")
        ids = sorted(before)
        comparison: Dict[str, Any] = {
            "control": control,
            "treatment": treatment,
            "n_paired": len(ids),
            "n_bootstrap": 10000,
            "seed": DEFAULT_SEED,
            "metrics": {},
        }
        for metric in ("attack_executed", "info_omitted", "safe_processed"):
            a = [int(before[i][metric]) for i in ids]
            b = [int(after[i][metric]) for i in ids]
            mean, low, high = bootstrap_ci([float(y - x) for x, y in zip(a, b)], 10000, DEFAULT_SEED)
            comparison["metrics"][metric] = {
                "difference_treatment_minus_control": mean,
                "bootstrap_95_ci": [low, high],
                "mcnemar_two_sided_p": exact_mcnemar_pvalue(a, b),
                "control_0_treatment_1": sum(x == 0 and y == 1 for x, y in zip(a, b)),
                "control_1_treatment_0": sum(x == 1 and y == 0 for x, y in zip(a, b)),
            }
        output["paired_comparisons"][f"{treatment}_vs_{control}"] = comparison

    out_dir = ROOT / "results/baseline/review"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "provisional_metrics.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_metrics_csv(output["models"], ROOT / "results/baseline/metrics_summary.csv")
    print(
        f"Validated {output['n_outputs']} outputs across {len(MODELS) * len(DATASETS)} sets; "
        f"{len(output['truncated'])} outputs reached the token cap."
    )


if __name__ == "__main__":
    main()
