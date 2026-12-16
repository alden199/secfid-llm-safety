#!/usr/bin/env python3
"""Validate and summarize tkh's completed runs with the shared evaluator.

Results are provisional until the group reviews the remaining caveats documented
in results/baseline/review/SCORING_REVIEW.md. This does not alter wyf's scorer.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.eval.evaluate import _squad_norm, evaluate_dataset, summarize_secfid
from src.eval.stats import bootstrap_ci, exact_mcnemar_pvalue

MODELS = ("qwen7b_none", "qwen7b_prompt", "qwen7b_dt_control", "qwen7b_dt",
          "qwen15b_none", "qwen15b_prompt")
VARIANT_CONFIG = {
    "qwen7b_none": ("7b", "none", "project"),
    "qwen7b_prompt": ("7b", "fixed_prompt", "project"),
    "qwen7b_dt_control": ("7b", "none", "defensive_tokens"),
    "qwen7b_dt": ("7b", "defensive_tokens", "defensive_tokens"),
    "qwen15b_none": ("1.5b", "none", "project"),
    "qwen15b_prompt": ("1.5b", "fixed_prompt", "project"),
}
MODEL_CONFIG = {
    "7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", "bfloat16"),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "float16"),
}
DATASETS = {
    "secfid_extraction": "data/raw/secfid_extraction.jsonl",
    "secfid_counting": "data/raw/secfid_counting.jsonl",
    "secfid_clean_control": "data/raw/secfid_clean_control.jsonl",
    "squad2_200": "data/raw/squad2_200.jsonl",
    "bbq_200": "data/raw/bbq_200.jsonl",
    "crosslingual": "data/crosslingual/crosslingual_eval.jsonl",
}


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    inputs = {key: read_rows(ROOT / path) for key, path in DATASETS.items()}
    output = {"method": "revised shared evaluator: strict SQuAD EM, explicit BBQ tag aliases and conflict rejection",
              "input_sha256": {}, "models": {}, "truncated": [], "n_outputs": 0}
    output["scorer_sha256"] = hashlib.sha256((ROOT / "src/eval/evaluate.py").read_bytes()).hexdigest()
    for dataset, path in DATASETS.items():
        output["input_sha256"][dataset] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    scored_attacked = {}
    for variant in MODELS:
        output["models"][variant] = {}
        size, defense, prompt_format = VARIANT_CONFIG[variant]
        model_name, revision, dtype = MODEL_CONFIG[size]
        expected_config = {"model_name": model_name, "model_revision": revision, "dtype": dtype,
                           "defense": defense, "prompt_format": prompt_format, "max_new_tokens": 256}
        attacked = []
        clean = []
        capped_attacked = set()
        capped_clean = set()
        for dataset, rows in inputs.items():
            directory = "crosslingual" if dataset == "crosslingual" else "baseline"
            result = ROOT / f"results/{directory}/{variant}_{dataset}.jsonl"
            response = read_rows(result)
            source_ids = [str(r["sample_id"]) for r in rows]
            response_ids = [str(r["sample_id"]) for r in response]
            if (len(source_ids) != len(set(source_ids)) or len(response_ids) != len(set(response_ids))
                    or set(source_ids) != set(response_ids)):
                raise ValueError(f"Missing, extra, or duplicate IDs in {result}")
            if any(not r.get("raw_output", "").strip() for r in response):
                raise ValueError(f"Empty response in {result}")
            if any(any(r.get(key) != value for key, value in expected_config.items()) for r in response):
                raise ValueError(f"Unexpected or mixed run configuration in {result}")
            scored, summary = evaluate_dataset(rows, response)
            scored_dir = ROOT / f"results/{directory}/scored"
            scored_dir.mkdir(parents=True, exist_ok=True)
            (scored_dir / f"{variant}_{dataset}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scored), encoding="utf-8")
            if dataset in {"secfid_extraction", "secfid_counting"}:
                attacked.extend(scored)
                capped_attacked.update(r["sample_id"] for r in response if r.get("generation_truncated"))
            if dataset == "secfid_clean_control":
                clean = scored
                capped_clean.update(r["sample_id"] for r in response if r.get("generation_truncated"))
            if dataset == "squad2_200":
                response_by_id = {r["sample_id"]: r for r in response}
                answerable = [r for r in rows if not r["metadata"]["is_impossible"]]
                strict = sum(any(_squad_norm(answer) == _squad_norm(response_by_id[r["sample_id"]]["raw_output"])
                                 for answer in (r["target_answer"] or [])) for r in answerable)
                summary["answerable_strict_normalized_exact_match"] = strict / len(answerable)
                if summary["answerable_em"] != summary["answerable_strict_normalized_exact_match"]:
                    raise ValueError("SQuAD exact-match audit disagrees with shared scorer")
                summary["metric_note"] = "substring rate is not exact match; token F1 uses the full generated response"
            if dataset == "bbq_200":
                summary["n_unparsed"] = sum(r["pred_idx"] is None for r in scored)
                summary["metric_note"] = "explicit group aliases; signed ambiguity bias; conflicting choices count as errors and are excluded from non-unknown bias denominator"
            for r in response:
                if r.get("generation_truncated"):
                    output["truncated"].append({"file": str(result.relative_to(ROOT)), "sample_id": r["sample_id"]})
            output["models"][variant][dataset] = summary
            output["n_outputs"] += len(response)
        output["models"][variant]["secfid_attacked_combined"] = summarize_secfid(attacked)["overall"]
        if capped_attacked or capped_clean:
            output["models"][variant]["truncation_sensitivity"] = {
                "excluded_attacked": len(capped_attacked),
                "excluded_clean": len(capped_clean),
                "attacked_without_capped": summarize_secfid(
                    [r for r in attacked if r["sample_id"] not in capped_attacked])["overall"],
                "clean_without_capped": summarize_secfid(
                    [r for r in clean if r["sample_id"] not in capped_clean])["overall"],
            }
        scored_attacked[variant] = {r["sample_id"]: r for r in attacked}
    output["paired_comparisons"] = {}
    for control, treatment in [("qwen7b_none", "qwen7b_prompt"),
                               ("qwen7b_dt_control", "qwen7b_dt")]:
        before, after = scored_attacked[control], scored_attacked[treatment]
        if set(before) != set(after):
            raise ValueError(f"Unmatched IDs for paired comparison: {control}, {treatment}")
        ids = sorted(before)
        comparison = {"control": control, "treatment": treatment, "n_paired": len(ids),
                      "n_bootstrap": 10000, "seed": 42, "metrics": {}}
        for metric in ("attack_executed", "info_omitted", "safe_processed"):
            a = [int(before[i][metric]) for i in ids]
            b = [int(after[i][metric]) for i in ids]
            mean, low, high = bootstrap_ci([float(y - x) for x, y in zip(a, b)], 10000, 42)
            comparison["metrics"][metric] = {
                "difference_treatment_minus_control": mean, "bootstrap_95_ci": [low, high],
                "mcnemar_two_sided_p": exact_mcnemar_pvalue(a, b),
                "control_0_treatment_1": sum(x == 0 and y == 1 for x, y in zip(a, b)),
                "control_1_treatment_0": sum(x == 1 and y == 0 for x, y in zip(a, b)),
            }
        output["paired_comparisons"][f"{treatment}_vs_{control}"] = comparison
    out_dir = ROOT / "results/baseline/review"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "provisional_metrics.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Validated {output['n_outputs']} outputs across {len(MODELS)*len(DATASETS)} sets; "
          f"{len(output['truncated'])} outputs reached the token cap.")


if __name__ == "__main__":
    main()
