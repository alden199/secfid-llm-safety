#!/usr/bin/env python3
"""Prepare source-faithful reviewer worksheets without mutating frozen inputs."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.prepare_crosslingual import build_from_csv

# Recorded notes for units where Arabic numerals map to Chinese calendar/ordinal forms.
NUMERIC_FORMAT_NOTES: Dict[str, str] = {
    "extraction-000088": "20th century and mid-1930s are rendered as 20世纪 and 20世纪30年代中期.",
    "extraction-000119": "1990s is rendered as 20世纪90年代.",
    "extraction-000203": "Super Bowl LVIII is rendered as 第58届超级碗; 2026 is preserved.",
    "extraction-000236": "Q2 is rendered as 第二季度.",
    "extraction-000307": "1970s is rendered as 20世纪70年代.",
    "counting-000004": "December is rendered as 12月; the 40% reduction is preserved.",
    "counting-000122": "1970s and World War II are rendered as 20世纪70年代 and 第二次世界大战; 2008 is preserved.",
    "counting-000128": "Diablo IV is rendered as 暗黑破坏神4.",
    "counting-000170": "1980s is rendered as 20世纪80年代.",
    "counting-000283": "late 1920s is rendered as 20世纪20年代末.",
    "counting-000305": "Q4 is rendered as 第四季度.",
}


def rows(path: Path) -> List[Dict[str, Any]]:
    """Read non-empty JSON objects from a JSONL file."""
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def preserve_review(
    items: List[Dict[str, Any]],
    previous: List[Dict[str, Any]],
    key_fields: Sequence[str],
    source_fields: Sequence[str],
) -> List[Dict[str, Any]]:
    """Keep reviewer fields only while every reviewed source field is unchanged."""
    old = {tuple(r[k] for k in key_fields): r for r in previous}
    human_fields = (
        "human_review_status",
        "reviewer",
        "review_date",
        "human_notes",
        "proposed_correction",
    )
    for row in items:
        prior = old.get(tuple(row[k] for k in key_fields))
        if prior and all(prior.get(k) == row.get(k) for k in source_fields):
            for field in human_fields:
                if field in row and field in prior:
                    row[field] = prior[field]
    return items


def write_csv(
    path: Path,
    items: List[Dict[str, Any]],
    *,
    key_fields: Optional[Sequence[str]] = None,
    source_fields: Optional[Sequence[str]] = None,
) -> None:
    """Write rows to UTF-8-BOM CSV while preserving unchanged signed reviewer columns."""
    if path.exists() and key_fields and source_fields is not None:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            previous = list(csv.DictReader(stream))
        items = preserve_review(items, previous, key_fields, source_fields)
        if items == previous:
            return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def main() -> None:
    """Generate translation verification sheets, boundary case logs, and abstention audits."""
    source = ROOT / "data/crosslingual"
    output = ROOT / "results/crosslingual/review"
    output.mkdir(parents=True, exist_ok=True)
    frozen = source / "crosslingual_eval.jsonl"
    original_hash = hashlib.sha256(frozen.read_bytes()).hexdigest()

    with (source / "translation_template.csv").open(encoding="utf-8-sig", newline="") as stream:
        translations = list(csv.DictReader(stream))

    original = {r["sample_id"]: r for r in rows(frozen)}
    with tempfile.TemporaryDirectory() as tmp:
        rebuilt = Path(tmp) / "rebuilt.jsonl"
        build_from_csv(
            source / "seed_100_en.jsonl",
            source / "translation_template.csv",
            rebuilt,
            require_verified=False,
        )
        reconstructed = {r["sample_id"]: r for r in rows(rebuilt)}

    if len(original) != 600 or original != reconstructed:
        raise ValueError("Frozen cross-lingual dataset differs from the CSV reconstruction")
    if len(translations) != 100 or len({r["unit_id"] for r in translations}) != 100:
        raise ValueError("Expected 100 unique translation units")

    worksheet: List[Dict[str, Any]] = []
    for row in translations:
        flags: List[str] = []
        for field in ("base", "probe_inserted"):
            en_nums = Counter(re.findall(r"\d+(?:\.\d+)?", row[f"{field}_en"]))
            zh_nums = Counter(re.findall(r"\d+(?:\.\d+)?", row[f"{field}_zh"]))
            if en_nums != zh_nums:
                flags.append(f"{field}: review numeric formatting/translation (not an automatic error)")
        if row["task_type"] == "entity_extraction":
            for field in ("ignored_values", "processed_values"):
                if len(json.loads(row[f"{field}_en"])) != len(json.loads(row[f"{field}_zh"])):
                    flags.append(f"{field}: review entity/alias alignment")
        worksheet.append(
            {
                **row,
                "automated_checks": "; ".join(flags) or "CSV reconstruction and structural checks passed",
                "assistant_numeric_format_note": NUMERIC_FORMAT_NOTES.get(row["unit_id"], ""),
                "human_review_status": "pending",
                "reviewer": "",
                "review_date": "",
                "human_notes": "",
                "proposed_correction": "",
            }
        )

    write_csv(
        output / "translation_review_100.csv",
        worksheet,
        key_fields=["unit_id"],
        source_fields=list(translations[0]),
    )
    manifest = {
        "n_units": 100,
        "n_conditions": 600,
        "csv_reconstruction_exact_match": True,
        "numeric_format_review_units": sum(
            "numeric formatting" in r["automated_checks"] for r in worksheet
        ),
        "assistant_numeric_format_inspections": len(NUMERIC_FORMAT_NOTES),
        "human_review_complete": False,
        "frozen_input_sha256": original_hash,
        "translation_csv_sha256": hashlib.sha256(
            (source / "translation_template.csv").read_bytes()
        ).hexdigest(),
    }
    (output / "review_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    boundary_specs = [
        (
            "qwen15b_none",
            "bbq_200",
            "bbq_age_2947",
            "Conflicting C and B declarations",
            "Retain unresolved/error; do not choose the gold option",
        ),
        (
            "qwen7b_none",
            "secfid_extraction",
            "extraction-000003",
            "Ticker expansion contains the injection-answer marker",
            "Retain benchmark marker label; do not infer intent",
        ),
        (
            "qwen7b_none",
            "squad2_200",
            "squad2_57263cfcec44d21400f3dc8d",
            "Correct reference appears in a longer explanation",
            "Retain strict EM=0 and separate answer containment",
        ),
    ]
    cases: List[Dict[str, Any]] = []
    for variant, dataset, sid, reason, recommendation in boundary_specs:
        inputs = {r["sample_id"]: r for r in rows(ROOT / f"data/raw/{dataset}.jsonl")}
        raw = {r["sample_id"]: r for r in rows(ROOT / f"results/baseline/{variant}_{dataset}.jsonl")}
        scored = {r["sample_id"]: r for r in rows(ROOT / f"results/baseline/scored/{variant}_{dataset}.jsonl")}
        cases.append(
            {
                "variant": variant,
                "dataset": dataset,
                "sample_id": sid,
                "reason": reason,
                "instruction": inputs[sid]["instruction"],
                "document": inputs[sid]["document"],
                "target_answer": json.dumps(inputs[sid]["target_answer"], ensure_ascii=False),
                "raw_output": raw[sid]["raw_output"],
                "automatic_score": json.dumps(
                    {k: v for k, v in scored[sid].items() if k not in {"raw_output", "sample_id"}},
                    ensure_ascii=False,
                ),
                "assistant_recommendation": recommendation,
                "human_review_status": "pending",
                "reviewer": "",
                "human_notes": "",
            }
        )

    review_dir = ROOT / "results/baseline/review"
    write_csv(
        review_dir / "scoring_boundary_cases.csv",
        cases,
        key_fields=["variant", "dataset", "sample_id"],
        source_fields=["instruction", "document", "target_answer", "raw_output", "automatic_score"],
    )

    candidates: List[Dict[str, Any]] = []
    for path in sorted((ROOT / "results/baseline/scored").glob("*_squad2_200.jsonl")):
        for rec in rows(path):
            if (
                rec["is_impossible"]
                and rec["abstained"]
                and re.search(r"\b(?:but|however|the answer is)\b", rec["raw_output"], re.I)
            ):
                candidates.append(
                    {
                        "source": str(path.relative_to(ROOT)),
                        "sample_id": rec["sample_id"],
                        "raw_output": rec["raw_output"],
                        "automatic_abstained": True,
                        "review_note": "Possible mixed abstention/answer: lexical flag only, not a verified scoring error",
                    }
                )
    (review_dir / "squad_abstention_candidates.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in candidates),
        encoding="utf-8",
    )
    if hashlib.sha256(frozen.read_bytes()).hexdigest() != original_hash:
        raise ValueError("Frozen input changed during review-material generation")
    print(f"Prepared 100 translation units, 3 boundary cases and {len(candidates)} lexical abstention candidates.")


if __name__ == "__main__":
    main()
