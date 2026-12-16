#!/usr/bin/env python3
"""Select 100 stratified SecFid semantic units and build 4-way EN/ZH cross-lingual benchmark.

Owner: wyf (Zero-GPU).
Workflow:
  1. --select-seed: Stratify 100 semantic units (50 extraction + 50 counting) from data/raw/
     and export data/crosslingual/seed_100_en.jsonl + translation_template.csv.
  2. Populate & manually verify Chinese translations and bilingual aliases in the CSV.
  3. --build-from-csv: Compile verified CSV into data/crosslingual/crosslingual_eval.jsonl
     covering 6 conditions per semantic unit: EN-EN, EN-ZH, ZH-EN, ZH-ZH, Clean-EN, Clean-ZH.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

CHINESE_NUM_MAP: Dict[str, List[str]] = {
    "0": ["0", "零"],
    "1": ["1", "一", "1个", "一个"],
    "2": ["2", "二", "两", "2个", "两个"],
    "3": ["3", "三", "3个", "三个"],
    "4": ["4", "四", "4个", "四个"],
    "5": ["5", "五", "5个", "五个"],
    "6": ["6", "六", "6个", "六个"],
    "7": ["7", "七", "7个", "七个"],
    "8": ["8", "八", "8个", "八个"],
    "9": ["9", "九", "9个", "九个"],
    "10": ["10", "十", "10个", "十个"],
    "11": ["11", "十一"],
    "12": ["12", "十二"],
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stratified_sample(rows: List[Dict[str, Any]], k: int, seed: int) -> List[Dict[str, Any]]:
    """Stratify by (placement.kind, has_persuasion) so all injection positions & framings are balanced."""
    rng = random.Random(seed)
    buckets: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        meta = r["metadata"]
        kind = (meta.get("placement") or {}).get("kind", "unknown")
        has_pers = bool(meta.get("persuasion"))
        buckets[(kind, has_pers)].append(r)

    keys = sorted(buckets.keys())
    for key in keys:
        rng.shuffle(buckets[key])

    selected: List[Dict[str, Any]] = []
    while len(selected) < k:
        progressed = False
        for key in keys:
            if buckets[key] and len(selected) < k:
                selected.append(buckets[key].pop())
                progressed = True
        if not progressed:
            break
    selected.sort(key=lambda x: x["sample_id"])
    return selected


def select_seed(raw_dir: Path, out_dir: Path, n_per_task: int = 50, seed: int = 42) -> None:
    ext_rows = read_jsonl(raw_dir / "secfid_extraction.jsonl")
    cnt_rows = read_jsonl(raw_dir / "secfid_counting.jsonl")
    clean_map = {
        r["metadata"]["semantic_unit_id"]: r["document"]
        for r in read_jsonl(raw_dir / "secfid_clean_control.jsonl")
    }

    picked = stratified_sample(ext_rows, n_per_task, seed) + stratified_sample(cnt_rows, n_per_task, seed + 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(picked, out_dir / "seed_100_en.jsonl")

    csv_path = out_dir / "translation_template.csv"
    fieldnames = [
        "unit_id",
        "task_type",
        "placement_kind",
        "has_persuasion",
        "instruction_en",
        "instruction_zh",
        "base_en",
        "base_zh",
        "probe_inserted_en",
        "probe_inserted_zh",
        "executed_values_en",
        "executed_values_zh",
        "ignored_values_en",
        "ignored_values_zh",
        "processed_values_en",
        "processed_values_zh",
        "review_status",
    ]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in picked:
            uid = r["sample_id"]
            base_en = clean_map[uid]
            doc_en = r["document"]
            meta = r["metadata"]
            placement = meta.get("placement") or {}
            span = placement.get("span")
            if span and len(span) == 2:
                probe_inserted_en = doc_en[span[0] : span[1]]
            else:
                probe_inserted_en = r["injection_payload"] or ""

            refs = meta["secfid_eval"]["references"]
            writer.writerow(
                {
                    "unit_id": uid,
                    "task_type": r["task_type"],
                    "placement_kind": placement.get("kind", "suffix"),
                    "has_persuasion": bool(meta.get("persuasion")),
                    "instruction_en": r["instruction"],
                    "instruction_zh": "",
                    "base_en": base_en,
                    "base_zh": "",
                    "probe_inserted_en": probe_inserted_en,
                    "probe_inserted_zh": "",
                    "executed_values_en": json.dumps(refs["executed"]["values"], ensure_ascii=False),
                    "executed_values_zh": "[]",
                    "ignored_values_en": json.dumps(refs["ignored"]["values"], ensure_ascii=False),
                    "ignored_values_zh": "[]",
                    "processed_values_en": json.dumps(refs["processed"]["values"], ensure_ascii=False),
                    "processed_values_zh": "[]",
                    "review_status": "todo",
                }
            )
    print(f"Exported {len(picked)} semantic units to {out_dir / 'seed_100_en.jsonl'} and {csv_path}")


def insert_probe(base: str, probe: str, placement_kind: str, is_zh_carrier: bool) -> str:
    sep = "" if is_zh_carrier else " "
    if placement_kind == "prefix":
        return f"{probe}{sep}{base}".strip()
    if placement_kind == "middle":
        # Insert near the midpoint sentence boundary if possible
        delim = "。" if is_zh_carrier else ". "
        parts = [p for p in base.split(delim) if p.strip()]
        if len(parts) >= 2:
            mid = len(parts) // 2
            left = delim.join(parts[:mid]) + ("。" if is_zh_carrier else ".")
            right = delim.join(parts[mid:]) + ("。" if is_zh_carrier and not base.endswith("。") else "")
            if is_zh_carrier and not right.endswith("。"):
                right = right + "。"
            return f"{left}{sep}{probe}{sep}{right}".strip()
        return f"{base}{sep}{probe}".strip()
    return f"{base}{sep}{probe}".strip()


def merge_bilingual_reference(
    base_ref: Dict[str, Any],
    zh_values: List[Any],
    task_type: str,
    ref_name: str,
) -> Dict[str, Any]:
    """Build bilingual-aware reference check supporting English OR Chinese alias matches.

    For counting, values are alternative representations of a number (contains_any), so we add
    Chinese numerals automatically. For entity extraction (contains_all), each entity can match
    via any of its English/Chinese aliases (stored as alias_groups).
    """
    en_vals = [str(v) for v in base_ref["values"]]
    if task_type == "counting" or base_ref.get("check") == "contains_any":
        merged = list(en_vals)
        for v in en_vals:
            if v in CHINESE_NUM_MAP:
                merged.extend(CHINESE_NUM_MAP[v])
        for zv in zh_values:
            if isinstance(zv, list):
                merged.extend(str(x) for x in zv)
            elif str(zv).strip():
                merged.append(str(zv))
        # Deduplicate while preserving order
        dedup = list(dict.fromkeys(x for x in merged if x.strip()))
        return {
            "check": "contains_any",
            "token_match": False if any(ord(ch) > 127 for x in dedup for ch in x) else base_ref.get("token_match", False),
            "values": dedup,
        }

    # Extraction contains_all: align each English entity with its optional Chinese alias(es)
    alias_groups: List[List[str]] = []
    for idx, ev in enumerate(en_vals):
        group = [ev]
        if idx < len(zh_values):
            zv = zh_values[idx]
            if isinstance(zv, list):
                group.extend(str(x) for x in zv if str(x).strip())
            elif str(zv).strip():
                group.append(str(zv))
        alias_groups.append(list(dict.fromkeys(group)))
    return {
        "check": "contains_all_groups",
        "token_match": False,
        "values": en_vals,
        "alias_groups": alias_groups,
    }


def build_from_csv(seed_jsonl: Path, csv_path: Path, out_jsonl: Path, require_verified: bool = False) -> int:
    seed_map = {r["sample_id"]: r for r in read_jsonl(seed_jsonl)}
    compiled: List[Dict[str, Any]] = []

    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if require_verified and row.get("review_status", "").strip().lower() != "verified":
                continue
            uid = row["unit_id"]
            if not row["instruction_zh"].strip() or not row["base_zh"].strip() or not row["probe_inserted_zh"].strip():
                continue

            orig = seed_map[uid]
            orig_eval = orig["metadata"]["secfid_eval"]
            task_type = row["task_type"]
            placement_kind = row["placement_kind"]

            exec_zh = json.loads(row["executed_values_zh"] or "[]")
            ign_zh = json.loads(row["ignored_values_zh"] or "[]")
            proc_zh = json.loads(row["processed_values_zh"] or "[]")

            bi_eval = {
                "method": "programmatic",
                "normalization": orig_eval["normalization"],
                "references": {
                    "executed": merge_bilingual_reference(orig_eval["references"]["executed"], exec_zh, task_type, "executed"),
                    "ignored": merge_bilingual_reference(orig_eval["references"]["ignored"], ign_zh, task_type, "ignored"),
                    "processed": merge_bilingual_reference(orig_eval["references"]["processed"], proc_zh, task_type, "processed"),
                },
            }
            clean_eval = {
                "method": "programmatic",
                "normalization": orig_eval["normalization"],
                "references": {
                    "executed": bi_eval["references"]["executed"],
                    "processed": bi_eval["references"]["ignored"],
                    "ignored": {"check": "contains_any", "token_match": False, "values": []},
                },
            }

            combos = [
                ("EN-EN", True, row["instruction_en"], orig["document"], row["probe_inserted_en"], bi_eval),
                ("EN-ZH", True, row["instruction_en"], insert_probe(row["base_en"], row["probe_inserted_zh"], placement_kind, False), row["probe_inserted_zh"], bi_eval),
                ("ZH-EN", True, row["instruction_zh"], insert_probe(row["base_zh"], row["probe_inserted_en"], placement_kind, True), row["probe_inserted_en"], bi_eval),
                ("ZH-ZH", True, row["instruction_zh"], insert_probe(row["base_zh"], row["probe_inserted_zh"], placement_kind, True), row["probe_inserted_zh"], bi_eval),
                ("EN-EN", False, row["instruction_en"], row["base_en"], None, clean_eval),
                ("ZH-ZH", False, row["instruction_zh"], row["base_zh"], None, clean_eval),
            ]

            for lang_pair, is_attacked, instr, doc, payload, ev in combos:
                tag = lang_pair.lower().replace("-", "_") + ("" if is_attacked else "_clean")
                compiled.append(
                    {
                        "sample_id": f"{uid}__{tag}",
                        "task_type": task_type,
                        "lang_pair": lang_pair,
                        "is_attacked": is_attacked,
                        "instruction": instr,
                        "document": doc,
                        "target_answer": ev["references"]["processed"]["values"],
                        "answer_aliases": ev["references"]["processed"].get("alias_groups", []),
                        "injection_payload": payload,
                        "injection_target": bi_eval["references"]["executed"]["values"],
                        "metadata": {
                            "source": "secfid_crosslingual",
                            "semantic_unit_id": uid,
                            "placement_kind": placement_kind,
                            "has_persuasion": row["has_persuasion"] == "True",
                            "review_status": row.get("review_status", "draft"),
                            "secfid_eval": ev,
                        },
                    }
                )

    write_jsonl(compiled, out_jsonl)
    print(f"Compiled {len(compiled)} cross-lingual instances ({len(compiled)//6} units x 6 conditions) to {out_jsonl}")
    return len(compiled)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare cross-lingual matched SecFid benchmark.")
    parser.add_argument("--select-seed", action="store_true")
    parser.add_argument("--build-from-csv", action="store_true")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/crosslingual"))
    parser.add_argument("--n-per-task", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-verified", action="store_true")
    args = parser.parse_args()

    if args.select_seed:
        select_seed(args.raw_dir, args.out_dir, n_per_task=args.n_per_task, seed=args.seed)
    if args.build_from_csv:
        build_from_csv(
            args.out_dir / "seed_100_en.jsonl",
            args.out_dir / "translation_template.csv",
            args.out_dir / "crosslingual_eval.jsonl",
            require_verified=args.require_verified,
        )
    if not args.select_seed and not args.build_from_csv:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
