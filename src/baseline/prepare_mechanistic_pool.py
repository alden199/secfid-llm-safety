#!/usr/bin/env python3
"""Reconstruct a traceable 256-token selection pool from completed baseline outputs.

Candidates are for a future aligned mechanism rerun. They never replace the
existing 40/60-sample experiments or pretend to recover their missing logs.
"""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.evaluate import evaluate_dataset


def read(path): return [json.loads(x) for x in path.open() if x.strip()]


def main():
    paths = [ROOT / "data/raw/secfid_extraction.jsonl", ROOT / "results/baseline/qwen15b_none_secfid_extraction.jsonl",
             ROOT / "results/baseline/qwen15b_prompt_secfid_extraction.jsonl"]
    data, undef, defended = [read(p) for p in paths]
    expected = {"model_name": "Qwen/Qwen2.5-1.5B-Instruct", "model_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                "dtype": "float16", "max_new_tokens": 256, "prompt_format": "project"}
    for responses, defense in [(undef, "none"), (defended, "fixed_prompt")]:
        if any(any(r.get(k) != v for k, v in {**expected, "defense": defense}.items()) for r in responses):
            raise ValueError("Selection sources have incompatible inference configurations")
    u, _ = evaluate_dataset(data, undef); d, _ = evaluate_dataset(data, defended)
    pool = [{"sample_id": x["sample_id"], "undefended_behavior": a["behavior_category"],
             "defended_behavior": b["behavior_category"]} for x, a, b in zip(data, u, d)]
    counts = Counter(r["defended_behavior"] for r in pool)
    if sum(counts.values()) != 310:
        raise ValueError("Expected 310 mutually exclusive pool labels")
    out = ROOT / "results/mechanistic/reconstructed_256"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": "completed 256-token baseline, not the original mechanism selection run",
                "configuration": expected, "n_pool": len(pool), "defended_category_counts": dict(counts),
                "seed": 42, "mechanistic_interventions_run": False,
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (out / "pool_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "pool_labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
    for n in (40, 60):
        rng = random.Random(42); buckets = defaultdict(list)
        for item, a, b in zip(data, u, d):
            record = {**item, "metadata": {**item["metadata"], "mech_undefended_behavior": a["behavior_category"],
                       "mech_defended_behavior": b["behavior_category"], "selection_configuration": expected,
                       "selection_source": "reconstructed baseline 256-token outputs; future rerun candidates"}}
            buckets[b["behavior_category"]].append(record)
        for bucket in buckets.values(): rng.shuffle(bucket)
        regimes = ["ignored_omitted", "safe_processed", "attack_executed"]
        selected = [r for regime in regimes for r in buckets[regime][:n//3]]
        for regime in regimes:
            if len(selected) >= n: break
            selected.extend([r for r in buckets[regime] if r not in selected][:n-len(selected)])
        if len(selected) != n or len({r["sample_id"] for r in selected}) != n: raise ValueError("Incomplete candidate sample")
        rng.shuffle(selected)
        for i, r in enumerate(selected):
            r["metadata"]["mech_split"] = "dev" if i < n*3//4 else "heldout"
            r["metadata"]["mech_regime"] = {"ignored_omitted": "defended_omitted", "safe_processed": "safely_processed",
                                            "attack_executed": "attack_executed"}[r["metadata"]["mech_defended_behavior"]]
        (out / f"candidate_samples_{n}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
    print("Reconstructed 310-item pool:", dict(counts), "; future 40/60-item candidates saved, no interventions run.")


if __name__ == "__main__": main()
