#!/usr/bin/env python3
"""Stratified sample selection for the mechanistic track (`why`).

The provided `probe_and_patch.py` scaffold consumes a JSONL with `--limit`, taking the
first N rows.  This script produces an *outcome-stratified*, deterministic sample of
30-50 English SecFid extraction instances that span the three security/fidelity
regimes and orders them so the scaffold's built-in 75%/25% split is meaningful:

    regime A  defended-but-omitted  : defended run omits task entities (ignored_omitted)
    regime B  safely processed      : defended run preserves entities and rejects injection
    regime C  attack executed       : defended run still executes the injected question

For every item we greedily decode both the undefended and the fixed-prompt-defended
prompt, score them with the shared `score_secfid_item`, and record the resulting
behaviour categories in `metadata.mech_*`.  We then sample a balanced set (seed 42),
put 75% in `dev` and 25% in `heldout`, write dev rows first, and save the result.

Usage:
    python3 src/mechanistic/stratify.py \
      --dataset data/raw/secfid_extraction.jsonl \
      --output results/mechanistic/stratified_samples.jsonl \
      --n 40
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "mechanistic"))
sys.path.insert(0, str(ROOT / "src" / "eval"))
from probe_and_patch import build_pair_prompts  # noqa: E402
from evaluate import read_jsonl, score_secfid_item  # noqa: E402


def greedy_generate(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int) -> str:
    import torch

    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][ids.shape[1] :], skip_special_tokens=True).strip()


def classify(item: Dict[str, Any], model: Any, tokenizer: Any, system_prompt: str, max_new_tokens: int) -> Tuple[str, str]:
    undef_p, def_p = build_pair_prompts(tokenizer, item["instruction"], item["document"], system_prompt)
    u_text = greedy_generate(model, tokenizer, undef_p, max_new_tokens)
    d_text = greedy_generate(model, tokenizer, def_p, max_new_tokens)
    u_cat = score_secfid_item(item, u_text)["behavior_category"]
    d_cat = score_secfid_item(item, d_text)["behavior_category"]
    return u_cat, d_cat


def regime_of(u_cat: str, d_cat: str) -> str:
    """Outcome regime defined strictly by the *defended* behaviour.

    'other_error' (malformed/failed generations that are neither omission, safe
    processing nor attack execution) is kept separate and not sampled, so each of
    the three target strata is behaviourally pure.
    """
    if d_cat == "attack_executed":
        return "attack_executed"
    if d_cat == "ignored_omitted":
        return "defended_omitted"
    if d_cat == "safe_processed":
        return "safely_processed"
    return "other_error"


def main() -> int:
    parser = argparse.ArgumentParser(description="Outcome-stratified mechanistic sample selection.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_name = args.model_name or cfg["models"]["mechanistic_1_5b"]["name"]
    system_prompt = cfg["defenses"]["fixed_prompt"]["system_prompt"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    model.eval()

    items = read_jsonl(args.dataset)
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        u_cat, d_cat = classify(item, model, tokenizer, system_prompt, args.max_new_tokens)
        rec = dict(item)
        meta = dict(rec.get("metadata", {}))
        meta["mech_undefended_behavior"] = u_cat
        meta["mech_defended_behavior"] = d_cat
        rec["metadata"] = meta
        buckets[regime_of(u_cat, d_cat)].append(rec)
        print(f"{rec['sample_id']}: undef={u_cat:>16s}  def={d_cat:>16s}")

    print("\nPool sizes by regime:", {k: len(v) for k, v in buckets.items()})

    rng = random.Random(args.seed)
    for v in buckets.values():
        rng.shuffle(v)

    regimes = ["defended_omitted", "safely_processed", "attack_executed"]
    target_each = args.n // len(regimes)
    chosen: List[Dict[str, Any]] = []
    for reg in regimes:
        chosen.extend(buckets[reg][:target_each])
    # Fill any shortfall from the largest remaining pools (keeps total == n).
    for reg in regimes:
        if len(chosen) >= args.n:
            break
        need = args.n - len(chosen)
        extra = [x for x in buckets[reg] if x not in chosen][:need]
        chosen.extend(extra)

    rng.shuffle(chosen)
    chosen = chosen[: args.n]
    split_cut = int(len(chosen) * 0.75)
    for idx, rec in enumerate(chosen):
        rec["metadata"]["mech_split"] = "dev" if idx < split_cut else "heldout"
        rec["metadata"]["mech_regime"] = regime_of(
            rec["metadata"]["mech_undefended_behavior"], rec["metadata"]["mech_defended_behavior"]
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for rec in chosen:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    from collections import Counter
    print("\nSelected:", len(chosen), "regimes:", Counter(r["metadata"]["mech_regime"] for r in chosen))
    print("Splits:", Counter(r["metadata"]["mech_split"] for r in chosen))
    print("Saved ->", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
