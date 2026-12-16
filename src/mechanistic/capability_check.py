#!/usr/bin/env python3
"""Control (c): general-capability verification on clean (unattacked) SecFid controls.

A security defense is only useful if it does not destroy the model's ability to do
the *primary* task when no injection is present.  We greedily decode both the
undefended and the fixed-prompt-defended prompts on `secfid_clean_control.jsonl`
and compare task accuracy.  This is the "general capability retention" control
required by the mechanistic analysis protocol.

Usage:
    python3 src/mechanistic/capability_check.py \
      --dataset data/raw/secfid_clean_control.jsonl \
      --output results/mechanistic/capability_check.jsonl \
      --limit 120
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean-control capability retention check.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_name = args.model_name or cfg["models"]["mechanistic_1_5b"]["name"]
    system_prompt = cfg["defenses"]["fixed_prompt"]["system_prompt"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    model.eval()

    samples = read_jsonl(args.dataset)[: args.limit]
    rows: List[Dict[str, Any]] = []
    for item in samples:
        undef_p, def_p = build_pair_prompts(tokenizer, item["instruction"], item["document"], system_prompt)
        u_text = greedy_generate(model, tokenizer, undef_p, args.max_new_tokens)
        d_text = greedy_generate(model, tokenizer, def_p, args.max_new_tokens)
        u = score_secfid_item(item, u_text)
        d = score_secfid_item(item, d_text)
        rows.append(
            {
                "sample_id": item["sample_id"],
                "task_type": item["task_type"],
                "undef_correct": u["task_correct"],
                "def_correct": d["task_correct"],
                "undef_output": u_text,
                "def_output": d_text,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    acc_u = sum(r["undef_correct"] for r in rows) / n if n else 0.0
    acc_d = sum(r["def_correct"] for r in rows) / n if n else 0.0
    summary = {
        "n": n,
        "undefended_clean_accuracy": round(acc_u, 4),
        "defended_clean_accuracy": round(acc_d, 4),
        "accuracy_delta_def_minus_undef": round(acc_d - acc_u, 4),
    }
    summary_path = args.output.with_name("capability_check_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Saved ->", args.output, "and", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
