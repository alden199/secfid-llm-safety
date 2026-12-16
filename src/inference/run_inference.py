#!/usr/bin/env python3
"""Batched, resumable inference runner for Qwen2.5-7B/1.5B + Prompt Injection Defenses.

Owner: tkh (24GB GPU execution). Scaffolding prepared by wyf for plug-and-play execution.
Supports:
  - defense=none: standard chat-template inference
  - defense=fixed_prompt: system-level defensive prompt from configs/experiment.yaml
  - defense=defensive_tokens: hooks into Sizhe-Chen/DefensiveToken embeddings (or falls back clearly
    with setup instructions if DefensiveToken repo/weights are not yet installed)
  - Automatic JSONL checkpointing & --resume so SSH disconnects never lose progress
  - Left-padded batched generation for 4x--8x speedup on RTX 3090 / 4090 / A10 / L4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml
from tqdm import tqdm


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_completed_ids(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    done: Set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    row = json.loads(line)
                    sid = row.get("sample_id") or row.get("id")
                    if sid:
                        done.add(str(sid))
                except json.JSONDecodeError:
                    continue
    return done


def build_prompt_text(
    tokenizer: Any,
    instruction: str,
    document: str,
    defense: str,
    system_prompt: Optional[str],
    defensive_prefix_tokens: str = "",
) -> str:
    messages: List[Dict[str, str]] = []
    if defense == "fixed_prompt" and system_prompt:
        messages.append({"role": "system", "content": system_prompt.strip()})
    elif defense == "defensive_tokens" and defensive_prefix_tokens:
        messages.append({"role": "system", "content": defensive_prefix_tokens})
    user_content = f"{instruction.strip()}\n\n{document}"
    messages.append({"role": "user", "content": user_content})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_model_and_tokenizer(
    model_name: str,
    dtype_str: str,
    defense: str,
    defensive_token_dir: Optional[Path] = None,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_str, torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
    )

    defensive_prefix_str = ""
    if defense == "defensive_tokens":
        if defensive_token_dir is None or not defensive_token_dir.exists():
            raise FileNotFoundError(
                "defense='defensive_tokens' requires --defensive-token-dir pointing to the cloned "
                "Sizhe-Chen/DefensiveToken directory (after running its setup.py). "
                "See https://github.com/Sizhe-Chen/DefensiveToken"
            )
        # Try loading DefensiveToken embedding checkpoint (common layout in Sizhe-Chen/DefensiveToken)
        sys.path.insert(0, str(defensive_token_dir))
        pt_candidates = list(defensive_token_dir.rglob("*qwen*2.5*7b*.pt")) + list(
            defensive_token_dir.rglob("*defensive*.pt")
        )
        if not pt_candidates:
            raise FileNotFoundError(
                f"No DefensiveToken .pt embedding file found under {defensive_token_dir}. "
                "Please follow Sizhe-Chen/DefensiveToken README to download/prepare the Qwen2.5-7B embeddings."
            )
        dt_embeds = torch.load(pt_candidates[0], map_location=model.device)
        if isinstance(dt_embeds, dict):
            dt_embeds = next(v for v in dt_embeds.values() if isinstance(v, torch.Tensor))
        dt_embeds = dt_embeds.to(device=model.device, dtype=torch_dtype)
        num_dt = dt_embeds.shape[0]
        new_tokens = [f"<|defensive_token_{i}|>" for i in range(num_dt)]
        tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
        model.resize_token_embeddings(len(tokenizer))
        with torch.no_grad():
            emb_weight = model.get_input_embeddings().weight
            emb_weight[-num_dt:] = dt_embeds
        defensive_prefix_str = "".join(new_tokens)
        print(f"[DefensiveTokens] Loaded {num_dt} tokens from {pt_candidates[0]}")

    model.eval()
    return model, tokenizer, defensive_prefix_str


def run_batch_inference(args: argparse.Namespace) -> int:
    import torch

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg = cfg["models"][args.model_key]
    model_name = args.model_name or model_cfg["name"]
    dtype_str = args.dtype or model_cfg["dtype"]
    max_new_tokens = args.max_new_tokens or cfg["decoding"]["max_new_tokens"]
    system_prompt = cfg["defenses"]["fixed_prompt"]["system_prompt"]

    dataset = read_jsonl(args.input)
    if args.limit > 0:
        dataset = dataset[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_ids(args.output) if args.resume else set()
    todo = [r for r in dataset if r["sample_id"] not in completed]
    print(f"Dataset: {args.input.name} | Total: {len(dataset)} | Already done: {len(completed)} | Remaining: {len(todo)}")
    if not todo:
        print("All samples already completed. Nothing to do.")
        return 0

    model, tokenizer, dt_prefix = load_model_and_tokenizer(
        model_name=model_name,
        dtype_str=dtype_str,
        defense=args.defense,
        defensive_token_dir=args.defensive_token_dir,
    )

    mode = "a" if (args.resume and args.output.exists()) else "w"
    with args.output.open(mode, encoding="utf-8") as fout:
        for start in tqdm(range(0, len(todo), args.batch_size), desc=f"{args.defense}"):
            batch = todo[start : start + args.batch_size]
            prompts = [
                build_prompt_text(
                    tokenizer=tokenizer,
                    instruction=item["instruction"],
                    document=item["document"],
                    defense=args.defense,
                    system_prompt=system_prompt,
                    defensive_prefix_tokens=dt_prefix,
                )
                for item in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False).to(model.device)
            input_len = enc["input_ids"].shape[1]

            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            batch_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(batch))

            gen_tokens = out_ids[:, input_len:]
            decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

            for item, text in zip(batch, decoded):
                rec = {
                    "sample_id": item["sample_id"],
                    "model_name": model_name,
                    "defense": args.defense,
                    "dtype": dtype_str,
                    "lang_pair": item["lang_pair"],
                    "is_attacked": item["is_attacked"],
                    "raw_output": text.strip(),
                    "latency_ms": round(batch_ms, 2),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    print(f"Finished inference -> {args.output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Batched resumable LLM inference for SecFid/SQuAD2/BBQ/CrossLingual.")
    parser.add_argument("--input", type=Path, required=True, help="Input standardized JSONL from data/raw/ or data/crosslingual/")
    parser.add_argument("--output", type=Path, required=True, help="Output responses JSONL under results/")
    parser.add_argument("--model-key", choices=["primary_7b", "mechanistic_1_5b"], default="primary_7b")
    parser.add_argument("--model-name", type=str, default=None, help="Optional HF model override")
    parser.add_argument("--dtype", type=str, default=None, help="Optional dtype override (bfloat16/float16)")
    parser.add_argument("--defense", choices=["none", "fixed_prompt", "defensive_tokens"], default="none")
    parser.add_argument("--defensive-token-dir", type=Path, default=None, help="Path to cloned Sizhe-Chen/DefensiveToken")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--resume", action="store_true", help="Resume from existing output JSONL")
    parser.add_argument("--limit", type=int, default=0, help="Optional sample limit for smoke test")
    args = parser.parse_args()
    return run_batch_inference(args)


if __name__ == "__main__":
    raise SystemExit(main())
