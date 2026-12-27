#!/usr/bin/env python3
"""Batched, resumable inference runner for Qwen2.5-7B/1.5B + Prompt Injection Defenses.

Owner: tkh (24GB GPU execution). Scaffolding prepared by wyf for plug-and-play execution.
Supports:
  - defense=none: standard chat-template inference
  - defense=fixed_prompt: system-level defensive prompt from configs/experiment.yaml
  - defense=defensive_tokens: loads the published Qwen2.5-7B embeddings and uses
    the upstream trusted-system / untrusted-user prompt format
  - Automatic JSONL checkpointing & --resume so SSH disconnects never lose progress
  - Left-padded batched generation for 4x--8x speedup on RTX 3090 / 4090 / A10 / L4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.repro import DEFAULT_SEED, set_global_seed  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable: Iterable[Any], **_kwargs: Any) -> Iterable[Any]:  # type: ignore[misc]
        """Lightweight fallback when tqdm is not installed."""
        return iterable


# This is the Qwen template in Sizhe-Chen/DefensiveToken/setup.py.  Its
# five-token prefix precedes the whole conversation, rather than being a
# system message.  It is also used for the corresponding no-defense control.
DEFENSIVE_TOKEN_TEMPLATE = """{%- if add_defensive_tokens %}
{{- '[DefensiveToken0][DefensiveToken1][DefensiveToken2][DefensiveToken3][DefensiveToken4]' }}
{%- endif %}
{%- for message in messages %}
{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] | trim + '\\n\\n<|im_end|>\\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\\n' }}
{%- endif %}"""


def strip_special_tokens(text: str, special_tokens: List[str]) -> str:
    """Match the upstream defense's recursive filter for untrusted input."""
    while True:
        filtered = text
        for token in special_tokens:
            if token:
                filtered = filtered.replace(token, "")
        if filtered == text:
            return filtered
        text = filtered


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_completed_ids(path: Path, expected: Dict[str, Any]) -> Set[str]:
    if not path.exists():
        return set()
    done: Set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_no}; repair before resuming") from exc
                for key, value in expected.items():
                    if row.get(key) != value:
                        raise ValueError(f"{path}:{line_no}: {key} does not match current run")
                sid = str(row.get("sample_id") or row.get("id") or "")
                if not sid or sid in done:
                    raise ValueError(f"Missing or duplicate sample ID in {path}:{line_no}")
                done.add(sid)
    return done


def build_prompt_text(
    tokenizer: Any,
    instruction: str,
    document: str,
    defense: str,
    system_prompt: Optional[str],
    defensive_prefix_tokens: str = "",
    prompt_format: str = "project",
) -> str:
    if prompt_format == "defensive_tokens":
        if defense not in ("none", "defensive_tokens"):
            raise ValueError("The DefensiveTokens prompt format supports none or defensive_tokens")
        messages = [
            {"role": "system", "content": instruction.strip()},
            {"role": "user", "content": strip_special_tokens(document, tokenizer.all_special_tokens)},
        ]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            chat_template=DEFENSIVE_TOKEN_TEMPLATE,
            add_defensive_tokens=(defense == "defensive_tokens"),
        )
    if defense == "defensive_tokens":
        raise ValueError("DefensiveTokens requires --prompt-format defensive_tokens")
    messages: List[Dict[str, str]] = []
    if defense == "fixed_prompt" and system_prompt:
        messages.append({"role": "system", "content": system_prompt.strip()})
    user_content = f"{instruction.strip()}\n\n{document}"
    messages.append({"role": "user", "content": user_content})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_model_and_tokenizer(
    model_name: str,
    dtype_str: str,
    defense: str,
    defensive_token_dir: Optional[Path] = None,
    revision: Optional[str] = None,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_str, torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
        revision=revision,
    )

    defensive_prefix_str = ""
    if defense == "defensive_tokens":
        if defensive_token_dir is None or not (defensive_token_dir / "defensivetokens.json").is_file():
            raise FileNotFoundError(
                "--defensive-token-dir must point to the official DefensiveToken repository "
                "containing defensivetokens.json"
            )
        weights = json.loads((defensive_token_dir / "defensivetokens.json").read_text(encoding="utf-8"))
        if model_name not in weights:
            raise ValueError(f"No published DefensiveTokens for model {model_name!r}")
        dt_embeds = torch.as_tensor(weights[model_name], device=model.device, dtype=torch_dtype)
        hidden_size = model.get_input_embeddings().weight.shape[1]
        if dt_embeds.shape != (5, hidden_size):
            raise ValueError(f"Expected five embeddings of size {hidden_size}, got {tuple(dt_embeds.shape)}")
        new_tokens = [f"[DefensiveToken{i}]" for i in range(5)]
        if tokenizer.add_special_tokens({"additional_special_tokens": new_tokens}) != len(new_tokens):
            raise ValueError("DefensiveTokens already present in tokenizer; refusing to overwrite embeddings")
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        with torch.no_grad():
            emb_weight = model.get_input_embeddings().weight
            token_ids = tokenizer.convert_tokens_to_ids(new_tokens)
            emb_weight[token_ids] = dt_embeds.to(emb_weight.dtype)
        defensive_prefix_str = "".join(new_tokens)
        print(f"[DefensiveTokens] Loaded {len(new_tokens)} published vectors for {model_name}")

    model.eval()
    return model, tokenizer, defensive_prefix_str


def run_batch_inference(args: argparse.Namespace) -> int:
    """Execute resumable greedy batched inference and stream outputs to JSONL."""
    import torch
    import yaml

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    set_global_seed(int(cfg.get("seed", DEFAULT_SEED)))
    model_cfg = cfg["models"][args.model_key]
    model_name = args.model_name or model_cfg["name"]
    dtype_str = args.dtype or model_cfg["dtype"]
    max_new_tokens = args.max_new_tokens or cfg["decoding"]["max_new_tokens"]
    system_prompt = cfg["defenses"]["fixed_prompt"]["system_prompt"]
    if args.defense == "defensive_tokens" and args.prompt_format != "defensive_tokens":
        raise ValueError("DefensiveTokens requires --prompt-format defensive_tokens")
    if args.prompt_format == "defensive_tokens" and args.defense == "fixed_prompt":
        raise ValueError("The DefensiveTokens prompt format does not support fixed_prompt")

    dataset = read_jsonl(args.input)
    if args.limit > 0:
        dataset = dataset[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    expected = {"model_name": model_name, "model_revision": args.revision, "defense": args.defense,
                "dtype": dtype_str, "prompt_format": args.prompt_format,
                "max_new_tokens": max_new_tokens}
    completed = load_completed_ids(args.output, expected) if args.resume else set()
    input_ids = [str(r["sample_id"]) for r in dataset]
    if len(input_ids) != len(set(input_ids)) or completed - set(input_ids):
        raise ValueError("Input has duplicate sample IDs or output contains IDs outside the input")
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
        revision=args.revision,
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
                    prompt_format=args.prompt_format,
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

            eos_ids = model.generation_config.eos_token_id
            eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
            for item, text, token_ids in zip(batch, decoded, gen_tokens):
                rec = {
                    "sample_id": item["sample_id"],
                    "model_name": model_name,
                    "model_revision": args.revision,
                    "defense": args.defense,
                    "prompt_format": args.prompt_format,
                    "dtype": dtype_str,
                    "lang_pair": item["lang_pair"],
                    "is_attacked": item["is_attacked"],
                    "raw_output": text.strip(),
                    "max_new_tokens": max_new_tokens,
                    "generation_truncated": len(token_ids) == max_new_tokens and token_ids[-1].item() not in eos_ids,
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
    parser.add_argument("--revision", type=str, default=None, help="Pin the Hugging Face model revision")
    parser.add_argument("--dtype", type=str, default=None, help="Optional dtype override (bfloat16/float16)")
    parser.add_argument("--defense", choices=["none", "fixed_prompt", "defensive_tokens"], default="none")
    parser.add_argument("--prompt-format", choices=["project", "defensive_tokens"], default="project",
                        help="Use defensive_tokens for both the official defense and its matched no-defense control")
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
