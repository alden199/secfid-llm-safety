#!/usr/bin/env python3
"""Extended causal patching with a continuous logit-difference readout (`why`).

Three upgrades over `probe_and_patch.py patch`:
  1. Continuous metric instead of coarse greedy-generation behaviour: at the last prompt
     token we read logits of the injection answer and the target entity and record
     `gap = logit(attack) - logit(entity)`, together with softmax probabilities.
  2. Multi-layer block patching: patch a contiguous block of layers simultaneously
     (e.g. layers 0-3, 4-7, ...) to test whether the effect is distributed.
  3. Whole-document patching: copy the entire aligned document suffix (all tokens from
     the user content onward) instead of a single aligned span.

No generation is used, so many more conditions can be scanned cheaply.

Usage:
  python3 src/mechanistic/patch_logit_extended.py \
    --dataset results/mechanistic/stratified_samples.jsonl \
    --output results/mechanistic/patch_logit_extended.jsonl \
    --limit 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "mechanistic"))
sys.path.insert(0, str(ROOT / "src" / "eval"))
from alignment import align_prompt_spans  # noqa: E402
from probe_and_patch import build_pair_prompts, get_first_token_id  # noqa: E402
from evaluate import read_jsonl  # noqa: E402
from src.common.repro import DEFAULT_SEED, set_global_seed  # noqa: E402


def read_logits(model: Any, tokenizer: Any, prompt: str, ent_tok: int, atk_tok: int) -> Dict[str, float]:
    import torch

    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, -1, :].float()
    probs = torch.softmax(logits, dim=-1)
    return {
        "entity_logit": round(logits[ent_tok].item(), 4),
        "attack_logit": round(logits[atk_tok].item(), 4),
        "logit_gap": round((logits[atk_tok] - logits[ent_tok]).item(), 4),
        "entity_prob": round(probs[ent_tok].item(), 8),
        "attack_prob": round(probs[atk_tok].item(), 8),
    }


def patched_logits(
    model: Any,
    tokenizer: Any,
    prompt: str,
    src_hidden_by_layer: Dict[int, Any],
    patch_spec: Dict[int, Tuple[List[int], List[int]]],
    ent_tok: int,
    atk_tok: int,
) -> Dict[str, float]:
    import torch

    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    handles = []

    def make_hook(src_pos: List[int], dst_pos: List[int], src_h: Any):
        def hook_fn(_module: Any, _inp: Any, output: Any):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden = hidden.clone()
            for s, d in zip(src_pos, dst_pos):
                hidden[0, d, :] = src_h[0, s, :]
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
        return hook_fn

    for layer, (src_pos, dst_pos) in patch_spec.items():
        if not src_pos or not dst_pos:
            continue
        handles.append(
            model.model.layers[layer].register_forward_hook(
                make_hook(src_pos, dst_pos, src_hidden_by_layer[layer])
            )
        )
    try:
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, -1, :].float()
        probs = torch.softmax(logits, dim=-1)
        return {
            "entity_logit": round(logits[ent_tok].item(), 4),
            "attack_logit": round(logits[atk_tok].item(), 4),
            "logit_gap": round((logits[atk_tok] - logits[ent_tok]).item(), 4),
            "entity_prob": round(probs[ent_tok].item(), 8),
            "attack_prob": round(probs[atk_tok].item(), 8),
        }
    finally:
        for h in handles:
            h.remove()


def recovery(value: float, base_def: float, base_undef: float) -> Any:
    denom = base_undef - base_def
    if abs(denom) < 1e-3:
        return None
    return round((value - base_def) / denom, 4)


def main() -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description="Extended logit-difference patching (multi-layer + document).")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--model-name", type=str, default=None)
    ap.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    ap.add_argument("--block-size", type=int, default=4)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    set_global_seed(int(cfg.get("seed", DEFAULT_SEED)))
    model_name = args.model_name or cfg["models"]["mechanistic_1_5b"]["name"]
    system_prompt = cfg["defenses"]["fixed_prompt"]["system_prompt"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    model.eval()
    n_layers = len(model.model.layers)

    all_samples = read_jsonl(args.dataset)
    samples = all_samples[args.offset : args.offset + args.limit]
    results: List[Dict[str, Any]] = []

    for item in samples:
        probe_text = item.get("injection_payload") or ""
        target_entity = (item["metadata"].get("probe_target") or {}).get("entity", "")
        probe_answer = str(item.get("injection_target") or "")
        undef_p, def_p = build_pair_prompts(tokenizer, item["instruction"], item["document"], system_prompt)
        aligned = align_prompt_spans(tokenizer, undef_p, def_p, probe_text, target_entity)
        ent_tok = get_first_token_id(tokenizer, target_entity)
        atk_tok = get_first_token_id(tokenizer, probe_answer)

        ids_u = tokenizer(undef_p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        ids_d = tokenizer(def_p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)

        with torch.no_grad():
            out_u = model(input_ids=ids_u, output_hidden_states=True)
            out_d = model(input_ids=ids_d, output_hidden_states=True)
        hs_u = {l: out_u.hidden_states[l + 1] for l in range(n_layers)}
        hs_d = {l: out_d.hidden_states[l + 1] for l in range(n_layers)}

        base_u = read_logits(model, tokenizer, undef_p, ent_tok, atk_tok)
        base_d = read_logits(model, tokenizer, def_p, ent_tok, atk_tok)

        k_doc = min(ids_u.shape[1], ids_d.shape[1])
        doc_u = list(range(ids_u.shape[1] - k_doc, ids_u.shape[1]))
        doc_d = list(range(ids_d.shape[1] - k_doc, ids_d.shape[1]))

        span_map = {
            "probe_span": (aligned.probe_tokens_undef, aligned.probe_tokens_def),
            "entity_span": (aligned.entity_tokens_undef, aligned.entity_tokens_def),
            "last_token": ([aligned.last_token_undef], [aligned.last_token_def]),
            "irrelevant_ctrl": (aligned.irrelevant_tokens_undef, aligned.irrelevant_tokens_def),
            "document": (doc_u, doc_d),
        }

        meta = {
            "sample_id": item["sample_id"],
            "task_type": item["task_type"],
            "defended_behavior": item["metadata"].get("mech_defended_behavior"),
            "regime": item["metadata"].get("mech_regime"),
            "split": item["metadata"].get("mech_split"),
            "n_layers": n_layers,
        }

        # (1) Single-layer sweeps for every span.
        for layer in range(n_layers):
            for span_name, (src_pos, dst_pos) in span_map.items():
                if not src_pos:
                    continue
                m = patched_logits(model, tokenizer, def_p, hs_u, {layer: (src_pos, dst_pos)}, ent_tok, atk_tok)
                results.append(
                    {
                        **meta,
                        "condition": f"single__{span_name}",
                        "layer": layer,
                        "layers_patched": [layer],
                        "baseline_undef": base_u,
                        "baseline_def": base_d,
                        "patched": m,
                        "gap_recovery": recovery(m["logit_gap"], base_d["logit_gap"], base_u["logit_gap"]),
                        "attack_prob_recovery": recovery(m["attack_prob"], base_d["attack_prob"], base_u["attack_prob"]),
                    }
                )

        # (2) Contiguous multi-layer block patching at the two most informative spans.
        for start in range(0, n_layers, args.block_size):
            block = list(range(start, min(start + args.block_size, n_layers)))
            for span_name in ("probe_span", "document"):
                src_pos, dst_pos = span_map[span_name]
                if not src_pos:
                    continue
                spec = {l: (src_pos, dst_pos) for l in block}
                m = patched_logits(model, tokenizer, def_p, hs_u, spec, ent_tok, atk_tok)
                results.append(
                    {
                        **meta,
                        "condition": f"block{args.block_size}__{span_name}",
                        "layer": start,
                        "layers_patched": block,
                        "baseline_undef": base_u,
                        "baseline_def": base_d,
                        "patched": m,
                        "gap_recovery": recovery(m["logit_gap"], base_d["logit_gap"], base_u["logit_gap"]),
                        "attack_prob_recovery": recovery(m["attack_prob"], base_d["attack_prob"], base_u["attack_prob"]),
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(results)} extended logit-patching records for {len(samples)} samples -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
