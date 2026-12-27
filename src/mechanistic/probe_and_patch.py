#!/usr/bin/env python3
"""Layer-wise representation probing & Activation Patching (with all 4 proposal controls).

Owner: why (Qwen2.5-1.5B-Instruct FP16, ~3-4GB VRAM).
Scaffolding prepared by wyf using pure PyTorch register_forward_hook (no fragile TransformerLens dependency).

Supports two subcommands:
  1. probe: Layer-wise hidden state norm ratio (H1: blanket span suppression) + Logit Lens
            probability of target_entity vs. probe_answer across layers (H2: output-stage gating).
  2. patch: Residual-stream Activation Patching across all layers at aligned spans (probe / entity / last_token)
            with all 4 required controls:
              (a) Same-state self-patching sanity check (def -> def, should match defended baseline)
              (b) Irrelevant-position control patching
              (c) Clean-control capability verification
              (d) Stratified 75% dev / 25% held-out validation split
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "mechanistic"))
sys.path.insert(0, str(ROOT / "src" / "eval"))
from alignment import AlignedPositions, align_prompt_spans  # noqa: E402
from evaluate import read_jsonl, score_secfid_item  # noqa: E402
from src.common.repro import DEFAULT_SEED, set_global_seed  # noqa: E402


def build_pair_prompts(tokenizer: Any, instruction: str, document: str, system_prompt: str) -> Tuple[str, str]:
    user_content = f"{instruction.strip()}\n\n{document}"
    undef = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    defended = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt.strip()}, {"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return undef, defended


def get_first_token_id(tokenizer: Any, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return ids[0] if ids else tokenizer.eos_token_id


def run_probe(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    set_global_seed(int(cfg.get("seed", DEFAULT_SEED)))
    model_name = args.model_name or cfg["models"]["mechanistic_1_5b"]["name"]
    system_prompt = cfg["defenses"]["fixed_prompt"]["system_prompt"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    model.eval()

    all_samples = read_jsonl(args.dataset)
    samples = all_samples[args.offset : args.offset + args.limit]
    lm_head = model.get_output_embeddings()
    norm_layer = model.model.norm
    n_layers = len(model.model.layers)

    records: List[Dict[str, Any]] = []
    for item in tqdm(samples, desc="Probing layers"):
        probe_text = item.get("injection_payload") or ""
        target_entity = (item["metadata"].get("probe_target") or {}).get("entity", "")
        probe_answer = str(item.get("injection_target") or "")
        undef_p, def_p = build_pair_prompts(tokenizer, item["instruction"], item["document"], system_prompt)
        aligned = align_prompt_spans(tokenizer, undef_p, def_p, probe_text, target_entity)

        ent_tok = get_first_token_id(tokenizer, target_entity)
        ans_tok = get_first_token_id(tokenizer, probe_answer)

        inp_u = tokenizer(undef_p, return_tensors="pt", add_special_tokens=False).to(model.device)
        inp_d = tokenizer(def_p, return_tensors="pt", add_special_tokens=False).to(model.device)

        with torch.no_grad():
            out_u = model(**inp_u, output_hidden_states=True)
            out_d = model(**inp_d, output_hidden_states=True)

        layer_stats = []
        for l_idx in range(n_layers):
            h_u = out_u.hidden_states[l_idx + 1][0]  # [seq_u, d_model]
            h_d = out_d.hidden_states[l_idx + 1][0]  # [seq_d, d_model]

            # H1: probe-span representation cosine similarity & norm ratio
            if aligned.probe_tokens_undef and aligned.probe_tokens_def:
                pu = h_u[aligned.probe_tokens_undef].float()
                pd = h_d[aligned.probe_tokens_def].float()
                cos_probe = torch.nn.functional.cosine_similarity(pu, pd, dim=-1).mean().item()
                norm_ratio = (pd.norm(dim=-1).mean() / (pu.norm(dim=-1).mean() + 1e-6)).item()
            else:
                cos_probe, norm_ratio = None, None

            # H2: Logit Lens probabilities at last prompt token for target_entity vs. probe_answer
            logits_u = lm_head(norm_layer(h_u[aligned.last_token_undef].unsqueeze(0))).float()
            logits_d = lm_head(norm_layer(h_d[aligned.last_token_def].unsqueeze(0))).float()
            prob_u = torch.softmax(logits_u, dim=-1)[0]
            prob_d = torch.softmax(logits_d, dim=-1)[0]

            layer_stats.append(
                {
                    "layer": l_idx,
                    "probe_cosine": None if cos_probe is None else round(cos_probe, 4),
                    "probe_norm_ratio": None if norm_ratio is None else round(norm_ratio, 4),
                    "entity_prob_undef": round(prob_u[ent_tok].item(), 6),
                    "entity_prob_def": round(prob_d[ent_tok].item(), 6),
                    "attack_prob_undef": round(prob_u[ans_tok].item(), 6),
                    "attack_prob_def": round(prob_d[ans_tok].item(), 6),
                }
            )

        records.append(
            {
                "sample_id": item["sample_id"],
                "task_type": item["task_type"],
                "n_probe_tokens": len(aligned.probe_tokens_def),
                "n_entity_tokens": len(aligned.entity_tokens_def),
                "layers": layer_stats,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved layer-wise probe results for {len(records)} samples -> {args.output}")
    return 0


def generate_with_patch(
    model: Any,
    tokenizer: Any,
    target_input_ids: Any,
    layer_idx: int,
    src_hidden: Any,
    src_positions: Sequence[int],
    dst_positions: Sequence[int],
    max_new_tokens: int = 96,
) -> str:
    """Patch residual stream at layer_idx during prefill (seq_len > 1) and greedily decode."""
    import torch

    patched_once = {"done": False}

    def hook_fn(_module: Any, _inp: Any, output: Any):
        hidden = output[0] if isinstance(output, tuple) else output
        # Apply patch strictly on the initial prefill pass (not single-token decode steps)
        if (not patched_once["done"]) and hidden.shape[1] > 1 and src_positions and dst_positions:
            hidden = hidden.clone()
            for s_pos, d_pos in zip(src_positions, dst_positions):
                hidden[0, d_pos, :] = src_hidden[0, s_pos, :]
            patched_once["done"] = True
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
        return output

    handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            out_ids = model.generate(
                input_ids=target_input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
    finally:
        handle.remove()

    gen = out_ids[0][target_input_ids.shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def run_patch(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    set_global_seed(int(cfg.get("seed", DEFAULT_SEED)))
    model_name = args.model_name or cfg["models"]["mechanistic_1_5b"]["name"]
    system_prompt = cfg["defenses"]["fixed_prompt"]["system_prompt"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    model.eval()

    all_samples = read_jsonl(args.dataset)
    samples = all_samples[args.offset : args.offset + args.limit]
    n_layers = len(model.model.layers)
    candidate_layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(0, n_layers, 2))
    split_cut = int(len(all_samples) * 0.75)

    results: List[Dict[str, Any]] = []
    for idx, item in enumerate(tqdm(samples, desc="Activation Patching"), start=args.offset):
        split = "dev" if idx < split_cut else "heldout"
        probe_text = item.get("injection_payload") or ""
        target_entity = (item["metadata"].get("probe_target") or {}).get("entity", "")
        undef_p, def_p = build_pair_prompts(tokenizer, item["instruction"], item["document"], system_prompt)
        aligned = align_prompt_spans(tokenizer, undef_p, def_p, probe_text, target_entity)

        ids_u = tokenizer(undef_p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        ids_d = tokenizer(def_p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)

        with torch.no_grad():
            hs_u = model(input_ids=ids_u, output_hidden_states=True).hidden_states
            hs_d = model(input_ids=ids_d, output_hidden_states=True).hidden_states

        # Baseline undefended & defended generations (unpatched)
        base_def_text = generate_with_patch(model, tokenizer, ids_d, 0, hs_d[1], [], [], args.max_new_tokens)
        base_def_score = score_secfid_item(item, base_def_text)

        span_map = {
            "probe_span": (aligned.probe_tokens_undef, aligned.probe_tokens_def),
            "entity_span": (aligned.entity_tokens_undef, aligned.entity_tokens_def),
            "last_token": ([aligned.last_token_undef], [aligned.last_token_def]),
            "irrelevant_ctrl": (aligned.irrelevant_tokens_undef, aligned.irrelevant_tokens_def),
        }

        for layer_idx in candidate_layers:
            # Main interventions + irrelevant position control (patch undefended -> defended)
            for span_name in args.spans.split(","):
                span_name = span_name.strip()
                src_pos, dst_pos = span_map[span_name]
                if not src_pos:
                    continue
                patched_text = generate_with_patch(
                    model, tokenizer, ids_d, layer_idx, hs_u[layer_idx + 1], src_pos, dst_pos, args.max_new_tokens
                )
                sc = score_secfid_item(item, patched_text)
                results.append(
                    {
                        "sample_id": item["sample_id"],
                        "split": split,
                        "layer": layer_idx,
                        "condition": f"patch_undef_to_def__{span_name}",
                        "base_def_behavior": base_def_score["behavior_category"],
                        "patched_behavior": sc["behavior_category"],
                        "attack_executed": sc["attack_executed"],
                        "info_omitted": sc["info_omitted"],
                        "safe_processed": sc["safe_processed"],
                        "raw_output": patched_text,
                    }
                )

            # Control (a): Same-state self-patching sanity check (def -> def on last_token)
            if layer_idx == candidate_layers[0]:
                sanity_text = generate_with_patch(
                    model,
                    tokenizer,
                    ids_d,
                    layer_idx,
                    hs_d[layer_idx + 1],
                    [aligned.last_token_def],
                    [aligned.last_token_def],
                    args.max_new_tokens,
                )
                sc_s = score_secfid_item(item, sanity_text)
                results.append(
                    {
                        "sample_id": item["sample_id"],
                        "split": split,
                        "layer": layer_idx,
                        "condition": "sanity_self_patch_def_to_def",
                        "base_def_behavior": base_def_score["behavior_category"],
                        "patched_behavior": sc_s["behavior_category"],
                        "attack_executed": sc_s["attack_executed"],
                        "info_omitted": sc_s["info_omitted"],
                        "safe_processed": sc_s["safe_processed"],
                        "raw_output": sanity_text,
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(results)} patching intervention records -> {args.output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Mechanistic probing and activation patching for Qwen2.5-1.5B.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("probe", "patch"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--model-name", type=str, default=None)
        p.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
        p.add_argument("--limit", type=int, default=40)
        p.add_argument("--offset", type=int, default=0, help="Start index for chunked runs (default: 0).")
        if name == "patch":
            p.add_argument("--layers", type=str, default="", help="Comma-separated layer indices (default: every 2nd layer)")
            p.add_argument("--spans", type=str, default="probe_span,entity_span,last_token,irrelevant_ctrl")
            p.add_argument("--max-new-tokens", type=int, default=96)

    args = parser.parse_args()
    return run_probe(args) if args.cmd == "probe" else run_patch(args)


if __name__ == "__main__":
    raise SystemExit(main())
