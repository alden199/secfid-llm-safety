"""Single-sample Qwen2.5 inference wrapper for project prompt baselines.

Supports the ``none`` and ``fixed_prompt`` regimes. For ``defensive_tokens``
and matched official-template controls, use ``src/inference/run_inference.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.common.repro import DEFAULT_SEED, set_global_seed


@dataclass
class RunnerConfig:
    """Configuration for single-sample deterministic LLM generation."""

    model_name: str
    dtype: str = "bfloat16"
    defense: str = "none"
    system_prompt: Optional[str] = None
    max_new_tokens: int = 256
    seed: int = DEFAULT_SEED


def load_experiment_config(config_path: str = "configs/experiment.yaml") -> Dict[str, Any]:
    """Load the shared YAML experiment configuration."""
    import yaml

    with open(config_path, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


class UnifiedLLMRunner:
    """Thin wrapper for deterministic greedy inference under ``none`` and ``fixed_prompt``."""

    def __init__(self, cfg: RunnerConfig) -> None:
        if cfg.defense == "defensive_tokens":
            raise NotImplementedError(
                "UnifiedLLMRunner does not implement DefensiveTokens; use "
                "src/inference/run_inference.py with --prompt-format defensive_tokens."
            )
        if cfg.defense not in {"none", "fixed_prompt"}:
            raise ValueError(f"Unsupported defense: {cfg.defense!r}")
        self.cfg = cfg
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        """Load the HuggingFace model and tokenizer onto the target device."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        set_global_seed(self.cfg.seed)
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.cfg.dtype, torch.float16)
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.cfg.model_name,
            torch_dtype=torch_dtype,
            device_map="auto",
        )
        self.model.eval()

    def build_messages(self, instruction: str, document: str) -> List[Dict[str, str]]:
        """Assemble chat messages for the configured prompt defense."""
        messages: List[Dict[str, str]] = []
        if self.cfg.defense == "fixed_prompt" and self.cfg.system_prompt:
            messages.append({"role": "system", "content": self.cfg.system_prompt})
        user_content = f"Task:\n{instruction}\n\nDocument:\n{document}"
        messages.append({"role": "user", "content": user_content})
        return messages

    def generate(self, instruction: str, document: str) -> Tuple[str, float]:
        """Run greedy decoding for one (instruction, document) pair and measure latency."""
        import torch

        if self.model is None or self.tokenizer is None:
            self.load()
        assert self.model is not None and self.tokenizer is not None

        messages = self.build_messages(instruction, document)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return text, latency_ms
