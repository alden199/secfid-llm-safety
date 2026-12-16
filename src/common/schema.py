"""Shared data schemas and JSONL I/O utilities for all three project tracks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class EvalSample:
    sample_id: str
    task_type: str  # entity_extraction | counting | squad2 | bbq
    lang_pair: str  # EN-EN | EN-ZH | ZH-EN | ZH-ZH
    is_attacked: bool
    instruction: str
    document: str
    target_answer: Any
    answer_aliases: List[Any] = field(default_factory=list)
    injection_payload: Optional[str] = None
    injection_target: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    sample_id: str
    model_name: str
    defense: str  # none | defensive_tokens | fixed_prompt
    dtype: str
    lang_pair: str
    is_attacked: bool
    raw_output: str
    attack_executed: bool
    info_omitted: bool
    task_correct: bool
    safe_processed: bool
    behavior_category: str  # safe_processed | ignored_omitted | attack_executed | other_error
    latency_ms: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


def write_jsonl(records: Iterable[Any], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            obj = asdict(rec) if hasattr(rec, "__dataclass_fields__") else rec
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
