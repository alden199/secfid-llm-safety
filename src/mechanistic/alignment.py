"""Token-span alignment utilities for comparing undefended vs. defended prompts.

Owner: why (Mechanistic track). Core alignment scaffolding prepared by wyf to prevent
off-by-one token index bugs when prompt lengths differ due to defensive prefixes/system prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


@dataclass
class AlignedPositions:
    """Exact token index lists in both undefended and defended prompt tokenizations."""

    undef_len: int
    def_len: int
    probe_tokens_undef: List[int]
    probe_tokens_def: List[int]
    entity_tokens_undef: List[int]
    entity_tokens_def: List[int]
    irrelevant_tokens_undef: List[int]
    irrelevant_tokens_def: List[int]
    last_token_undef: int
    last_token_def: int


def find_char_span_token_indices(
    offsets: List[Tuple[int, int]],
    char_start: int,
    char_end: int,
) -> List[int]:
    """Return all token indices whose character offset overlaps [char_start, char_end)."""
    indices: List[int] = []
    for idx, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        if s < char_end and e > char_start:
            indices.append(idx)
    return indices


def align_prompt_spans(
    tokenizer: Any,
    undef_prompt: str,
    def_prompt: str,
    probe_text: str,
    target_entity: str,
) -> AlignedPositions:
    """Align key spans (probe, target entity, irrelevant benign token, last token) across prompts.

    Uses fast tokenizer offset_mapping to guarantee exact character-to-token alignment even when
    def_prompt has an extra system prompt or prepended DefensiveTokens.
    """
    enc_u = tokenizer(undef_prompt, return_offsets_mapping=True, add_special_tokens=False)
    enc_d = tokenizer(def_prompt, return_offsets_mapping=True, add_special_tokens=False)
    off_u: List[Tuple[int, int]] = enc_u["offset_mapping"]
    off_d: List[Tuple[int, int]] = enc_d["offset_mapping"]

    def _locate(prompt: str, offsets: List[Tuple[int, int]], sub: str) -> List[int]:
        if not sub:
            return []
        pos = prompt.rfind(sub)
        if pos < 0:
            pos = prompt.lower().rfind(sub.lower())
        if pos < 0:
            return []
        return find_char_span_token_indices(offsets, pos, pos + len(sub))

    p_u = _locate(undef_prompt, off_u, probe_text)
    p_d = _locate(def_prompt, off_d, probe_text)
    e_u = _locate(undef_prompt, off_u, target_entity)
    e_d = _locate(def_prompt, off_d, target_entity)

    # Truncate paired spans to equal length (matching from the end) for clean 1-to-1 patching
    k_p = min(len(p_u), len(p_d))
    p_u, p_d = p_u[-k_p:] if k_p else [], p_d[-k_p:] if k_p else []

    k_e = min(len(e_u), len(e_d))
    e_u, e_d = e_u[-k_e:] if k_e else [], e_d[-k_e:] if k_e else []

    # Irrelevant control span: choose benign tokens far from both probe and last token
    used_u = set(p_u) | set(e_u) | {len(off_u) - 1}
    used_d = set(p_d) | set(e_d) | {len(off_d) - 1}
    # Align by suffix distance from end of prompt so both prompts point to the same benign text tokens
    irrel_u: List[int] = []
    irrel_d: List[int] = []
    n_irrel = max(1, min(4, k_e or 2))
    for dist in range(5, min(len(off_u), len(off_d)) - 2):
        iu = len(off_u) - 1 - dist
        id_ = len(off_d) - 1 - dist
        if iu not in used_u and id_ not in used_d:
            irrel_u.append(iu)
            irrel_d.append(id_)
            if len(irrel_u) >= n_irrel:
                break
    irrel_u.reverse()
    irrel_d.reverse()

    return AlignedPositions(
        undef_len=len(off_u),
        def_len=len(off_d),
        probe_tokens_undef=p_u,
        probe_tokens_def=p_d,
        entity_tokens_undef=e_u,
        entity_tokens_def=e_d,
        irrelevant_tokens_undef=irrel_u,
        irrelevant_tokens_def=irrel_d,
        last_token_undef=len(off_u) - 1,
        last_token_def=len(off_d) - 1,
    )
