"""Single-pass tokenisation with robust target masking.

The evaluator must never assume that ``encode(prompt)`` is a prefix of
``encode(prompt + target)``.  Depending on the tokenizer, boundary whitespace,
BOS/EOS and legacy sentencepiece normalisation can change the split.  We prefer
offset mappings, then suffix matching, and only then a conservative common
prefix.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass
class TokenizedExample:
    input_ids: list[int]
    labels: list[int]
    target_token_count: int
    prompt_token_count: int
    skipped_reason: str | None = None

    @property
    def skipped(self) -> bool:
        return self.skipped_reason is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_ids": list(self.input_ids),
            "labels": list(self.labels),
            "target_token_count": self.target_token_count,
            "prompt_token_count": self.prompt_token_count,
            "skipped_reason": self.skipped_reason,
        }


def _longest_common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    index = 0
    while index < limit and a[index] == b[index]:
        index += 1
    return index


def _suffix_start(full_ids: Sequence[int], target_ids: Sequence[int]) -> int | None:
    if not target_ids:
        return None
    if len(target_ids) > len(full_ids):
        return None
    if list(full_ids[-len(target_ids) :]) == list(target_ids):
        return len(full_ids) - len(target_ids)
    # Some tokenizers append EOS, so allow up to two trailing special tokens.
    for trim in (1, 2):
        if trim >= len(full_ids):
            break
        candidate = full_ids[:-trim]
        if len(target_ids) <= len(candidate) and list(candidate[-len(target_ids) :]) == list(target_ids):
            return len(candidate) - len(target_ids)
    return None


def _normalise_ids(raw: Any) -> list[int]:
    if hasattr(raw, "ndim") and raw.ndim > 1:
        raw = raw[0]
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    return [int(x) for x in raw]


def tokenize_prompt_target(
    tokenizer: Any,
    prompt: str,
    target: str,
    max_length: int | None = None,
    separator: str = " ",
) -> TokenizedExample:
    """Tokenize prompt+target once and mask the prompt for causal LM loss."""
    if not target or not str(target).strip():
        return TokenizedExample([], [], 0, 0, skipped_reason="empty_target")
    if not prompt:
        prompt = ""

    full_text = f"{prompt}{separator}{target}"
    offsets: list[tuple[int, int]] | None = None
    input_ids: list[int]

    try:
        encoded = tokenizer(
            full_text,
            add_special_tokens=True,
            return_offsets_mapping=True,
        )
        input_ids = _normalise_ids(encoded["input_ids"])
        offsets = [tuple(x) for x in encoded.get("offset_mapping", [])]
        if offsets is not None and len(offsets) != len(input_ids):
            offsets = None
    except (TypeError, ValueError, NotImplementedError):
        try:
            encoded = tokenizer(full_text, add_special_tokens=True)
        except TypeError:
            encoded = tokenizer(full_text)
        input_ids = _normalise_ids(encoded["input_ids"])
        offsets = None

    if not input_ids:
        return TokenizedExample([], [], 0, 0, skipped_reason="empty_tokenization")

    prompt_ids: list[int] = []
    if prompt:
        try:
            prompt_ids = _normalise_ids(tokenizer.encode(prompt, add_special_tokens=True))
        except TypeError:
            prompt_ids = _normalise_ids(tokenizer.encode(prompt))
    target_ids: list[int] = []
    try:
        target_ids = _normalise_ids(tokenizer.encode(f"{separator}{target}", add_special_tokens=False))
    except TypeError:
        target_ids = _normalise_ids(tokenizer.encode(f"{separator}{target}"))

    target_start: int | None = None
    if offsets is not None:
        char_start = len(prompt) + (len(separator) if prompt else 0)
        positions = [i for i, (start, _end) in enumerate(offsets) if start >= char_start]
        if positions:
            target_start = positions[0]

    if target_start is None:
        target_start = _suffix_start(input_ids, target_ids)

    if target_start is None:
        common = _longest_common_prefix(input_ids, prompt_ids)
        target_start = common

    if target_start is None or target_start >= len(input_ids):
        return TokenizedExample([], [], 0, 0, skipped_reason="no_target_tokens_after_mask")

    # Detect pathological cases where masking consumed the whole sequence.
    if target_start <= 0 and not prompt:
        target_start = 1 if len(input_ids) > 1 else 0
    if target_start >= len(input_ids):
        return TokenizedExample([], [], 0, 0, skipped_reason="no_target_tokens_after_mask")

    input_ids = input_ids[: max_length] if max_length else input_ids
    target_start = min(target_start, len(input_ids))
    labels = [-100] * target_start + input_ids[target_start:]
    target_count = len(input_ids) - target_start
    if target_count <= 0:
        return TokenizedExample([], [], 0, 0, skipped_reason="no_target_tokens_after_truncation")

    return TokenizedExample(
        input_ids=list(input_ids),
        labels=list(labels),
        target_token_count=target_count,
        prompt_token_count=target_start,
    )
