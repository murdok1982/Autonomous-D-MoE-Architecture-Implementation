"""Transactional experience storage, novelty detection and causal-LM datasets."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, model_validator
from torch.utils.data import Dataset

from dynamic_moe_system.config import NoveltyConfig
from dynamic_moe_system.tokenization import tokenize_prompt_target


class ExperienceRecord(BaseModel):
    """Evidence-based experience schema (v3).

    Absence of evidence is represented as ``None``/``False``.  A record is only
    marked validated when a caller supplies an explicit validation method and a
    concrete provenance.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    prompt: str = Field(..., min_length=5)
    answer: str = Field(..., min_length=5)
    domain: str = Field(default="general")
    task_type: str = Field(default="qa")
    quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    validated: bool = Field(default=False)
    validation_method: str | None = Field(default=None)
    teacher: str | None = Field(default=None)
    teacher_type: str = Field(default="unknown")  # mock | production | human | unknown
    provenance: str = Field(default="unknown")
    dataset_id: str | None = Field(default=None)
    run_id: str | None = Field(default=None)
    split: str | None = Field(default=None)
    created_at: str = Field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    schema_version: int = Field(default=3)
    thought_process: str | None = Field(default=None)
    completion: str | None = Field(default=None)

    @model_validator(mode="after")
    def _check_evidence(self) -> ExperienceRecord:
        if self.validated:
            if not self.validation_method:
                raise ValueError("validated=True requires validation_method")
            if self.provenance == "unknown":
                raise ValueError("validated=True requires explicit provenance")
        if not self.completion:
            object.__setattr__(self, "completion", self.answer)
        return self

    def content_hash(self) -> str:
        normalized = " ".join(
            [
                self.prompt.casefold().strip(),
                self.answer.casefold().strip(),
                self.domain.casefold().strip(),
                self.provenance.casefold().strip(),
            ]
        )
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class NoveltyDetector:
    """Multi-factor novelty detector with tri-state user feedback.

    ``None`` means "no feedback", ``True`` positive feedback and ``False`` an
    explicit negative signal.  Absence of feedback never becomes rejection.
    """

    def __init__(self, config: NoveltyConfig | None = None) -> None:
        self.config = config or NoveltyConfig()

    @staticmethod
    def calculate_perplexity(loss: float | torch.Tensor) -> float:
        loss_val = loss.detach().item() if isinstance(loss, torch.Tensor) else float(loss)
        loss_val = min(max(loss_val, 0.0), 80.0)
        return math.exp(loss_val)

    @staticmethod
    def calculate_router_entropy(router_logits: torch.Tensor, eps: float = 1e-9) -> float:
        probs = F.softmax(router_logits.detach(), dim=-1)
        entropy_per_token = -(probs * torch.log(probs + eps)).sum(dim=-1)
        return float(entropy_per_token.mean().item())

    def calculate_composite_novelty(
        self,
        perplexity: float | None = None,
        router_entropy: float | None = None,
        confidence: float | None = None,
        user_feedback: bool | None = None,
    ) -> tuple[float, bool, str]:
        if user_feedback is False:
            return 1.0, True, "Explicit negative user feedback."
        if user_feedback is not None and not isinstance(user_feedback, bool):
            raise TypeError("user_feedback must be None, True or False")

        norm_ppl = min(max((perplexity or 0.0) / (self.config.perplexity_threshold * 2.0), 0.0), 1.0)
        norm_entropy = min(
            max((router_entropy or 0.0) / (self.config.router_entropy_threshold * 1.5), 0.0), 1.0
        )
        conf_penalty = 1.0 - (confidence if confidence is not None else 1.0)

        composite_score = (
            self.config.weight_perplexity * norm_ppl
            + self.config.weight_entropy * norm_entropy
            + self.config.weight_confidence * conf_penalty
        )

        reasons: list[str] = []
        if perplexity is not None and perplexity > self.config.perplexity_threshold:
            reasons.append(f"High PPL ({perplexity:.2f} > {self.config.perplexity_threshold:.2f})")
        if router_entropy is not None and router_entropy > self.config.router_entropy_threshold:
            reasons.append(
                f"Dispersed routing entropy ({router_entropy:.2f} > {self.config.router_entropy_threshold:.2f})"
            )
        if confidence is not None and confidence < self.config.confidence_threshold:
            reasons.append(
                f"Low confidence ({confidence:.2f} < {self.config.confidence_threshold:.2f})"
            )

        # Positive feedback slightly reduces novelty pressure but cannot veto
        # genuine model uncertainty.
        if user_feedback is True:
            composite_score *= 0.9

        is_novel = len(reasons) > 0 or composite_score > 0.60
        motivo = " | ".join(reasons) if reasons else "Nominal inference."
        return round(float(composite_score), 4), is_novel, motivo

    def is_novel_or_failed(
        self,
        perplexity: float | None = None,
        router_entropy: float | None = None,
        user_feedback: bool | None = None,
    ) -> tuple[bool, str]:
        _, is_novel, reason = self.calculate_composite_novelty(
            perplexity=perplexity, router_entropy=router_entropy, user_feedback=user_feedback
        )
        return is_novel, reason


@contextmanager
def _file_lock(lock_path: str) -> Iterator[None]:
    """Advisory inter-process lock (POSIX)."""
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class ExperienceBuffer:
    """Atomic append/rewrite experience store with content deduplication."""

    def __init__(
        self,
        buffer_file_path: str = "./experience_buffer.jsonl",
        max_samples: int | None = None,
    ) -> None:
        self.buffer_file_path = os.path.abspath(buffer_file_path)
        self.max_samples = max_samples
        os.makedirs(os.path.dirname(self.buffer_file_path), exist_ok=True)
        if not os.path.exists(self.buffer_file_path):
            with open(self.buffer_file_path, "w", encoding="utf-8"):
                pass
        self._lock = threading.RLock()
        self._lock_path = self.buffer_file_path + ".lock"
        self._seen_hashes: set[str] = set()
        self._load_existing_hashes()

    def _parse_line(self, line: str) -> ExperienceRecord | None:
        try:
            payload = json.loads(line)
            return ExperienceRecord(**payload)
        except Exception:
            return None

    def _load_existing_hashes(self) -> None:
        self._seen_hashes.clear()
        if not os.path.exists(self.buffer_file_path):
            return
        with open(self.buffer_file_path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = self._parse_line(line)
                if record is not None:
                    self._seen_hashes.add(record.content_hash())

    def add_samples(self, samples: list[dict[str, Any]]) -> int:
        """Validate and persist samples atomically.

        Input dictionaries are copied, never mutated.  Persistence uses a
        same-directory temporary file plus ``os.replace`` so readers never see a
        partially written batch, and hashes are committed only after success.
        """
        if not samples:
            return 0

        with self._lock, _file_lock(self._lock_path):
            prepared: list[ExperienceRecord] = []
            hashes: list[str] = []
            for raw in samples:
                payload = dict(raw)
                if "answer" not in payload and "completion" in payload:
                    payload["answer"] = payload["completion"]
                try:
                    record = ExperienceRecord(**payload)
                except Exception:
                    continue
                if not record.validated:
                    continue
                digest = record.content_hash()
                if digest in self._seen_hashes:
                    continue
                self._seen_hashes.add(digest)
                prepared.append(record)
                hashes.append(digest)

            if not prepared:
                return 0

            existing = self.get_all()
            combined = existing + [record.model_dump() for record in prepared]
            if self.max_samples is not None and len(combined) > self.max_samples:
                combined = combined[-self.max_samples :]

            directory = os.path.dirname(self.buffer_file_path)
            fd, temp_path = tempfile.mkstemp(prefix=".buffer-", suffix=".jsonl", dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    for record in combined:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_path, self.buffer_file_path)
                try:
                    dir_fd = os.open(directory, os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except OSError:
                    pass
            except Exception:
                for digest in hashes:
                    self._seen_hashes.discard(digest)
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
                raise
            return len(prepared)

    def add_sample(
        self,
        prompt: str,
        answer: str,
        domain: str = "general",
        quality_score: float | None = None,
        teacher: str = "unspecified_local",
        thought_process: str | None = None,
        provenance: str = "local_caller",
        validation_method: str = "caller_asserted",
        teacher_type: str = "unknown",
        dataset_id: str | None = None,
        run_id: str | None = None,
        split: str | None = None,
    ) -> bool:
        count = self.add_samples(
            [
                {
                    "prompt": prompt,
                    "answer": answer,
                    "domain": domain,
                    "quality_score": quality_score,
                    "teacher": teacher,
                    "teacher_type": teacher_type,
                    "provenance": provenance,
                    "validation_method": validation_method,
                    "dataset_id": dataset_id,
                    "run_id": run_id,
                    "split": split,
                    "thought_process": thought_process,
                    "validated": True,
                }
            ]
        )
        return count > 0

    def get_all(
        self,
        domain: str | None = None,
        provenance: str | None = None,
    ) -> list[dict[str, Any]]:
        if not os.path.exists(self.buffer_file_path):
            return []
        records: list[dict[str, Any]] = []
        with open(self.buffer_file_path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if domain is not None and record.get("domain") != domain:
                    continue
                if provenance is not None and record.get("provenance") != provenance:
                    continue
                records.append(record)
        return records

    def get_validated_samples(self) -> list[dict[str, Any]]:
        return [
            record
            for record in self.get_all()
            if record.get("validated") is True
            and record.get("validation_method")
            and record.get("provenance") not in (None, "unknown")
        ]

    def clear(self) -> None:
        with self._lock, _file_lock(self._lock_path):
            directory = os.path.dirname(self.buffer_file_path)
            fd, temp_path = tempfile.mkstemp(prefix=".buffer-empty-", suffix=".jsonl", dir=directory)
            try:
                os.close(fd)
                os.replace(temp_path, self.buffer_file_path)
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
            self._seen_hashes.clear()

    def size(self) -> int:
        return len(self.get_all())


class BufferDataset(Dataset[dict[str, torch.Tensor]]):
    """Causal-LM dataset with robust target masking."""

    def __init__(
        self,
        experiences: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 512,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
        self.examples: list[tuple[list[int], list[int]]] = []
        for item in experiences:
            prompt = item.get("prompt", "")
            answer = item.get("answer") or item.get("completion") or item.get("target") or ""
            tokenized = tokenize_prompt_target(tokenizer, prompt, answer, max_length=max_length)
            if tokenized.skipped:
                continue
            self.examples.append((tokenized.input_ids, tokenized.labels))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        input_ids, labels = self.examples[idx]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    @classmethod
    def collate_fn(
        cls, batch: list[dict[str, torch.Tensor]], pad_token_id: int = 0
    ) -> dict[str, torch.Tensor]:
        if not batch:
            raise ValueError("Cannot collate an empty batch.")
        max_len = max(int(x["input_ids"].size(0)) for x in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for item in batch:
            ids = item["input_ids"]
            lbl = item["labels"]
            seq_len = int(ids.size(0))
            pad_len = max_len - seq_len
            input_ids.append(torch.cat([ids, torch.full((pad_len,), pad_token_id, dtype=torch.long)]))
            attention_mask.append(
                torch.cat([torch.ones(seq_len, dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)])
            )
            labels.append(torch.cat([lbl, torch.full((pad_len,), -100, dtype=torch.long)]))
        return {
            "input_ids": torch.stack(input_ids, dim=0),
            "attention_mask": torch.stack(attention_mask, dim=0),
            "labels": torch.stack(labels, dim=0),
        }
