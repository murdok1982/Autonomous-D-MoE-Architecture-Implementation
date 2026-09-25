"""
MÓDULO: dynamic_moe_system/telemetry_and_buffer.py
DESCRIPCIÓN: Detección multifactorial de novedad, cálculo de perplejidad y entropía,
             y buffer de experiencias transaccional enriquecido con validación de esquema v2.
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import os
import json
import math
import time
import uuid
import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from pydantic import BaseModel, Field

from dynamic_moe_system.config import NoveltyConfig, BufferConfig


class ExperienceRecord(BaseModel):
    """Esquema de registro v2 para el almacén transaccional de experiencias."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    prompt: str = Field(..., min_length=5)
    answer: str = Field(..., min_length=5)
    domain: str = Field(default="general")
    task_type: str = Field(default="qa")
    quality_score: float = Field(default=0.90, ge=0.0, le=1.0)
    validated: bool = Field(default=True)
    teacher: str = Field(default="synthetic_teacher")
    created_at: str = Field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    schema_version: int = Field(default=2)
    thought_process: Optional[str] = Field(default=None)
    completion: Optional[str] = Field(default=None)

    def model_post_init(self, __context: Any) -> None:
        if not self.completion:
            object.__setattr__(self, "completion", self.answer)


class NoveltyDetector:
    """
    Detector multifactorial de novedad y dispersión de enrutamiento.
    Combina perplejidad normalizada, entropía de Shannon, confianza y feedback explícito.
    """

    def __init__(self, config: Optional[NoveltyConfig] = None) -> None:
        self.config = config or NoveltyConfig()

    @staticmethod
    def calculate_perplexity(loss: Union[float, torch.Tensor]) -> float:
        """Calcula la perplejidad PPL = exp(loss_CE) acotada para estabilidad numérica."""
        if isinstance(loss, torch.Tensor):
            loss_val = loss.detach().item()
        else:
            loss_val = float(loss)
        loss_val = min(max(loss_val, 0.0), 80.0)
        return math.exp(loss_val)

    @staticmethod
    def calculate_router_entropy(router_logits: torch.Tensor, eps: float = 1e-9) -> float:
        """
        Calcula la Entropía de Shannon del Router: H(g(x)) = - sum g_i * log(g_i + eps).
        """
        probs = F.softmax(router_logits.detach(), dim=-1)
        entropy_per_token = -(probs * torch.log(probs + eps)).sum(dim=-1)
        return entropy_per_token.mean().item()

    def calculate_composite_novelty(
        self,
        perplexity: Optional[float] = None,
        router_entropy: Optional[float] = None,
        confidence: Optional[float] = None,
        user_feedback: Optional[bool] = None,
    ) -> Tuple[float, bool, str]:
        """
        Calcula una puntuación de novedad compuesta normalizada [0.0, 1.0].
        Retorna: (puntuacion_novedad, requiere_destilacion, motivo)
        """
        # 1. Feedback explícito negativo es veto inmediato
        if user_feedback is False:
            return 1.0, True, "Rechazo explícito del usuario (feedback negativo)."

        norm_ppl = min(max((perplexity or 0.0) / (self.config.perplexity_threshold * 2.0), 0.0), 1.0)
        norm_entropy = min(max((router_entropy or 0.0) / (self.config.router_entropy_threshold * 1.5), 0.0), 1.0)
        conf_penalty = 1.0 - (confidence if confidence is not None else 1.0)

        composite_score = (
            self.config.weight_perplexity * norm_ppl
            + self.config.weight_entropy * norm_entropy
            + self.config.weight_confidence * conf_penalty
        )

        reasons = []
        if perplexity is not None and perplexity > self.config.perplexity_threshold:
            reasons.append(f"PPL elevada ({perplexity:.2f} > {self.config.perplexity_threshold:.2f})")
        if router_entropy is not None and router_entropy > self.config.router_entropy_threshold:
            reasons.append(f"Entropía dispersa ({router_entropy:.2f} > {self.config.router_entropy_threshold:.2f})")
        if confidence is not None and confidence < self.config.confidence_threshold:
            reasons.append(f"Confianza deficiente ({confidence:.2f} < {self.config.confidence_threshold:.2f})")

        is_novel = len(reasons) > 0 or composite_score > 0.60
        motivo = " | ".join(reasons) if reasons else "Inferencia nominal."
        return round(composite_score, 4), is_novel, motivo

    def is_novel_or_failed(
        self,
        perplexity: Optional[float] = None,
        router_entropy: Optional[float] = None,
        user_feedback: Optional[bool] = None,
    ) -> Tuple[bool, str]:
        """Interfaz simplificada compatible."""
        _, is_novel, reason = self.calculate_composite_novelty(
            perplexity=perplexity, router_entropy=router_entropy, user_feedback=user_feedback
        )
        return is_novel, reason


class ExperienceBuffer:
    """
    Almacén persistente transaccional append-only para experiencias episódicas.
    Cumple con el esquema v2: validación formal, deduplicación, identificadores UUID
    y filtrado de registros no validados.
    """

    def __init__(self, buffer_file_path: str = "./experience_buffer.jsonl") -> None:
        self.buffer_file_path = os.path.abspath(buffer_file_path)
        os.makedirs(os.path.dirname(self.buffer_file_path), exist_ok=True)
        if not os.path.exists(self.buffer_file_path):
            with open(self.buffer_file_path, "w", encoding="utf-8") as f:
                pass
        self._seen_hashes = set()
        self._load_existing_hashes()

    def _load_existing_hashes(self) -> None:
        if os.path.exists(self.buffer_file_path):
            with open(self.buffer_file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            data = json.loads(line)
                            p = data.get("prompt", "")
                            h = hashlib.sha256("".join(p.lower().split()).encode("utf-8")).hexdigest()
                            self._seen_hashes.add(h)
                        except Exception:
                            continue

    def add_samples(self, samples: List[Dict[str, Any]]) -> int:
        """Añade registros validados asegurando deduplicación."""
        if not samples:
            return 0

        valid_records: List[ExperienceRecord] = []
        for s in samples:
            try:
                # Convertir prompt y respuesta si vienen en formato legacy
                if "answer" not in s and "completion" in s:
                    s["answer"] = s["completion"]
                record = ExperienceRecord(**s)
                h = hashlib.sha256("".join(record.prompt.lower().split()).encode("utf-8")).hexdigest()
                if h not in self._seen_hashes and record.validated:
                    self._seen_hashes.add(h)
                    valid_records.append(record)
            except Exception as e:
                # Registro corrupto o inválido descartado
                continue

        if not valid_records:
            return 0

        with open(self.buffer_file_path, "a", encoding="utf-8") as f:
            for rec in valid_records:
                f.write(rec.model_dump_json() + "\n")
                f.flush()

        return len(valid_records)

    def add_sample(
        self,
        prompt: str,
        answer: str,
        domain: str = "general",
        quality_score: float = 0.90,
        teacher: str = "synthetic_teacher",
        thought_process: Optional[str] = None,
    ) -> bool:
        """Añade una muestra individual validada."""
        count = self.add_samples([{
            "prompt": prompt,
            "answer": answer,
            "domain": domain,
            "quality_score": quality_score,
            "teacher": teacher,
            "thought_process": thought_process,
            "validated": True,
        }])
        return count > 0

    def get_all(self) -> List[Dict[str, Any]]:
        """Recupera todos los registros válidos."""
        if not os.path.exists(self.buffer_file_path):
            return []
        records = []
        with open(self.buffer_file_path, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    try:
                        records.append(json.loads(line_str))
                    except json.JSONDecodeError:
                        continue
        return records

    def get_validated_samples(self) -> List[Dict[str, Any]]:
        """Retorna exclusivamente los registros con validated == True."""
        all_recs = self.get_all()
        return [r for r in all_recs if r.get("validated", True)]

    def clear(self) -> None:
        """Vacía de forma segura el buffer y reinicia hashes."""
        with open(self.buffer_file_path, "w", encoding="utf-8") as f:
            f.truncate(0)
        self._seen_hashes.clear()

    def size(self) -> int:
        """Retorna el número de registros válidos."""
        return len(self.get_all())


class BufferDataset(Dataset):
    """
    Dataset de PyTorch con enmascaramiento estricto:
    - Prompt tokens: label = -100 (ignorados en Loss).
    - Target tokens (answer): token IDs de respuesta como labels.
    """

    def __init__(
        self,
        experiences: List[Dict[str, Any]],
        tokenizer: Any,
        max_length: int = 512,
    ) -> None:
        self.experiences = experiences
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0

    def __len__(self) -> int:
        return len(self.experiences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.experiences[idx]
        prompt_text = item.get("prompt", "")
        # Obtener respuesta priorizando answer sobre completion
        answer_text = item.get("answer") or item.get("completion") or ""
        target_text = f" {answer_text}"

        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=True)
        target_ids = self.tokenizer.encode(target_text, add_special_tokens=False)

        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids

        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    @classmethod
    def collate_fn(cls, batch: List[Dict[str, torch.Tensor]], pad_token_id: int = 0) -> Dict[str, torch.Tensor]:
        """Agrupa y aplica padding dinámico uniforme."""
        max_len = max(x["input_ids"].size(0) for x in batch)
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for item in batch:
            ids = item["input_ids"]
            lbl = item["labels"]
            seq_len = ids.size(0)
            pad_len = max_len - seq_len

            padded_ids = torch.cat([ids, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
            padded_mask = torch.cat([torch.ones(seq_len, dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)])
            padded_lbl = torch.cat([lbl, torch.full((pad_len,), -100, dtype=torch.long)])

            batch_input_ids.append(padded_ids)
            batch_attention_mask.append(padded_mask)
            batch_labels.append(padded_lbl)

        return {
            "input_ids": torch.stack(batch_input_ids, dim=0),
            "attention_mask": torch.stack(batch_attention_mask, dim=0),
            "labels": torch.stack(batch_labels, dim=0),
        }
