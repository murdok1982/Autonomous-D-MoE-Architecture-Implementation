"""
MÓDULO: telemetry_and_buffer.py
DESCRIPCIÓN: Detección de novedad, cálculo de perplejidad/entropía de enrutamiento y buffer episódico transaccional.
OBJETIVO: Detectar vacíos de conocimiento e inferencias dudosas y almacenar experiencias de entrenamiento.
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class NoveltyDetector:
    """
    Detector de novedad y dispersión de enrutamiento.
    Mide la perplejidad del modelo, la entropía de Shannon del router y procesa feedback explícito.
    """

    def __init__(
        self,
        perplexity_threshold: float = 35.0,
        entropy_threshold: float = 2.0,
    ) -> None:
        self.perplexity_threshold = float(perplexity_threshold)
        self.entropy_threshold = float(entropy_threshold)

    @staticmethod
    def calculate_perplexity(loss: Union[float, torch.Tensor]) -> float:
        """Calcula la perplejidad PPL = exp(loss_CE)."""
        if isinstance(loss, torch.Tensor):
            loss_val = loss.detach().item()
        else:
            loss_val = float(loss)
        # Limitar para evitar overflow
        loss_val = min(loss_val, 80.0)
        return math.exp(loss_val)

    @staticmethod
    def calculate_router_entropy(router_logits: torch.Tensor, eps: float = 1e-9) -> float:
        """
        Calcula la Entropía de Shannon del Router:
        H(g(x)) = - sum g_i * log(g_i + eps)
        Si H es alto, indica dispersión e incapacidad de especialización.
        """
        probs = F.softmax(router_logits.detach(), dim=-1)
        entropy_per_token = -(probs * torch.log(probs + eps)).sum(dim=-1)
        return entropy_per_token.mean().item()

    def is_novel_or_failed(
        self,
        perplexity: Optional[float] = None,
        router_entropy: Optional[float] = None,
        user_feedback: Optional[bool] = None,
    ) -> Tuple[bool, str]:
        """
        Determina si una inferencia requiere destilación desde modelo frontera.

        Returns:
            Tuple (necesita_destilacion: bool, motivo: str)
        """
        # 1. Retroalimentación explícita del usuario
        if user_feedback is False:
            return True, "Rechazo explícito del usuario (feedback negativo)."

        # 2. Perplejidad anómala
        if perplexity is not None and perplexity > self.perplexity_threshold:
            return True, f"Perplejidad elevada ({perplexity:.2f} > {self.perplexity_threshold:.2f})."

        # 3. Dispersión y colapso de enrutamiento por entropía
        if router_entropy is not None and router_entropy > self.entropy_threshold:
            return True, f"Entropía excesiva en router ({router_entropy:.2f} > {self.entropy_threshold:.2f})."

        return False, "Inferencia dentro de parámetros normales."


class ExperienceBuffer:
    """
    Almacén persistente transaccional append-only para experiencias episódicas.
    Guarda pares sintéticos en formato JSON Lines (.jsonl).
    """

    def __init__(self, buffer_file_path: str = "./experience_buffer.jsonl") -> None:
        self.buffer_file_path = os.path.abspath(buffer_file_path)
        os.makedirs(os.path.dirname(self.buffer_file_path), exist_ok=True)
        if not os.path.exists(self.buffer_file_path):
            with open(self.buffer_file_path, "w", encoding="utf-8") as f:
                pass

    def add_samples(self, samples: List[Dict[str, Any]]) -> int:
        """Añade una lista de muestras de manera transaccional y atómica."""
        if not samples:
            return 0
        with open(self.buffer_file_path, "a", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                f.flush()
        return len(samples)

    def add_sample(self, prompt: str, thought_process: str, completion: str, domain: str = "general") -> None:
        """Añade una muestra individual."""
        record = {
            "prompt": prompt,
            "thought_process": thought_process,
            "completion": completion,
            "domain": domain,
        }
        self.add_samples([record])

    def get_all(self) -> List[Dict[str, Any]]:
        """Recupera todas las muestras almacenadas en el buffer."""
        if not os.path.exists(self.buffer_file_path):
            return []
        records = []
        with open(self.buffer_file_path, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    records.append(json.loads(line_str))
        return records

    def clear(self) -> None:
        """Vacía de forma segura el contenido del buffer."""
        with open(self.buffer_file_path, "w", encoding="utf-8") as f:
            f.truncate(0)

    def size(self) -> int:
        """Retorna el número de registros en el buffer."""
        if not os.path.exists(self.buffer_file_path):
            return 0
        count = 0
        with open(self.buffer_file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
        return count


class BufferDataset(Dataset):
    """
    Dataset de PyTorch con enmascaramiento estricto:
    - Los tokens de prompt y de relleno (padding) tienen label = -100 (ignorados en Loss).
    - Los tokens de respuesta (thought_process + completion) mantienen sus token IDs como labels.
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
        self.pad_token_id = getattr(tokenizer, "pad_token_id", 0)
        if self.pad_token_id is None:
            self.pad_token_id = 0

    def __len__(self) -> int:
        return len(self.experiences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.experiences[idx]
        prompt_text = item.get("prompt", "")
        # Enriquecer respuesta con thought process y completion
        thought = item.get("thought_process", "")
        completion = item.get("completion", "")

        target_text = f" <thought>{thought}</thought>\n{completion}"

        # Tokenización separada para delimitar la frontera de enmascaramiento
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=True)
        target_ids = self.tokenizer.encode(target_text, add_special_tokens=False)

        # Concatenación
        input_ids = prompt_ids + target_ids
        # Labels: -100 para prompt, target_ids para la respuesta
        labels = [-100] * len(prompt_ids) + target_ids

        # Truncamiento si excede max_length
        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    @classmethod
    def collate_fn(cls, batch: List[Dict[str, torch.Tensor]], pad_token_id: int = 0) -> Dict[str, torch.Tensor]:
        """Agrupa y aplica padding dinámico uniforme sobre el lote."""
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
