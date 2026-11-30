"""Rigorous MoE evaluation with token-weighted loss and hook hygiene."""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.hardware import detect_hardware
from dynamic_moe_system.hooks import capture_router_outputs
from dynamic_moe_system.router_calibrator import compute_router_metrics
from dynamic_moe_system.tokenization import tokenize_prompt_target


class MoEEvaluator:
    """Quantitative evaluator for MoE models.

    Loss and perplexity are computed from the *sum* of target-token NLL divided
    by the *number of target tokens*, not as a mean of per-sample means.  Short
    and long answers therefore contribute proportionally.
    """

    def __init__(self, model: nn.Module, tokenizer: Any, max_length: int | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.adapter = get_moe_adapter(model)
        self.max_length = max_length

    def evaluate_dataset(self, samples: list[dict[str, str]]) -> dict[str, Any]:
        self.model.eval()
        parameters = list(self.model.parameters())
        if not parameters:
            raise ValueError("Model has no parameters; cannot evaluate.")
        device = parameters[0].device

        total_nll = 0.0
        total_target_tokens = 0
        total_time_sec = 0.0
        skipped = 0
        skipped_reasons: dict[str, int] = {}
        router_entropy: list[float] = []
        routing_confidence: list[float] = []
        utilization: list[float] = []
        imbalance: list[float] = []

        moe_blocks = self.adapter.get_all_moe_blocks()

        with capture_router_outputs(moe_blocks) as router_outputs:
            with torch.no_grad():
                for item in samples:
                    prompt = item.get("prompt", "")
                    target = item.get("target") or item.get("answer") or ""
                    tokenized = tokenize_prompt_target(
                        self.tokenizer, prompt, target, max_length=self.max_length
                    )
                    if tokenized.skipped:
                        skipped += 1
                        key = tokenized.skipped_reason or "unknown"
                        skipped_reasons[key] = skipped_reasons.get(key, 0) + 1
                        continue

                    input_ids = torch.tensor([tokenized.input_ids], dtype=torch.long, device=device)
                    labels = torch.tensor([tokenized.labels], dtype=torch.long, device=device)
                    attention_mask = torch.ones_like(input_ids)

                    router_outputs.clear()
                    t0 = time.perf_counter()
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    )
                    elapsed = time.perf_counter() - t0
                    total_time_sec += elapsed

                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    nll = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    count = int((shift_labels != -100).sum().item())
                    if count <= 0:
                        skipped += 1
                        skipped_reasons["zero_shifted_target_tokens"] = (
                            skipped_reasons.get("zero_shifted_target_tokens", 0) + 1
                        )
                        continue
                    loss_value = float(nll.item())
                    if math.isnan(loss_value) or math.isinf(loss_value):
                        skipped += 1
                        skipped_reasons["nan_or_inf_loss"] = skipped_reasons.get("nan_or_inf_loss", 0) + 1
                        continue

                    total_nll += loss_value
                    total_target_tokens += count

                    for block_name, _block in moe_blocks:
                        r_logits = router_outputs.get(block_name)
                        if r_logits is None:
                            continue
                        if isinstance(r_logits, (tuple, list)):
                            r_logits = r_logits[0]
                        metrics = compute_router_metrics(r_logits)
                        router_entropy.append(metrics["router_entropy"])
                        routing_confidence.append(metrics["routing_confidence"])
                        utilization.append(metrics["expert_utilization_pct"])
                        imbalance.append(metrics["load_imbalance_cv"])

        if total_target_tokens == 0:
            raise ValueError(
                f"No target tokens could be evaluated ({skipped} samples skipped: {skipped_reasons})."
            )

        avg_loss = total_nll / total_target_tokens
        ppl = math.exp(min(avg_loss, 80.0))
        evaluated = max(len(samples) - skipped, 1)
        tokens_per_sec = (total_target_tokens / total_time_sec) if total_time_sec > 0 else 0.0
        latency_ms = total_time_sec / evaluated * 1000.0
        hardware = detect_hardware()

        return {
            "num_samples": len(samples),
            "num_evaluated": len(samples) - skipped,
            "num_skipped": skipped,
            "skipped_reasons": skipped_reasons,
            "num_target_tokens": total_target_tokens,
            "total_nll": round(total_nll, 6),
            "avg_loss": round(avg_loss, 6),
            "perplexity": round(ppl, 4),
            "router_entropy": round(_mean(router_entropy), 4),
            "routing_confidence": round(_mean(routing_confidence), 4),
            "expert_utilization_pct": round(_mean(utilization), 2),
            "load_imbalance_cv": round(_mean(imbalance), 4),
            "tokens_per_sec": round(tokens_per_sec, 2),
            "avg_latency_ms": round(latency_ms, 4),
            "vram_allocated_mb": hardware.vram_allocated_mb,
            "ram_usage_pct": hardware.ram_usage_pct,
            "num_experts": self.adapter.get_num_experts(0) if moe_blocks else 0,
            "metrics_source": "measured",
        }

    @staticmethod
    def compare_benchmarks(
        before_general: dict[str, Any],
        after_general: dict[str, Any],
        before_specialized: dict[str, Any],
        after_specialized: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute retention and specialization deltas from measured losses."""
        loss_gen_before = float(before_general["avg_loss"])
        loss_gen_after = float(after_general["avg_loss"])
        loss_spec_before = float(before_specialized["avg_loss"])
        loss_spec_after = float(after_specialized["avg_loss"])

        # Retention is capped at 100%; catastrophic forgetting is negative.
        relative_change = (loss_gen_after - loss_gen_before) / max(loss_gen_before, 1e-9)
        retention_pct = round(max(min(1.0 - relative_change, 1.0), 0.0) * 100.0, 2)
        forgetting_pct = round(max(relative_change, 0.0) * 100.0, 2)

        spec_gain = loss_spec_before - loss_spec_after
        spec_gain_pct = round((spec_gain / max(loss_spec_before, 1e-9)) * 100.0, 2)

        return {
            "retention_pct": retention_pct,
            "forgetting_pct": forgetting_pct,
            "loss_general_before": round(loss_gen_before, 6),
            "loss_general_after": round(loss_gen_after, 6),
            "specialization_gain": round(spec_gain, 6),
            "specialization_gain_pct": spec_gain_pct,
            "loss_specialized_before": round(loss_spec_before, 6),
            "loss_specialized_after": round(loss_spec_after, 6),
            "ppl_general_before": before_general["perplexity"],
            "ppl_general_after": after_general["perplexity"],
            "ppl_specialized_before": before_specialized["perplexity"],
            "ppl_specialized_after": after_specialized["perplexity"],
            "metrics_source": "measured",
        }


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0
