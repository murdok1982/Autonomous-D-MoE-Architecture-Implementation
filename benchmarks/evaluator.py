"""
MÓDULO: benchmarks/evaluator.py
DESCRIPCIÓN: Evaluador riguroso de retención de conocimiento, especialización y rendimiento MoE.
"""

from typing import Dict, List, Optional, Tuple, Any
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.router_calibrator import compute_router_metrics
from dynamic_moe_system.hardware import detect_hardware


class MoEEvaluator:
    """
    Evaluador cuantitativo de arquitecturas MoE.
    Calcula pérdida, perplejidad, entropía del router, utilización, latencia y rendimiento de hardware.
    """

    def __init__(self, model: nn.Module, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.adapter = get_moe_adapter(model)

    def evaluate_dataset(self, samples: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Ejecuta la evaluación integral sobre una lista de pares prompt-target.
        """
        self.model.eval()
        device = next(self.model.parameters()).device

        total_loss = 0.0
        total_tokens = 0
        total_time_sec = 0.0
        router_entropy_list = []
        routing_confidence_list = []
        utilization_list = []

        moe_blocks = self.adapter.get_all_moe_blocks()
        router_outputs: Dict[str, torch.Tensor] = {}
        hooks = []

        def make_hook(name: str):
            def hook(module: nn.Module, inp: Any, out: Any):
                router_outputs[name] = out
            return hook

        for name, block in moe_blocks:
            router = getattr(block, "gate", None)
            if router is not None:
                hooks.append(router.register_forward_hook(make_hook(name)))

        with torch.no_grad():
            for item in samples:
                prompt = item["prompt"]
                target = item["target"]
                full_text = f"{prompt} {target}"

                # Codificación
                inputs = self.tokenizer(full_text, return_tensors="pt")
                input_ids = inputs["input_ids"].to(device)
                seq_len = input_ids.size(1)

                prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
                labels = input_ids.clone()
                labels[0, : len(prompt_ids)] = -100  # Enmascarar prompt en la loss

                router_outputs.clear()
                t0 = time.perf_counter()
                outputs = self.model(input_ids=input_ids, labels=labels)
                elapsed = time.perf_counter() - t0

                total_time_sec += elapsed
                total_tokens += seq_len

                if hasattr(outputs, "loss") and outputs.loss is not None:
                    loss_val = outputs.loss.item()
                else:
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    loss_val = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    ).item()

                if not (math.isnan(loss_val) or math.isinf(loss_val)):
                    total_loss += loss_val

                # Extraer métricas de router
                for b_name, _ in moe_blocks:
                    r_logits = router_outputs.get(b_name)
                    if r_logits is not None:
                        m = compute_router_metrics(r_logits)
                        router_entropy_list.append(m["router_entropy"])
                        routing_confidence_list.append(m["routing_confidence"])
                        utilization_list.append(m["expert_utilization_pct"])

        for h in hooks:
            h.remove()

        n_samples = max(len(samples), 1)
        avg_loss = total_loss / n_samples
        ppl = math.exp(min(avg_loss, 80.0))
        tokens_per_sec = (total_tokens / total_time_sec) if total_time_sec > 0 else 0.0
        avg_latency_ms = (total_time_sec / n_samples * 1000.0)

        hw = detect_hardware()

        return {
            "num_samples": len(samples),
            "avg_loss": round(avg_loss, 4),
            "perplexity": round(ppl, 2),
            "router_entropy": round(float(sum(router_entropy_list) / max(len(router_entropy_list), 1)), 4),
            "routing_confidence": round(float(sum(routing_confidence_list) / max(len(routing_confidence_list), 1)), 4),
            "expert_utilization_pct": round(float(sum(utilization_list) / max(len(utilization_list), 1)), 2),
            "tokens_per_sec": round(tokens_per_sec, 2),
            "avg_latency_ms": round(avg_latency_ms, 2),
            "vram_allocated_mb": hw.vram_allocated_mb,
            "ram_usage_pct": hw.ram_usage_pct,
            "num_experts": self.adapter.get_num_experts(0) if moe_blocks else 0,
        }

    @staticmethod
    def compare_benchmarks(
        before_general: Dict[str, Any],
        after_general: Dict[str, Any],
        before_specialized: Dict[str, Any],
        after_specialized: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Calcula rigurosamente métricas de retención y ganancia de especialización.
        """
        loss_gen_before = before_general["avg_loss"]
        loss_gen_after = after_general["avg_loss"]
        loss_spec_before = before_specialized["avg_loss"]
        loss_spec_after = after_specialized["avg_loss"]

        # Retención: Ratio de preservación (1.0 = retención perfecta o mejora, < 1.0 = degradación)
        if loss_gen_before > 0:
            retention_ratio = min(max(1.0 - max(0.0, (loss_gen_after - loss_gen_before) / loss_gen_before), 0.0), 1.0)
            retention_pct = round(retention_ratio * 100.0, 2)
        else:
            retention_pct = 100.0

        # Ganancia de especialización: Reducción absoluta y porcentual de pérdida
        spec_gain = loss_spec_before - loss_spec_after
        spec_gain_pct = round((spec_gain / max(loss_spec_before, 1e-6)) * 100.0, 2)

        return {
            "retention_pct": retention_pct,
            "loss_general_before": loss_gen_before,
            "loss_general_after": loss_gen_after,
            "specialization_gain": round(spec_gain, 4),
            "specialization_gain_pct": spec_gain_pct,
            "loss_specialized_before": loss_spec_before,
            "loss_specialized_after": loss_spec_after,
            "ppl_general_before": before_general["perplexity"],
            "ppl_general_after": after_general["perplexity"],
            "ppl_specialized_before": before_specialized["perplexity"],
            "ppl_specialized_after": after_specialized["perplexity"],
        }
