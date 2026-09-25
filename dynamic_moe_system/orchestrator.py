"""
MÓDULO: dynamic_moe_system/orchestrator.py
DESCRIPCIÓN: Punto de entrada principal y orquestador del ciclo de vida continuo MoE.
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import threading
import torch
import torch.nn as nn

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.router_calibrator import apply_confidence_gate, compute_router_metrics
from dynamic_moe_system.moe_consolidator import MoEConsolidator
from dynamic_moe_system.teacher_distiller import FrontierTeacherClient
from dynamic_moe_system.telemetry_and_buffer import NoveltyDetector, ExperienceBuffer
from dynamic_moe_system.autonomous_trainer import AutonomousTrainer
from dynamic_moe_system.config import MoESystemConfig
from dynamic_moe_system.hardware import detect_hardware, HardwareProfile
from dynamic_moe_system.telemetry import TelemetryLogger


class SelfEvolvingMoESystem:
    """
    Sistema autónomo de MoE autoevolutivo de ciclo cerrado.
    Unifica inferencia protegida, destilación de frontera, autoentrenamiento transaccional
    y mantenimiento de VRAM mediante adaptadores universales MoE.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: Optional[MoESystemConfig] = None,
        teacher_client: Optional[FrontierTeacherClient] = None,
        buffer_threshold: int = 10,
        gc_query_interval: int = 20,
        vram_threshold_pct: float = 85.0,
        max_allowed_experts: int = 8,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or MoESystemConfig()

        # Configurar adaptadores y perfil de hardware
        self.adapter = get_moe_adapter(self.model)
        self.hardware = detect_hardware()
        self.logger = TelemetryLogger(log_file_path=self.config.telemetry.json_log_file)

        self.gc_query_interval = gc_query_interval
        self.vram_threshold_pct = vram_threshold_pct
        self.max_allowed_experts = max_allowed_experts

        self.teacher_client = teacher_client or FrontierTeacherClient(
            mock_mode=self.config.teacher.mock_mode,
            min_quality_score=self.config.teacher.min_quality_score,
        )

        self.inference_lock = threading.Lock()

        # Subsistemas modulares
        self.consolidator = MoEConsolidator(self.model, config=self.config.utility)
        self.novelty_detector = NoveltyDetector(config=self.config.novelty)
        self.buffer = ExperienceBuffer(buffer_file_path=self.config.buffer.file_path)

        self.trainer = AutonomousTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            buffer=self.buffer,
            inference_lock=self.inference_lock,
            training_config=self.config.training,
            routing_config=self.config.routing,
            buffer_threshold=buffer_threshold or self.config.buffer.threshold,
            telemetry_logger=self.logger,
        )

        self.query_counter = 0

    def get_hardware_profile(self) -> HardwareProfile:
        return detect_hardware()

    def generate_local(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        delta_threshold: float = 0.25,
    ) -> Tuple[str, Optional[float], Optional[float], Dict[str, Any]]:
        """
        Inferencia local protegida con métricas de enrutamiento y compuerta de confianza.
        """
        device = next(self.model.parameters()).device
        self.model.eval()

        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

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
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

        for h in hooks:
            h.remove()

        avg_entropy: Optional[float] = None
        routing_metrics: Dict[str, Any] = {}

        for layer_idx, (name, block) in enumerate(moe_blocks):
            r_logits = router_outputs.get(name)
            if r_logits is not None:
                if isinstance(r_logits, (tuple, list)):
                    r_logits = r_logits[0]
                num_experts = self.adapter.get_num_experts(layer_idx)
                if num_experts > 2:
                    new_expert_idx = num_experts - 1
                    r_logits = apply_confidence_gate(r_logits, new_expert_idx, delta_threshold=delta_threshold)

                # Registrar telemetría
                top_indices = torch.topk(r_logits, k=min(2, num_experts), dim=-1).indices
                self.consolidator.record_routing(layer_idx, top_indices)

                # Calcular métricas del router
                metrics = compute_router_metrics(r_logits)
                routing_metrics[f"layer_{layer_idx}"] = metrics
                ent = metrics["router_entropy"]
                avg_entropy = ent if avg_entropy is None else (avg_entropy + ent) / 2.0

        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        loss = nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        ppl = self.novelty_detector.calculate_perplexity(loss)

        generated_ids = logits.argmax(dim=-1)
        response_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)

        return response_text, ppl, avg_entropy, routing_metrics

    def process_query(
        self,
        prompt: str,
        user_feedback: Optional[bool] = None,
        max_new_tokens: int = 64,
    ) -> Dict[str, Any]:
        """
        Orquesta el ciclo de inferencia y autoaprendizaje reactivo continuo.
        """
        self.query_counter += 1
        training_triggered = False

        with self.inference_lock:
            local_resp, ppl, entropy, routing_meta = self.generate_local(prompt, max_new_tokens=max_new_tokens)

        # Detección multifactorial
        composite_score, needs_teacher, reason = self.novelty_detector.calculate_composite_novelty(
            perplexity=ppl, router_entropy=entropy, user_feedback=user_feedback
        )

        final_response = local_resp
        source = "local"
        concept_domain = None

        if needs_teacher:
            teacher_resp = self.teacher_client.distill(failed_query=prompt)
            final_response = teacher_resp.immediate_answer
            source = "frontier_teacher"
            concept_domain = teacher_resp.concept_domain

            # Inserción estructurada con validación en el buffer
            samples = [
                {
                    "prompt": p.prompt,
                    "answer": p.answer,
                    "domain": concept_domain,
                    "task_type": p.task_type,
                    "quality_score": p.quality_score,
                    "teacher": self.teacher_client.model_name,
                    "validated": True,
                }
                for p in teacher_resp.training_pairs
            ]
            self.buffer.add_samples(samples)

            if self.buffer.size() >= self.trainer.buffer_threshold:
                train_result = self.trainer.train_cycle()
                training_triggered = (train_result.get("status") == "success")

        # Mantenimiento de ciclo de vida
        profile = self.get_hardware_profile()
        if (self.query_counter % self.gc_query_interval == 0) or (profile.vram_usage_pct > self.vram_threshold_pct):
            self.consolidator.run_garbage_collection(max_allowed_experts=self.max_allowed_experts)

        event_data = {
            "query_id": self.query_counter,
            "source": source,
            "domain": concept_domain,
            "perplexity": ppl,
            "router_entropy": entropy,
            "training_triggered": training_triggered,
            "buffer_size": self.buffer.size(),
        }
        self.logger.log_inference(event_data)

        return {
            "source": source,
            "response": final_response,
            "concept_domain": concept_domain,
            "reason": reason if needs_teacher else "ok",
            "composite_novelty_score": composite_score,
            "perplexity": ppl,
            "router_entropy": entropy,
            "routing_metrics": routing_meta,
            "training_triggered": training_triggered,
            "buffer_size": self.buffer.size(),
        }
