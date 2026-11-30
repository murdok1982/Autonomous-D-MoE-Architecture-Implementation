"""
MÓDULO: dynamic_moe_system/orchestrator.py
DESCRIPCIÓN: Punto de entrada principal y orquestador del ciclo de vida continuo MoE.
"""

import threading
from typing import Any

import torch
import torch.nn as nn

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.autonomous_trainer import AutonomousTrainer
from dynamic_moe_system.config import MoESystemConfig
from dynamic_moe_system.continual_learning import ContinualLearningEngine
from dynamic_moe_system.hardware import HardwareProfile, detect_hardware
from dynamic_moe_system.hooks import capture_router_outputs
from dynamic_moe_system.moe_consolidator import MoEConsolidator
from dynamic_moe_system.neurogenesis import (
    ExpertFactory,
    ExpertRegistry,
    NoveltyObservation,
    SpecializationAnalyzer,
)
from dynamic_moe_system.router_calibrator import apply_confidence_gate, compute_router_metrics
from dynamic_moe_system.routing import AdaptiveRouter, RoutingPolicy
from dynamic_moe_system.teacher_distiller import FrontierTeacherClient
from dynamic_moe_system.telemetry import TelemetryLogger
from dynamic_moe_system.telemetry_and_buffer import ExperienceBuffer, NoveltyDetector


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
        config: MoESystemConfig | None = None,
        teacher_client: FrontierTeacherClient | None = None,
        buffer_threshold: int = 10,
        gc_query_interval: int = 20,
        vram_threshold_pct: float = 85.0,
        max_allowed_experts: int = 8,
        mode: str = "synthetic",
        validation_dataset: Any | None = None,
        validation_dataset_id: str | None = None,
        task_loaders: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or MoESystemConfig()
        self.mode = mode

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
            timeout=self.config.teacher.timeout,
            max_retries=self.config.teacher.max_retries,
            requests_per_minute=self.config.teacher.requests_per_minute,
        )
        teacher_is_synthetic = bool(getattr(self.teacher_client, "is_synthetic", True))
        if mode == "real_model" and teacher_is_synthetic and not self.config.teacher.allow_mock_in_production:
            raise ValueError(
                "A synthetic/mock teacher cannot be used in real_model mode without explicit "
                "config.teacher.allow_mock_in_production=True."
            )

        self.inference_lock = threading.Lock()

        # Subsistemas modulares
        self.consolidator = MoEConsolidator(self.model, config=self.config.utility)
        self.novelty_detector = NoveltyDetector(config=self.config.novelty)
        self.adaptive_router = AdaptiveRouter(config=self.config.routing)
        self.specialization_analyzer = SpecializationAnalyzer(config=self.config.neurogenesis)
        self.buffer = ExperienceBuffer(buffer_file_path=self.config.buffer.file_path)
        self.continual_engine = ContinualLearningEngine(self.model, self.config.continual)

        self.trainer = AutonomousTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            buffer=self.buffer,
            inference_lock=self.inference_lock,
            training_config=self.config.training,
            routing_config=self.config.routing,
            buffer_threshold=buffer_threshold or self.config.buffer.threshold,
            telemetry_logger=self.logger,
            validation_dataset=validation_dataset,
            validation_dataset_id=validation_dataset_id,
            continual_engine=self.continual_engine,
            task_loaders=task_loaders,
        )

        self.query_counter = 0

    def get_hardware_profile(self) -> HardwareProfile:
        return detect_hardware()

    def generate_local(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        delta_threshold: float = 0.25,
    ) -> tuple[str, float | None, float | None, dict[str, Any]]:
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

        with capture_router_outputs(moe_blocks) as router_outputs:
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

        avg_entropy: float | None = None
        routing_metrics: dict[str, Any] = {}

        for layer_idx, (name, _block) in enumerate(moe_blocks):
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
                adaptive = self.adaptive_router.route(r_logits, policy=RoutingPolicy.CALIBRATED)
                metrics["adaptive_routing"] = adaptive.metrics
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

    def evaluate_neurogenesis(
        self,
        perplexity: float | None,
        router_entropy: float | None,
        confidence: float | None = None,
        user_feedback: bool | None = None,
        evidence_count: int = 1,
        domain: str = "general",
    ) -> dict[str, Any]:
        """Evaluate whether the evidence justifies a new expert.

        This is a proposal API; it does not mutate the model.  Call
        :meth:`create_specialized_expert` to commit a creation.
        """
        observation = NoveltyObservation(
            score=0.0,
            evidence_count=evidence_count,
            domain=domain,
            perplexity=perplexity,
            router_entropy=router_entropy,
            confidence=confidence,
            user_feedback=user_feedback,
        )
        score, _novel, _reason = self.novelty_detector.calculate_composite_novelty(
            perplexity=perplexity,
            router_entropy=router_entropy,
            confidence=confidence,
            user_feedback=user_feedback,
        )
        observation.score = score
        verdict = self.specialization_analyzer.observe(
            observation,
            current_experts=self.adapter.get_num_experts(0),
            max_experts=self.max_allowed_experts,
        )
        return verdict.to_dict()

    def create_specialized_expert(self, domain: str, initializer: str = "fresh") -> dict[str, Any]:
        """Create and register one expert using the neurogenesis factory."""
        registry = ExpertRegistry(
            self.config.lifecycle.state_file,
            max_total=self.config.neurogenesis.max_experts_total,
        )
        factory = ExpertFactory(registry, initializer=initializer)
        result = factory.create(self.adapter, domain=domain)
        return result.to_dict()

    def process_query(
        self,
        prompt: str,
        user_feedback: bool | None = None,
        max_new_tokens: int = 64,
    ) -> dict[str, Any]:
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
                    "teacher": teacher_resp.teacher_model,
                    "teacher_type": teacher_resp.teacher_type,
                    "provenance": teacher_resp.provenance,
                    "validation_method": teacher_resp.validation_status,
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
            "mode": self.mode,
            "teacher_provenance": (
                teacher_resp.provenance_dict() if needs_teacher else None
            ),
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
            "mode": self.mode,
            "teacher_provenance": (
                teacher_resp.provenance_dict() if needs_teacher else None
            ),
        }
