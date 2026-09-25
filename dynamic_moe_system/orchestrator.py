"""
MÓDULO: orchestrator.py
DESCRIPCIÓN: Punto de entrada principal, orquestación de inferencia y ciclo de vida de autoaprendizaje.
OBJETIVO: Coordinar inferencia local con compuerta de confianza, destilación reactiva y mantenimiento de VRAM.
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import threading
import torch
import torch.nn as nn

from dynamic_moe_system.tensor_surgeon import DynamicMoESurgeon
from dynamic_moe_system.router_calibrator import apply_confidence_gate
from dynamic_moe_system.moe_consolidator import MoEConsolidator
from dynamic_moe_system.teacher_distiller import FrontierTeacherClient
from dynamic_moe_system.telemetry_and_buffer import NoveltyDetector, ExperienceBuffer
from dynamic_moe_system.autonomous_trainer import AutonomousTrainer


class SelfEvolvingMoESystem:
    """
    Sistema autónomo de MoE autoevolutivo de ciclo cerrado.
    Unifica inferencia local protegida, destilación de frontera y autoentrenamiento en caliente.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        teacher_client: Optional[FrontierTeacherClient] = None,
        buffer_threshold: int = 10,
        gc_query_interval: int = 20,
        vram_threshold_pct: float = 85.0,
        max_allowed_experts: int = 8,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.teacher_client = teacher_client or FrontierTeacherClient(mock_mode=True)
        self.gc_query_interval = gc_query_interval
        self.vram_threshold_pct = vram_threshold_pct
        self.max_allowed_experts = max_allowed_experts

        # Candado de concurrencia para proteger la inferencia durante cirugía/entrenamiento
        self.inference_lock = threading.Lock()

        # Componentes del subsistema
        self.consolidator = MoEConsolidator(self.model)
        self.novelty_detector = NoveltyDetector()
        self.buffer = ExperienceBuffer()

        self.trainer = AutonomousTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            buffer=self.buffer,
            inference_lock=self.inference_lock,
            buffer_threshold=buffer_threshold,
        )

        self.query_counter = 0

    def get_vram_usage_percentage(self) -> float:
        """Obtiene el porcentaje de memoria VRAM en uso actual."""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0)
            total = torch.cuda.get_device_properties(0).total_memory
            return (allocated / total) * 100.0 if total > 0 else 0.0
        return 0.0

    def generate_local(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        delta_threshold: float = 0.25,
    ) -> Tuple[str, Optional[float], Optional[float]]:
        """
        Inferencia local con captura de telemetría y aplicación de la puerta de confianza.
        """
        device = next(self.model.parameters()).device
        self.model.eval()

        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        # Capturar logits de enrutamiento
        router_outputs: Dict[str, torch.Tensor] = {}
        hooks = []
        moe_blocks = DynamicMoESurgeon.find_moe_blocks(self.model)

        def make_hook(name: str):
            def hook(module: nn.Module, inp: Any, out: Any):
                router_outputs[name] = out
            return hook

        for name, block in moe_blocks:
            hooks.append(block.gate.register_forward_hook(make_hook(name)))

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

        for h in hooks:
            h.remove()

        # Registrar telemetría de activación y aplicar puerta de confianza
        avg_entropy: Optional[float] = None
        for layer_idx, (name, block) in enumerate(moe_blocks):
            r_logits = router_outputs.get(name)
            if r_logits is not None:
                num_experts = block.gate.weight.size(0)
                # Si se han expandido expertos dinámicos (índice > 1), aplicar puerta de confianza
                if num_experts > 2:
                    new_expert_idx = num_experts - 1
                    r_logits = apply_confidence_gate(r_logits, new_expert_idx, delta_threshold=delta_threshold)

                # Registrar activación en telemetría (Top-1 o Top-2)
                top_indices = torch.topk(r_logits, k=min(2, num_experts), dim=-1).indices
                self.consolidator.record_routing(layer_idx, top_indices)

                # Medir entropía
                entropy = self.novelty_detector.calculate_router_entropy(r_logits)
                avg_entropy = entropy if avg_entropy is None else (avg_entropy + entropy) / 2.0

        # Obtener logits de vocabulario
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        # Calcular perplejidad sobre la predicción
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        loss = nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        ppl = self.novelty_detector.calculate_perplexity(loss)

        # Decodificación greedily
        generated_ids = logits.argmax(dim=-1)
        response_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)

        return response_text, ppl, avg_entropy

    def process_query(
        self,
        prompt: str,
        user_feedback: Optional[bool] = None,
        max_new_tokens: int = 64,
    ) -> Dict[str, Any]:
        """
        Orquesta el ciclo completo de consulta:
        1. Inferencia local protegida.
        2. Evaluación de novedad / calidad con NoveltyDetector.
        3. Si falla o hay rechazo del usuario:
           - Consulta inmediata a FrontierTeacherClient y retorno instantáneo.
           - Encolado de pares de entrenamiento en ExperienceBuffer.
           - Evaluación de disparo de AutonomousTrainer.
        4. Recolector de basura periódico o por saturación de VRAM.
        """
        self.query_counter += 1
        training_triggered = False

        # 1. Inferencia local (requiere candado para no chocar con microentrenamiento)
        with self.inference_lock:
            local_response, ppl, entropy = self.generate_local(prompt, max_new_tokens=max_new_tokens)

        # 2. Detección de novedad o falla
        needs_teacher, reason = self.novelty_detector.is_novel_or_failed(
            perplexity=ppl, router_entropy=entropy, user_feedback=user_feedback
        )

        final_response = local_response
        source = "local"
        concept_domain = None

        # 3. Rama de destilación frontera
        if needs_teacher:
            # Respuesta inmediata de frontera
            teacher_resp = self.teacher_client.distill(failed_query=prompt)
            final_response = teacher_resp.immediate_answer
            source = "frontier_teacher"
            concept_domain = teacher_resp.concept_domain

            # Inserción asíncrona de variaciones sintéticas en el buffer episódico
            samples_to_add = [
                {
                    "prompt": p.prompt,
                    "thought_process": p.thought_process,
                    "completion": p.completion,
                    "domain": concept_domain,
                }
                for p in teacher_resp.training_pairs
            ]
            self.buffer.add_samples(samples_to_add)

            # Verificar si se superó el umbral de experiencias para entrenar
            if self.buffer.size() >= self.trainer.buffer_threshold:
                # Lanzar ciclo de entrenamiento
                self.trainer.train_cycle()
                training_triggered = True

        # 4. Mantenimiento del ciclo de vida y VRAM (Garbage Collection)
        current_vram = self.get_vram_usage_percentage()
        if (self.query_counter % self.gc_query_interval == 0) or (current_vram > self.vram_threshold_pct):
            self.consolidator.run_garbage_collection(max_allowed_experts=self.max_allowed_experts)

        return {
            "source": source,
            "response": final_response,
            "concept_domain": concept_domain,
            "reason": reason if needs_teacher else "ok",
            "perplexity": ppl,
            "router_entropy": entropy,
            "training_triggered": training_triggered,
            "buffer_size": self.buffer.size(),
        }
