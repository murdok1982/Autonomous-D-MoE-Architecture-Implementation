"""
MÓDULO: dynamic_moe_system/autonomous_trainer.py
DESCRIPCIÓN: Optimizador autónomo transaccional en segundo plano con protección contra divergencia,
             detección de NaNs/Infs, validación estricta y rollback automático garantizado.
"""

from typing import Dict, List, Optional, Tuple, Any
import os
import gc
import time
import math
import copy
import threading
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dynamic_moe_system.adapters import get_moe_adapter, MoEAdapter
from dynamic_moe_system.router_calibrator import DynamicRouterLoss
from dynamic_moe_system.telemetry_and_buffer import ExperienceBuffer, BufferDataset
from dynamic_moe_system.config import TrainingConfig, RoutingConfig
from dynamic_moe_system.telemetry import TelemetryLogger

try:
    from safetensors.torch import save_model as safetensors_save_model
except ImportError:
    safetensors_save_model = None


class AutonomousTrainer:
    """
    Optimizador autónomo con modelo transaccional estricto:
    CHECKPOINT -> SURGERY -> TRAIN -> VALIDATE -> COMPARE -> COMMIT / ROLLBACK.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        buffer: ExperienceBuffer,
        inference_lock: threading.Lock,
        training_config: Optional[TrainingConfig] = None,
        routing_config: Optional[RoutingConfig] = None,
        buffer_threshold: int = 10,
        telemetry_logger: Optional[TelemetryLogger] = None,
        validation_dataset: Optional[Any] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.buffer = buffer
        self.inference_lock = inference_lock
        self.cfg = training_config or TrainingConfig()
        self.routing_cfg = routing_config or RoutingConfig()
        self.buffer_threshold = buffer_threshold
        self.logger = telemetry_logger or TelemetryLogger()
        self.validation_dataset = validation_dataset

        self.router_loss_fn = DynamicRouterLoss(
            tau=self.routing_cfg.tau,
            lambda_target=self.routing_cfg.lambda_target,
            lambda_norm=self.routing_cfg.lambda_norm,
        )

        self._stop_event = threading.Event()
        self._daemon_thread: Optional[threading.Thread] = None

    @property
    def checkpoints_dir(self) -> str:
        return self.cfg.checkpoints_dir

    @checkpoints_dir.setter
    def checkpoints_dir(self, val: str) -> None:
        self.cfg.checkpoints_dir = val

    @property
    def num_epochs(self) -> int:
        return self.cfg.num_epochs

    @num_epochs.setter
    def num_epochs(self, val: int) -> None:
        self.cfg.num_epochs = val

    @property
    def batch_size(self) -> int:
        return self.cfg.batch_size

    @batch_size.setter
    def batch_size(self, val: int) -> None:
        self.cfg.batch_size = val

    def start_daemon(self, poll_interval: float = 5.0) -> None:
        if self._daemon_thread is not None and self._daemon_thread.is_alive():
            return
        self._stop_event.clear()
        self._daemon_thread = threading.Thread(
            target=self._monitor_loop,
            args=(poll_interval,),
            daemon=True,
            name="AutonomousTrainerDaemon",
        )
        self._daemon_thread.start()

    def stop_daemon(self) -> None:
        self._stop_event.set()
        if self._daemon_thread is not None:
            self._daemon_thread.join(timeout=3.0)
            self._daemon_thread = None

    def _monitor_loop(self, poll_interval: float) -> None:
        while not self._stop_event.is_set():
            try:
                if self.buffer.size() >= self.buffer_threshold:
                    self.train_cycle()
            except Exception as e:
                self.logger.log_event("daemon_error", {"error": str(e)})
            time.sleep(poll_interval)

    def _compute_validation_loss(self, eval_loader: DataLoader, device: torch.device) -> float:
        """Calcula la pérdida media en el conjunto de validación."""
        self.model.eval()
        total_loss = 0.0
        steps = 0
        with torch.no_grad():
            for batch in eval_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                if hasattr(outputs, "loss") and outputs.loss is not None:
                    loss_val = outputs.loss.item()
                else:
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    loss_val = nn.functional.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    ).item()

                if math.isnan(loss_val) or math.isinf(loss_val):
                    return float("nan")
                total_loss += loss_val
                steps += 1

        return (total_loss / max(steps, 1)) if steps > 0 else 999.0

    def _execute_rollback(self, backup_state: Dict[str, torch.Tensor], target_num_experts: Optional[int] = None) -> None:
        """Restaura el modelo estructural y numéricamente a su estado previo al entrenamiento."""
        adapter = get_moe_adapter(self.model)
        if target_num_experts is not None:
            try:
                blocks = adapter.get_all_moe_blocks()
                for i in range(len(blocks)):
                    while adapter.get_num_experts(i) > target_num_experts:
                        adapter.remove_expert(i, adapter.get_num_experts(i) - 1)
            except Exception:
                pass
        try:
            self.model.load_state_dict(backup_state, strict=True)
        except Exception:
            self.model.load_state_dict(backup_state, strict=False)

    def train_cycle(self) -> Dict[str, Any]:
        """
        Ejecuta el ciclo de entrenamiento transaccional con garantía de recuperación:
        1. Snapshot de seguridad del state_dict previo.
        2. Certificación de Base Parameter Hash inicial.
        3. Cirugía N -> N+1 con el MoEAdapter.
        4. Entrenamiento acotado con detección de anomalías (NaN, Inf, explosión).
        5. Verificación de invariante: Base Parameter Hash inalterado.
        6. Evaluación de validación: si empeora > regression_threshold -> ROLLBACK.
        7. Si supera validación -> COMMIT, guardado de checkpoint y limpieza de buffer.
        """
        results: Dict[str, Any] = {}

        with self.inference_lock:
            validated_samples = self.buffer.get_validated_samples()
            if not validated_samples:
                return {"status": "skipped", "reason": "no_validated_samples"}

            # Partición de datos: 80% train, 20% validación interna
            split_idx = max(1, int(len(validated_samples) * 0.8))
            train_samples = validated_samples[:split_idx]
            val_samples = validated_samples[split_idx:] if split_idx < len(validated_samples) else train_samples

            # 1. SNAPSHOT PREVIO PARA ROLLBACK ATÓMICO
            backup_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            adapter = get_moe_adapter(self.model)
            initial_num_experts = adapter.get_num_experts(0)

            # 2. CIRUGÍA DE EXPANSIÓN
            try:
                new_expert_idx = adapter.add_expert_all_layers()
                freeze_stats = adapter.freeze_base_experts(num_base_experts=2)
                initial_base_hash = adapter.compute_base_parameter_hash()
            except Exception as e:
                # Rollback por fallo de cirugía
                self._execute_rollback(backup_state, initial_num_experts)
                self.logger.log_rollback("surgery_failure", {"error": str(e)})
                return {"status": "rollback", "reason": f"surgery_failure: {str(e)}"}

            results["new_expert_idx"] = new_expert_idx
            results["total_params"] = freeze_stats["total_params"]
            results["trainable_params"] = freeze_stats["trainable_params"]

            pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
            train_loader = DataLoader(
                BufferDataset(train_samples, self.tokenizer),
                batch_size=self.cfg.batch_size,
                shuffle=True,
                collate_fn=lambda b: BufferDataset.collate_fn(b, pad_token_id=pad_id),
            )
            val_loader = DataLoader(
                BufferDataset(val_samples, self.tokenizer),
                batch_size=self.cfg.batch_size,
                shuffle=False,
                collate_fn=lambda b: BufferDataset.collate_fn(b, pad_token_id=pad_id),
            )

            device = next(self.model.parameters()).device

            baseline_val_loss = self._compute_validation_loss(val_loader, device)
            results["baseline_val_loss"] = baseline_val_loss
            if math.isnan(baseline_val_loss) or math.isinf(baseline_val_loss):
                self._execute_rollback(backup_state, initial_num_experts)
                self.logger.log_rollback("baseline_val_loss_nan", {"loss": baseline_val_loss})
                return {"status": "rollback", "reason": f"Baseline loss es NaN/Inf: {baseline_val_loss}"}

            # 3. OPTIMIZACIÓN ADAMW SOBRE PARÁMETROS ACTIVOS
            active_params = [p for p in self.model.parameters() if p.requires_grad]
            if not active_params:
                self._execute_rollback(backup_state, initial_num_experts)
                return {"status": "rollback", "reason": "no_trainable_parameters"}

            optimizer = torch.optim.AdamW(
                active_params,
                lr=self.cfg.learning_rate,
                weight_decay=self.cfg.weight_decay,
            )

            # Hooks para capturar logits del router
            moe_blocks = adapter.get_all_moe_blocks()
            router_outputs: Dict[str, torch.Tensor] = {}
            hooks = []

            def make_hook(block_name: str):
                def hook(module: nn.Module, inp: Any, out: Any):
                    router_outputs[block_name] = out
                return hook

            for name, block in moe_blocks:
                router = getattr(block, "gate", None)
                if router is not None:
                    hooks.append(router.register_forward_hook(make_hook(name)))

            epoch_losses = []
            training_diverged = False
            divergence_reason = ""

            self.model.train()
            start_time = time.time()

            for epoch in range(self.cfg.num_epochs):
                total_epoch_loss = 0.0
                steps = 0
                for batch in train_loader:
                    optimizer.zero_grad()
                    router_outputs.clear()

                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)

                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    if hasattr(outputs, "loss") and outputs.loss is not None:
                        loss_lm = outputs.loss
                    else:
                        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                        shift_logits = logits[..., :-1, :].contiguous()
                        shift_labels = labels[..., 1:].contiguous()
                        loss_lm = nn.functional.cross_entropy(
                            shift_logits.view(-1, shift_logits.size(-1)),
                            shift_labels.view(-1),
                            ignore_index=-100,
                        )

                    # Verificar sanidad de loss_lm
                    if torch.isnan(loss_lm) or torch.isinf(loss_lm) or loss_lm.item() > 100.0:
                        training_diverged = True
                        divergence_reason = f"Loss anómala en paso: {loss_lm.item()}"
                        break

                    # Pérdida dirigida de router
                    loss_router = torch.tensor(0.0, device=device)
                    for name, block in moe_blocks:
                        r_logits = router_outputs.get(name)
                        router = getattr(block, "gate", None)
                        if r_logits is not None and router is not None and hasattr(router, "weight"):
                            loss_r = self.router_loss_fn(r_logits, router.weight, new_expert_idx)
                            loss_router = loss_router + loss_r

                    total_loss = loss_lm + loss_router

                    if torch.isnan(total_loss) or torch.isinf(total_loss):
                        training_diverged = True
                        divergence_reason = "Loss total contiene NaN/Inf"
                        break

                    total_loss.backward()

                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(active_params, max_norm=self.cfg.gradient_clip)

                    optimizer.step()
                    total_epoch_loss += total_loss.item()
                    steps += 1

                if training_diverged:
                    break

                avg_loss = total_epoch_loss / max(steps, 1)
                epoch_losses.append(avg_loss)

            for h in hooks:
                h.remove()

            duration = time.time() - start_time
            results["training_duration_sec"] = round(duration, 2)
            results["epoch_losses"] = epoch_losses

            # 4. CONDICIÓN DE ROLLBACK POR DIVERGENCIA
            if training_diverged:
                self._execute_rollback(backup_state, initial_num_experts)
                self.logger.log_rollback("training_divergence", {"reason": divergence_reason})
                return {"status": "rollback", "reason": divergence_reason}

            # 5. VALIDACIÓN DEL INVARIANTE: HASH DE PARÁMETROS BASE
            final_base_hash = adapter.compute_base_parameter_hash()
            if initial_base_hash != final_base_hash:
                self._execute_rollback(backup_state, initial_num_experts)
                self.logger.log_rollback("base_parameter_hash_mismatch", {
                    "initial": initial_base_hash,
                    "final": final_base_hash,
                })
                return {"status": "rollback", "reason": "Violación: Parámetros base alterados durante el entrenamiento"}

            # 6. EVALUACIÓN DE VALIDACIÓN Y CONTROL DE REGRESIÓN
            post_val_loss = self._compute_validation_loss(val_loader, device)
            results["post_val_loss"] = post_val_loss
            if math.isnan(post_val_loss) or math.isinf(post_val_loss):
                self._execute_rollback(backup_state, initial_num_experts)
                self.logger.log_rollback("post_val_loss_nan", {"loss": post_val_loss})
                return {"status": "rollback", "reason": f"Post validation loss es NaN/Inf: {post_val_loss}"}

            max_allowed_loss = baseline_val_loss * (1.0 + self.cfg.regression_threshold)
            if post_val_loss > max_allowed_loss:
                # Regresión detectada -> Rollback
                self._execute_rollback(backup_state, initial_num_experts)
                self.logger.log_rollback("validation_regression", {
                    "baseline_loss": baseline_val_loss,
                    "post_loss": post_val_loss,
                    "max_allowed": max_allowed_loss,
                })
                return {
                    "status": "rollback",
                    "reason": f"Regresión en validación ({post_val_loss:.4f} > {max_allowed_loss:.4f})",
                }

            # 7. COMMIT DE LA TRANSACCIÓN: GUARDAR CHECKPOINT Y LIMPIAR BUFFER
            ckpt_path = os.path.join(self.cfg.checkpoints_dir, f"moe_v{new_expert_idx}")
            os.makedirs(ckpt_path, exist_ok=True)
            self._save_checkpoint(ckpt_path)
            results["checkpoint_path"] = ckpt_path

            # Vaciado del buffer solo tras confirmación de éxito
            self.buffer.clear()

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            results["status"] = "success"
            self.logger.log_training(results)

        return results

    def _save_checkpoint(self, path: str) -> None:
        adapter = get_moe_adapter(self.model)
        adapter.save_model(path)
        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(path)
