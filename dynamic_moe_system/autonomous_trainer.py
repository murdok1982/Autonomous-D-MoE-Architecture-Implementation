"""Transactional autonomous trainer.

CHECKPOINT -> SURGERY -> TRAIN -> VALIDATE -> COMPARE -> COMMIT / ROLLBACK.

Loss and validation are weighted by the number of target tokens, base
parameters are verified with exact byte fingerprints, and shared partially
trainable tensors never receive weight decay.
"""

from __future__ import annotations

import gc
import math
import os
import threading
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.config import RoutingConfig, TrainingConfig
from dynamic_moe_system.hooks import capture_router_outputs
from dynamic_moe_system.router_calibrator import DynamicRouterLoss
from dynamic_moe_system.telemetry import TelemetryLogger
from dynamic_moe_system.telemetry_and_buffer import BufferDataset, ExperienceBuffer


class AutonomousTrainer:
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        buffer: ExperienceBuffer,
        inference_lock: threading.Lock,
        training_config: TrainingConfig | None = None,
        routing_config: RoutingConfig | None = None,
        buffer_threshold: int = 10,
        telemetry_logger: TelemetryLogger | None = None,
        validation_dataset: Any | None = None,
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
        self._daemon_thread: threading.Thread | None = None

    # Property compatibility ------------------------------------------------
    @property
    def checkpoints_dir(self) -> str:
        return self.cfg.checkpoints_dir

    @checkpoints_dir.setter
    def checkpoints_dir(self, value: str) -> None:
        self.cfg.checkpoints_dir = value

    @property
    def num_epochs(self) -> int:
        return self.cfg.num_epochs

    @num_epochs.setter
    def num_epochs(self, value: int) -> None:
        self.cfg.num_epochs = value

    @property
    def batch_size(self) -> int:
        return self.cfg.batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        self.cfg.batch_size = value

    # Daemon ---------------------------------------------------------------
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
            except Exception as exc:  # noqa: BLE001 - daemon must not die
                self.logger.log_event("daemon_error", {"error": str(exc)})
            time.sleep(poll_interval)

    # Loss ----------------------------------------------------------------
    @staticmethod
    def _token_nll(outputs: Any, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        count = int((shift_labels != -100).sum().item())
        if count <= 0:
            zero = torch.zeros((), device=shift_logits.device, dtype=shift_logits.dtype)
            return zero, 0
        nll = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        return nll, count

    def _compute_validation_loss(self, eval_loader: DataLoader, device: torch.device) -> float:
        self.model.eval()
        total_nll = 0.0
        total_tokens = 0
        with torch.no_grad():
            for batch in eval_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=None
                )
                nll, count = self._token_nll(outputs, labels)
                value = float(nll.item())
                if math.isnan(value) or math.isinf(value):
                    return float("nan")
                total_nll += value
                total_tokens += count
        return (total_nll / total_tokens) if total_tokens > 0 else float("nan")

    # Rollback -------------------------------------------------------------
    def _execute_rollback(self, backup: dict[str, Any]) -> None:
        """Restore structure, config and tensor state from a full snapshot."""
        adapter = get_moe_adapter(self.model)
        try:
            adapter._rollback(backup)
        except Exception:
            # Last-resort tensor restore; never leave grads hooks active.
            try:
                self.model.load_state_dict(backup["state_dict"], strict=False)
            except Exception:
                pass
        adapter._clear_grad_hooks()

    # Optimizer ------------------------------------------------------------
    def _build_optimizer(self, active_params: list[nn.Parameter]) -> torch.optim.Optimizer:
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for parameter in active_params:
            if getattr(parameter, "_dmo_partial_trainable", False) or parameter.dim() < 2:
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": self.cfg.weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return torch.optim.AdamW(groups, lr=self.cfg.learning_rate)

    # Main cycle -----------------------------------------------------------
    def train_cycle(self) -> dict[str, Any]:
        results: dict[str, Any] = {}
        with self.inference_lock:
            validated_samples = self.buffer.get_validated_samples()
            if not validated_samples:
                return {"status": "skipped", "reason": "no_validated_samples"}

            split_idx = max(1, int(len(validated_samples) * 0.8))
            train_samples = validated_samples[:split_idx]
            val_samples = validated_samples[split_idx:] if split_idx < len(validated_samples) else train_samples

            adapter = get_moe_adapter(self.model)
            backup = adapter._snapshot()
            adapter.get_num_experts(0)

            try:
                new_expert_idx = adapter.add_expert_all_layers()
                freeze_stats = adapter.freeze_base_experts(num_base_experts=2)
                base_snapshot = adapter.capture_base_integrity()
            except Exception as exc:  # noqa: BLE001
                self._execute_rollback(backup)
                self.logger.log_rollback("surgery_failure", {"error": str(exc)})
                return {"status": "rollback", "reason": f"surgery_failure: {exc}"}

            results["new_expert_idx"] = new_expert_idx
            results["total_params"] = freeze_stats["total_params"]
            results["trainable_params"] = freeze_stats["trainable_params"]
            results["trainable_pct"] = freeze_stats["trainable_pct"]

            pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
            train_dataset = BufferDataset(train_samples, self.tokenizer)
            val_dataset = BufferDataset(val_samples, self.tokenizer)
            if len(train_dataset) == 0:
                self._execute_rollback(backup)
                return {"status": "rollback", "reason": "no_tokenizable_training_samples"}
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.cfg.batch_size,
                shuffle=True,
                collate_fn=lambda batch: BufferDataset.collate_fn(batch, pad_token_id=pad_id),
            )
            val_loader = DataLoader(
                val_dataset if len(val_dataset) > 0 else train_dataset,
                batch_size=self.cfg.batch_size,
                shuffle=False,
                collate_fn=lambda batch: BufferDataset.collate_fn(batch, pad_token_id=pad_id),
            )

            device = next(self.model.parameters()).device
            baseline_val_loss = self._compute_validation_loss(val_loader, device)
            results["baseline_val_loss"] = baseline_val_loss
            if math.isnan(baseline_val_loss) or math.isinf(baseline_val_loss):
                self._execute_rollback(backup)
                self.logger.log_rollback("baseline_val_loss_nan", {"loss": baseline_val_loss})
                return {"status": "rollback", "reason": f"Baseline loss is NaN/Inf: {baseline_val_loss}"}

            active_params = [p for p in self.model.parameters() if p.requires_grad]
            if not active_params:
                self._execute_rollback(backup)
                return {"status": "rollback", "reason": "no_trainable_parameters"}

            optimizer = self._build_optimizer(active_params)
            moe_blocks = adapter.get_all_moe_blocks()
            epoch_losses: list[float] = []
            training_diverged = False
            divergence_reason = ""
            self.model.train()
            start_time = time.time()

            with capture_router_outputs(moe_blocks) as router_outputs:
                for _epoch in range(self.cfg.num_epochs):
                    epoch_nll = 0.0
                    epoch_tokens = 0
                    for batch in train_loader:
                        optimizer.zero_grad(set_to_none=True)
                        router_outputs.clear()
                        input_ids = batch["input_ids"].to(device)
                        attention_mask = batch["attention_mask"].to(device)
                        labels = batch["labels"].to(device)

                        outputs = self.model(
                            input_ids=input_ids, attention_mask=attention_mask, labels=None
                        )
                        nll, count = self._token_nll(outputs, labels)
                        if count == 0:
                            continue
                        loss_lm = nll / count
                        if torch.isnan(loss_lm) or torch.isinf(loss_lm) or loss_lm.item() > 100.0:
                            training_diverged = True
                            divergence_reason = f"Anomalous loss at step: {loss_lm.item()}"
                            break

                        loss_router = torch.zeros((), device=device)
                        for name, block in moe_blocks:
                            r_logits = router_outputs.get(name)
                            router = getattr(block, "gate", None)
                            if r_logits is not None and router is not None and hasattr(router, "weight"):
                                loss_router = loss_router + self.router_loss_fn(
                                    r_logits, router.weight, new_expert_idx
                                )
                        total_loss = loss_lm + loss_router
                        if torch.isnan(total_loss) or torch.isinf(total_loss):
                            training_diverged = True
                            divergence_reason = "Total loss contains NaN/Inf"
                            break

                        total_loss.backward()
                        torch.nn.utils.clip_grad_norm_(active_params, max_norm=self.cfg.gradient_clip)
                        optimizer.step()
                        epoch_nll += float(nll.item())
                        epoch_tokens += count

                    if training_diverged:
                        break
                    epoch_losses.append(epoch_nll / max(epoch_tokens, 1))

            duration = time.time() - start_time
            results["training_duration_sec"] = round(duration, 2)
            results["epoch_losses"] = epoch_losses

            if training_diverged:
                self._execute_rollback(backup)
                self.logger.log_rollback("training_divergence", {"reason": divergence_reason})
                return {"status": "rollback", "reason": divergence_reason}

            verification = adapter.verify_base_integrity(base_snapshot)
            results["base_integrity"] = verification.to_dict()
            if not verification.ok:
                self._execute_rollback(backup)
                self.logger.log_rollback(
                    "base_parameter_hash_mismatch",
                    {
                        "changed": verification.changed,
                        "missing": verification.missing,
                        "before": verification.before_digest,
                        "after": verification.after_digest,
                    },
                )
                return {"status": "rollback", "reason": "Base parameter integrity violated during training"}

            post_val_loss = self._compute_validation_loss(val_loader, device)
            results["post_val_loss"] = post_val_loss
            if math.isnan(post_val_loss) or math.isinf(post_val_loss):
                self._execute_rollback(backup)
                self.logger.log_rollback("post_val_loss_nan", {"loss": post_val_loss})
                return {"status": "rollback", "reason": f"Post validation loss is NaN/Inf: {post_val_loss}"}

            max_allowed_loss = baseline_val_loss * (1.0 + self.cfg.regression_threshold)
            if post_val_loss > max_allowed_loss:
                self._execute_rollback(backup)
                self.logger.log_rollback(
                    "validation_regression",
                    {
                        "baseline_loss": baseline_val_loss,
                        "post_loss": post_val_loss,
                        "max_allowed": max_allowed_loss,
                    },
                )
                return {
                    "status": "rollback",
                    "reason": f"Validation regression ({post_val_loss:.6f} > {max_allowed_loss:.6f})",
                }

            ckpt_path = os.path.join(self.cfg.checkpoints_dir, f"moe_v{new_expert_idx}")
            os.makedirs(ckpt_path, exist_ok=True)
            metadata = self._save_checkpoint(ckpt_path)
            results["checkpoint_path"] = ckpt_path
            results["checkpoint_metadata"] = metadata
            results["base_parameter_hash"] = verification.after_digest

            self.buffer.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            results["status"] = "success"
            self.logger.log_training(results)
        return results

    def _save_checkpoint(self, path: str) -> dict[str, Any]:
        adapter = get_moe_adapter(self.model)
        metadata = adapter.save_model(path) if hasattr(self.model, "save_pretrained") else {}
        if not metadata:
            from dynamic_moe_system.model_integration.loader import save_custom_checkpoint

            save_custom_checkpoint(self.model, path, metadata={"trainer": "AutonomousTrainer"})
        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(path)
        return metadata
