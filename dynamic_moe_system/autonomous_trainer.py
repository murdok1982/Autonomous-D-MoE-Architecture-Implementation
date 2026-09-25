"""
MÓDULO: autonomous_trainer.py
DESCRIPCIÓN: Optimizador y consolidador de ciclo cerrado en segundo plano.
OBJETIVO: Detectar acumulación de experiencias, expandir el modelo MoE en caliente,
          entrenar el nuevo experto preservando los fundacionales y persistir en safetensors.
"""

from typing import Dict, List, Optional, Tuple, Any
import os
import gc
import time
import threading
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dynamic_moe_system.tensor_surgeon import DynamicMoESurgeon
from dynamic_moe_system.router_calibrator import DynamicRouterLoss
from dynamic_moe_system.telemetry_and_buffer import ExperienceBuffer, BufferDataset

try:
    from safetensors.torch import save_model as safetensors_save_model
except ImportError:
    safetensors_save_model = None


class AutonomousTrainer:
    """
    Optimizador autónomo en segundo plano:
    - Monitorea el ExperienceBuffer de forma asíncrona.
    - Bloquea la inferencia para cirugía e inyección de tensores.
    - Entrena exclusivamente los parámetros nuevos con pérdida LM + Pérdida Dirigida de Router.
    - Persiste el nuevo checkpoint en formato safetensors.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        buffer: ExperienceBuffer,
        inference_lock: threading.Lock,
        buffer_threshold: int = 10,
        learning_rate: float = 2e-4,
        weight_decay: float = 0.01,
        num_epochs: int = 3,
        batch_size: int = 2,
        checkpoints_dir: str = "./checkpoints",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.buffer = buffer
        self.inference_lock = inference_lock
        self.buffer_threshold = buffer_threshold
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.checkpoints_dir = os.path.abspath(checkpoints_dir)
        os.makedirs(self.checkpoints_dir, exist_ok=True)

        self.router_loss_fn = DynamicRouterLoss(tau=0.85, lambda_target=0.5, lambda_norm=0.1)

        self._stop_event = threading.Event()
        self._daemon_thread: Optional[threading.Thread] = None

    def start_daemon(self, poll_interval: float = 5.0) -> None:
        """Inicia el hilo supervisor en segundo plano."""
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
        """Detiene el hilo supervisor."""
        self._stop_event.set()
        if self._daemon_thread is not None:
            self._daemon_thread.join(timeout=3.0)
            self._daemon_thread = None

    def _monitor_loop(self, poll_interval: float) -> None:
        """Bucle de monitoreo continuo del buffer."""
        while not self._stop_event.is_set():
            try:
                if self.buffer.size() >= self.buffer_threshold:
                    self.train_cycle()
            except Exception as e:
                print(f"[AutonomousTrainer Error]: {e}")
            time.sleep(poll_interval)

    def train_cycle(self) -> Dict[str, Any]:
        """
        Ejecuta un ciclo completo de entrenamiento y consolidación:
        1. Bloqueo de inferencia con threading.Lock.
        2. Inyección de nuevo experto (DynamicMoESurgeon.expand_layers).
        3. Aislamiento de gradientes (DynamicMoESurgeon.freeze_for_expansion).
        4. Optimización con AdamW sobre parámetros activos.
        5. Loss combinada = Loss_LM + Loss_Router.
        6. Gradient clipping estricto (max_norm: 1.0).
        7. Persistencia segura en safetensors.
        8. Limpieza de buffer y liberación del lock.
        """
        results: Dict[str, Any] = {}

        # 1. Bloqueo estricto de inferencia
        with self.inference_lock:
            experiences = self.buffer.get_all()
            if not experiences:
                return {"status": "skipped", "reason": "empty_buffer"}

            # 2. Cirugía de tensores: Expandir capas MoE
            new_expert_idx = DynamicMoESurgeon.expand_layers(self.model)

            # 3. Blindaje de pesos base y activación del nuevo experto
            total_params, trainable_params, pct = DynamicMoESurgeon.freeze_for_expansion(self.model)
            results["new_expert_idx"] = new_expert_idx
            results["total_params"] = total_params
            results["trainable_params"] = trainable_params
            results["trainable_percentage"] = pct

            # 4. Configurar optimizador AdamW exclusivamente sobre parámetros con requires_grad=True
            active_params = [p for p in self.model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(active_params, lr=self.lr, weight_decay=self.weight_decay)

            # 5. Preparar Dataset y DataLoader
            dataset = BufferDataset(experiences, self.tokenizer)
            pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
            loader = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=True,
                collate_fn=lambda b: BufferDataset.collate_fn(b, pad_token_id=pad_id),
            )

            # Detectar dispositivo del modelo
            device = next(self.model.parameters()).device
            self.model.train()

            # Captura de logits del router mediante forward hooks
            moe_blocks = DynamicMoESurgeon.find_moe_blocks(self.model)
            router_outputs: Dict[str, torch.Tensor] = {}
            hooks = []

            def create_hook(block_name: str):
                def hook(module: nn.Module, inp: Any, out: Any):
                    router_outputs[block_name] = out
                return hook

            for name, block in moe_blocks:
                hooks.append(block.gate.register_forward_hook(create_hook(name)))

            # Bucle de optimización
            epoch_losses = []
            for epoch in range(self.num_epochs):
                total_loss_epoch = 0.0
                steps = 0
                for batch in loader:
                    optimizer.zero_grad()
                    router_outputs.clear()

                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)

                    # Forward pass
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

                    # Obtener pérdida del modelo de lenguaje (LM)
                    if hasattr(outputs, "loss") and outputs.loss is not None:
                        loss_lm = outputs.loss
                    else:
                        # Si retorna tupla o logits directamente
                        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                        shift_logits = logits[..., :-1, :].contiguous()
                        shift_labels = labels[..., 1:].contiguous()
                        loss_lm = nn.functional.cross_entropy(
                            shift_logits.view(-1, shift_logits.size(-1)),
                            shift_labels.view(-1),
                            ignore_index=-100,
                        )

                    # Pérdida dirigida del Router
                    loss_router = torch.tensor(0.0, device=device)
                    for name, block in moe_blocks:
                        r_logits = router_outputs.get(name)
                        if r_logits is not None:
                            loss_r = self.router_loss_fn(r_logits, block.gate.weight, new_expert_idx)
                            loss_router = loss_router + loss_r

                    # Pérdida total combinada
                    total_loss = loss_lm + loss_router

                    total_loss.backward()

                    # 6. Gradient Clipping estricto (1.0)
                    torch.nn.utils.clip_grad_norm_(active_params, max_norm=1.0)

                    optimizer.step()

                    total_loss_epoch += total_loss.item()
                    steps += 1

                avg_epoch_loss = total_loss_epoch / max(steps, 1)
                epoch_losses.append(avg_epoch_loss)

            # Remover hooks
            for h in hooks:
                h.remove()

            results["epoch_losses"] = epoch_losses

            # 7. Persistencia del nuevo checkpoint
            checkpoint_path = os.path.join(self.checkpoints_dir, f"moe_v{new_expert_idx}")
            os.makedirs(checkpoint_path, exist_ok=True)
            self._save_checkpoint(checkpoint_path)
            results["checkpoint_path"] = checkpoint_path

            # 8. Limpiar buffer episódico
            self.buffer.clear()

            # Limpieza explícita de memoria
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            results["status"] = "success"

        return results

    def _save_checkpoint(self, path: str) -> None:
        """Guarda el modelo y su configuración en formato safetensors."""
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(path, safe_serialization=True)
        elif safetensors_save_model is not None:
            safetensors_save_model(self.model, os.path.join(path, "model.safetensors"))
        else:
            torch.save(self.model.state_dict(), os.path.join(path, "pytorch_model.bin"))

        # Guardar tokenizer si soporta save_pretrained
        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(path)
