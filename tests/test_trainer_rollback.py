"""
TESTS DE ROLLBACK Y TRANSACCIONALIDAD: tests/test_trainer_rollback.py
Valida que anomalías numéricas (NaN, divergencia o regresión) desencadenen rollback automático.
"""

import os
import tempfile
import threading
import torch
import torch.nn as nn

from dynamic_moe_system.test_pipeline import MockMoEModel, MockTokenizer
from dynamic_moe_system.autonomous_trainer import AutonomousTrainer
from dynamic_moe_system.telemetry_and_buffer import ExperienceBuffer
from dynamic_moe_system.config import TrainingConfig


def test_rollback_on_nan_loss():
    with tempfile.TemporaryDirectory() as tmp_dir:
        buffer_path = os.path.join(tmp_dir, "buf.jsonl")
        ckpt_dir = os.path.join(tmp_dir, "ckpts")

        model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
        tokenizer = MockTokenizer(vocab_size=128)
        buffer = ExperienceBuffer(buffer_file_path=buffer_path)
        lock = threading.Lock()

        # Añadir muestras de entrenamiento
        for i in range(4):
            buffer.add_sample(f"Pregunta {i}", f"Respuesta {i}")

        cfg = TrainingConfig()
        cfg.checkpoints_dir = ckpt_dir
        cfg.learning_rate = 1e-2
        cfg.num_epochs = 1
        cfg.batch_size = 2

        trainer = AutonomousTrainer(
            model=model,
            tokenizer=tokenizer,
            buffer=buffer,
            inference_lock=lock,
            training_config=cfg,
            buffer_threshold=4,
        )

        initial_experts = len(model.layers[0].moe_block.experts)

        # Forzar pesos corruptos (NaN) en la forward pass introduciendo un NaN en un parámetro
        with torch.no_grad():
            model.embed.weight.data.fill_(float("nan"))

        # El ciclo de entrenamiento debe detectar NaN/divergencia y abortar mediante Rollback
        result = trainer.train_cycle()
        assert result["status"] == "rollback", f"Se esperaba rollback, obtenido: {result}"

        # Verificar que el modelo fue restaurado a su número original de expertos
        assert len(model.layers[0].moe_block.experts) == initial_experts


def test_successful_commit_saves_checkpoint_and_clears_buffer():
    with tempfile.TemporaryDirectory() as tmp_dir:
        buffer_path = os.path.join(tmp_dir, "buf.jsonl")
        ckpt_dir = os.path.join(tmp_dir, "ckpts")

        model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
        tokenizer = MockTokenizer(vocab_size=128)
        buffer = ExperienceBuffer(buffer_file_path=buffer_path)
        lock = threading.Lock()

        for i in range(4):
            buffer.add_sample(f"Pregunta válida {i}", f"Respuesta válida {i}")

        cfg = TrainingConfig()
        cfg.checkpoints_dir = ckpt_dir
        cfg.learning_rate = 1e-3
        cfg.num_epochs = 1
        cfg.batch_size = 2

        trainer = AutonomousTrainer(
            model=model,
            tokenizer=tokenizer,
            buffer=buffer,
            inference_lock=lock,
            training_config=cfg,
            buffer_threshold=4,
        )

        result = trainer.train_cycle()
        assert result["status"] == "success"
        assert buffer.size() == 0, "El buffer debe vaciarse tras un commit exitoso"
        assert os.path.exists(result["checkpoint_path"])
