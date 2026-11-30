"""Continual-learning wiring and independent validation in the trainer."""

from __future__ import annotations

import threading

from dynamic_moe_system.autonomous_trainer import AutonomousTrainer
from dynamic_moe_system.config import ContinualConfig, TrainingConfig
from dynamic_moe_system.continual_learning import ContinualLearningEngine
from dynamic_moe_system.telemetry_and_buffer import ExperienceBuffer
from dynamic_moe_system.test_pipeline import MockMoEModel, MockTokenizer


def _buffer(path: str, prompt_prefix: str) -> ExperienceBuffer:
    buffer = ExperienceBuffer(buffer_file_path=path)
    for index in range(6):
        buffer.add_sample(f"{prompt_prefix} question {index}", f"answer {index}", domain="code")
    return buffer


def _trainer(tmp_path, engine=None, validation=None, strict=False, task_loaders=None):
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    tokenizer = MockTokenizer(128)
    buffer = _buffer(str(tmp_path / "buffer.jsonl"), "train")
    cfg = TrainingConfig(
        num_epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        checkpoints_dir=str(tmp_path / "checkpoints"),
        regression_threshold=10.0,
        require_validation_dataset=strict,
    )
    trainer = AutonomousTrainer(
        model=model,
        tokenizer=tokenizer,
        buffer=buffer,
        inference_lock=threading.Lock(),
        training_config=cfg,
        validation_dataset=validation,
        validation_dataset_id="holdout-1" if validation else None,
        continual_engine=engine,
        task_loaders=task_loaders,
    )
    return trainer, model, buffer


def test_training_uses_explicit_holdout_and_reports_verified(tmp_path):
    validation = [{"prompt": f"validation question {i}", "answer": f"validation answer {i}"} for i in range(4)]
    task_loader = validation
    engine = ContinualLearningEngine(
        MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2),
        ContinualConfig(enable_lwf=True, enable_replay=True, enable_ewc=True),
    )
    trainer, model, buffer = _trainer(
        tmp_path, engine=engine, validation=validation, strict=True, task_loaders={"code": task_loader}
    )
    engine.model = model
    engine.ewc.model = model
    result = trainer.train_cycle()
    assert result["status"] == "success", result
    assert result["validation_performed"] is True
    assert result["validation_status"] == "VERIFIED_HOLDOUT"
    assert "post_val_loss" in result
    assert result["continual"]["technique_usage"]["lwf"] > 0
    assert buffer.size() == 0
    assert result["forgetting_report"]["tasks"] == ["code"]


def test_validation_dataset_accepts_target_key(tmp_path):
    validation = [{"prompt": f"val question {i}", "target": f"val answer {i}"} for i in range(3)]
    trainer, _model, _buffer = _trainer(tmp_path, validation=validation, strict=True)
    result = trainer.train_cycle()
    assert result["status"] == "success", result
    assert result["validation_performed"] is True


def test_strict_mode_blocks_without_holdout(tmp_path):
    trainer, model, _buffer = _trainer(tmp_path, strict=True)
    initial = len(model.layers[0].moe_block.experts)
    result = trainer.train_cycle()
    assert result["status"] == "blocked"
    assert len(model.layers[0].moe_block.experts) == initial


def test_train_validation_leakage_is_blocked(tmp_path):
    leaked = [{"prompt": f"train question {i}", "answer": f"answer {i}"} for i in range(2)]
    trainer, model, _buffer = _trainer(tmp_path, validation=leaked, strict=True)
    initial = len(model.layers[0].moe_block.experts)
    result = trainer.train_cycle()
    assert result["status"] == "blocked"
    assert "leakage" in result["reason"]
    assert len(model.layers[0].moe_block.experts) == initial


def test_no_holdout_is_marked_unverified_not_reused(tmp_path):
    trainer, _model, _buffer = _trainer(tmp_path)
    result = trainer.train_cycle()
    assert result["status"] == "success"
    assert result["validation_performed"] is False
    assert result["validation_status"] == "UNVERIFIED_NO_HOLDOUT"
