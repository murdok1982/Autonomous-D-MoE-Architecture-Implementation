"""P0.3/P0.4 (3.0): strict config validation, migrations and invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dynamic_moe_system.config import CONFIG_SCHEMA_VERSION, ConfigError, MoESystemConfig, RoutingConfig, TrainingConfig


def test_unknown_keys_are_rejected_not_silently_dropped():
    with pytest.raises(ConfigError) as exc:
        MoESystemConfig.from_dict({"model": {"num_experts": 4}, "unknown_section": {}})
    assert "unknown_section" in str(exc.value)
    with pytest.raises(ConfigError):
        MoESystemConfig.from_dict({"model": {"mystery": 1}})


def test_ranges_and_cross_field_validation():
    with pytest.raises(ConfigError):
        MoESystemConfig.from_dict({"training": {"learning_rate": -1}})
    with pytest.raises(ConfigError):
        MoESystemConfig.from_dict({"routing": {"top_k": 8, "max_top_k": 4}})
    with pytest.raises(ValidationError):
        RoutingConfig(top_k=9, max_top_k=4)


def test_legacy_v1_migration_is_explicit_and_reproducible(tmp_path):
    legacy = {"model": {"num_experts": 4, "num_experts_per_tok": 2}}
    config = MoESystemConfig.from_dict(legacy)
    assert config.schema_version == CONFIG_SCHEMA_VERSION
    assert config.training.require_validation_dataset is False
    assert config.runtime.enabled is True
    path = tmp_path / "config.json"
    config.save_json(str(path))
    reloaded = MoESystemConfig.load_json(str(path))
    assert reloaded.to_dict() == config.to_dict()


def test_schema_version_is_required_after_migration(tmp_path):
    path = tmp_path / "future.json"
    path.write_text('{"schema_version": 99}', encoding="utf-8")
    with pytest.raises(ConfigError):
        MoESystemConfig.load_json(str(path))


def test_assignment_validation_keeps_api_compatibility():
    cfg = TrainingConfig()
    cfg.num_epochs = 2
    assert cfg.num_epochs == 2
    with pytest.raises(ValidationError):
        cfg.num_epochs = 0
