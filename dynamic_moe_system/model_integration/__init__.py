"""Model integration layer."""

from dynamic_moe_system.model_integration.capabilities import (
    ModelCapabilities,
    assert_compatible,
    get_capabilities,
    list_capabilities,
)
from dynamic_moe_system.model_integration.discovery import DiscoveredCapabilities, discover_moe_capabilities
from dynamic_moe_system.model_integration.loader import (
    LoadedModel,
    ModelMode,
    ModelProvenance,
    ModelProvenanceError,
    load_model,
    resolve_model_mode,
    save_custom_checkpoint,
)

__all__ = [
    "DiscoveredCapabilities",
    "LoadedModel",
    "ModelCapabilities",
    "ModelMode",
    "ModelProvenance",
    "ModelProvenanceError",
    "assert_compatible",
    "discover_moe_capabilities",
    "get_capabilities",
    "list_capabilities",
    "load_model",
    "resolve_model_mode",
    "save_custom_checkpoint",
]
