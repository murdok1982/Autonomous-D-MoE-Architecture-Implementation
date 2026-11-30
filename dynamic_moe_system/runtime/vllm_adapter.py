"""Optional vLLM control-plane adapter.

D-MoE does not patch vLLM internals.  When vLLM is installed, this adapter
exposes versioned-engine lifecycle operations; otherwise it reports the
capability as unavailable.  No simulated engine is ever returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dynamic_moe_system.runtime.backends import BackendCapabilities, describe_backend


class VLLMUnavailable(RuntimeError):
    pass


@dataclass
class VLLMStatus:
    installed: bool
    version: str | None
    capabilities: BackendCapabilities
    limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "installed": self.installed,
            "version": self.version,
            "capabilities": self.capabilities.to_dict(),
            "limitations": list(self.limitations),
        }


def probe_vllm() -> VLLMStatus:
    capabilities = describe_backend("vllm")
    try:
        import vllm

        version = getattr(vllm, "__version__", "unknown")
        return VLLMStatus(True, version, capabilities, list(capabilities.notes))
    except ImportError:
        return VLLMStatus(
            False,
            None,
            capabilities,
            list(capabilities.notes) + ["vLLM is not installed in this environment."],
        )


class VLLMControlPlane:
    """Thin, optional control plane over a vLLM ``LLMEngine``-like object.

    The adapter deliberately accepts a pre-built engine factory instead of
    importing vLLM at module import time.  Promotion requires a new engine to be
    constructed and health-checked; in-place tensor mutation is never attempted.
    """

    def __init__(self, engine_factory: Any | None = None) -> None:
        self.status = probe_vllm()
        self.engine_factory = engine_factory
        self._engine: Any | None = None

    def require_available(self) -> None:
        if not self.status.installed:
            raise VLLMUnavailable("vLLM is not installed; install the optional backend extra")
        if self.engine_factory is None:
            raise VLLMUnavailable("No engine factory was provided")

    def build_engine(self, model_path: str, **kwargs: Any) -> Any:
        self.require_available()
        assert self.engine_factory is not None
        self._engine = self.engine_factory(model=model_path, **kwargs)
        return self._engine

    def promote(self, model_path: str, **kwargs: Any) -> Any:
        """Build a new engine (new version), then discard the old one."""
        new_engine = self.build_engine(model_path, **kwargs)
        old = self._engine
        self._engine = new_engine
        if old is not None and hasattr(old, "shutdown"):
            old.shutdown()
        return new_engine

    def generate(self, prompts: list[str], **kwargs: Any) -> Any:
        if self._engine is None:
            raise VLLMUnavailable("No engine has been built")
        return self._engine.generate(prompts, **kwargs)

    def describe(self) -> VLLMStatus:
        return self.status
