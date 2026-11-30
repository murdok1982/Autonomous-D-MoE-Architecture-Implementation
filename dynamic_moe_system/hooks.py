"""Deterministic forward-hook management.

Every consumer that temporarily registers hooks must use this context manager.
Hooks are removed in ``finally`` even if inference/training raises.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch.nn as nn


def _wrap_router_output(name: str, store: dict[str, Any]):
    def hook(module: nn.Module, inputs: Any, output: Any) -> None:
        store[name] = output

    return hook


@contextmanager
def capture_router_outputs(
    blocks: list[tuple[str, nn.Module]],
) -> Iterator[dict[str, Any]]:
    """Capture gate outputs for the duration of the context."""
    store: dict[str, Any] = {}
    handles: list[Any] = []
    try:
        for name, block in blocks:
            router = getattr(block, "gate", None)
            if router is not None:
                handles.append(router.register_forward_hook(_wrap_router_output(name, store)))
        yield store
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass


@contextmanager
def temporary_hooks(
    blocks: list[tuple[str, nn.Module]],
    callback,
) -> Iterator[None]:
    """Generic hook context for callers that need a custom callback."""
    handles: list[Any] = []
    try:
        for name, block in blocks:
            router = getattr(block, "gate", None)
            if router is not None:
                handles.append(router.register_forward_hook(callback(name)))
        yield
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
