"""Architecture adapters: where to observe a model, and what the observed tensor means."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from torch import nn

MLP_INTERMEDIATE = "mlp.intermediate"


@dataclass(frozen=True)
class CapturePoint:
    """One observed tensor location in a loaded model."""

    kind: str
    layer: int
    module_path: str
    hook: str  # "forward_pre" (input to module) or "forward" (output of module)
    width: int
    module: nn.Module

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "layer": self.layer,
            "module_path": self.module_path,
            "hook": self.hook,
            "width": self.width,
        }


class UnsupportedModelError(ValueError):
    pass


class ModelAdapter(Protocol):
    name: str

    def supports(self, config: Any) -> bool: ...

    def describe_topology(self, model: nn.Module) -> dict[str, Any]: ...

    def capture_points(self, model: nn.Module) -> list[CapturePoint]: ...
