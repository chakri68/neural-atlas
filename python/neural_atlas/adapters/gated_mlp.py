"""Adapter for dense decoder-only models whose MLP is `down_proj(act(gate_proj(x)) * up_proj(x))`.

Covers the Llama, Qwen2/3 and Gemma 1/2/3 families as implemented in Hugging Face Transformers.
The input to `down_proj` is exactly the gated intermediate vector, so a forward pre-hook on
`down_proj` observes the real forward value rather than a reconstruction.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from .base import MLP_INTERMEDIATE, CapturePoint, UnsupportedModelError

SUPPORTED_MODEL_TYPES = {
    "llama": "llama",
    "qwen2": "qwen",
    "qwen3": "qwen",
    "gemma": "gemma",
    "gemma2": "gemma",
    "gemma3_text": "gemma",
    "gemma3": "gemma",  # multimodal checkpoint; only its text decoder is observed
}

# Where the decoder layers live, by wrapper class layout.
_LAYER_PATHS = (
    "model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
)


def _text_config(config: Any) -> Any:
    return getattr(config, "text_config", None) or config


def _resolve(model: nn.Module, dotted: str) -> Any:
    obj: Any = model
    for part in dotted.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


class GatedMLPAdapter:
    name = "gated-mlp"

    def supports(self, config: Any) -> bool:
        return getattr(config, "model_type", None) in SUPPORTED_MODEL_TYPES

    def _layers(self, model: nn.Module) -> tuple[str, nn.ModuleList]:
        if not self.supports(model.config):
            raise UnsupportedModelError(
                f"model_type {getattr(model.config, 'model_type', None)!r} is not supported; "
                f"supported: {sorted(SUPPORTED_MODEL_TYPES)}"
            )
        for path in _LAYER_PATHS:
            layers = _resolve(model, path)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return path, layers
        raise UnsupportedModelError("could not locate decoder layers in this model")

    def capture_points(self, model: nn.Module) -> list[CapturePoint]:
        path, layers = self._layers(model)
        points = []
        for i, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            down = getattr(mlp, "down_proj", None)
            if not isinstance(down, nn.Linear) or not all(
                isinstance(getattr(mlp, n, None), nn.Linear) for n in ("gate_proj", "up_proj")
            ):
                raise UnsupportedModelError(f"layer {i} has no gated MLP with down_proj")
            points.append(
                CapturePoint(
                    kind=MLP_INTERMEDIATE,
                    layer=i,
                    module_path=f"{path}.{i}.mlp.down_proj",
                    hook="forward_pre",
                    width=down.in_features,
                    module=down,
                )
            )
        return points

    def describe_topology(self, model: nn.Module) -> dict[str, Any]:
        cfg = _text_config(model.config)
        points = self.capture_points(model)
        return {
            "architecture": getattr(model.config, "model_type", None),
            "family": SUPPORTED_MODEL_TYPES[model.config.model_type],
            "num_layers": len(points),
            "hidden_size": getattr(cfg, "hidden_size", None),
            "intermediate_size": getattr(cfg, "intermediate_size", None),
            "vocab_size": getattr(cfg, "vocab_size", None),
            "layers": [p.describe() for p in points],
        }
