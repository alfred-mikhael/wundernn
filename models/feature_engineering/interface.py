"""Shared interface and optional compilation for causal feature engineering."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
from torch import nn


@runtime_checkable
class FeatureEngineering(Protocol):
    """A stateful causal transform consumed once for each input window."""

    output_size: int

    def __call__(self, features: torch.Tensor, state=None):
        """Return transformed rows and the state to pass to the next window."""


class CompiledFeatureEngineering:
    """Compile a complete feature transform behind one Python call.

    This wrapper is intended for single-row inference after checkpoint loading.
    Training and export keep the original module so checkpoint keys and ONNX
    tracing remain stable.
    """

    def __init__(self, feature: FeatureEngineering, **compile_options):
        self.feature = feature
        self.output_size = feature.output_size
        compile_options.setdefault("fullgraph", True)
        compile_options.setdefault("dynamic", False)
        self._compiled = torch.compile(feature, **compile_options)

    def __call__(self, features, state=None):
        if features.shape[1] == 1:
            return self._compiled(features, state)
        return self.feature(features, state)


def compile_feature_engineering(feature, **compile_options):
    """Compile the composed one-row path without changing checkpoint keys."""
    if feature is None or isinstance(feature, CompiledFeatureEngineering):
        return feature
    if isinstance(feature, nn.Module):
        if getattr(feature, "_streaming_compiled", False):
            return feature
        eager = feature.forward
        compile_options.setdefault("fullgraph", True)
        compile_options.setdefault("dynamic", False)
        compiled = torch.compile(eager, **compile_options)

        def forward(features, state=None):
            if features.shape[1] == 1:
                return compiled(features, state)
            return eager(features, state)

        feature.forward = forward
        feature._streaming_compiled = True
        return feature
    return CompiledFeatureEngineering(feature, **compile_options)
