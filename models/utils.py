"""Shared loading and validation for trained PyTorch sequence models."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Mapping

import torch

from models.config import CONFIG_SCHEMA_VERSION, MODELS_WITH_CONFIGURABLE_HEAD
from models.feature_engineering import (
    compile_feature_engineering,
    create_feature_engineering,
)
from models.model_factory import MODELS, build_model
from utils import FEATURE_COLUMNS, TARGET_COLUMNS


@dataclass(frozen=True)
class LoadedModel:
    model: torch.nn.Module
    checkpoint: dict
    config: dict
    metadata: dict
    path: Path | None


def _resolve_checkpoint_path(source, *, prefer_last=False):
    path = Path(source).resolve()
    if path.is_dir():
        candidates = ("last.pt", "best.pt") if prefer_last else ("best.pt", "last.pt")
        path = next((path / name for name in candidates if (path / name).exists()), None)
        if path is None:
            raise FileNotFoundError(f"No best.pt or last.pt in {source}")
    return path


def _sidecar_config(path):
    config_path = path.parent / "config.json"
    if not config_path.exists():
        return None
    import json

    return json.loads(config_path.read_text(encoding="utf-8"))


def load_checkpoint(source, *, prefer_last=False):
    """Load a checkpoint and overlay its explicit run configuration sidecar."""
    path = _resolve_checkpoint_path(source, prefer_last=prefer_last)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint at {path} must contain a dictionary")
    checkpoint = dict(checkpoint)
    sidecar = _sidecar_config(path)
    if sidecar is not None:
        checkpoint["config"] = sidecar
    return path, checkpoint


def validate_model_config(config):
    """Reject incomplete or incompatible saved model descriptions."""
    if config.get("features") != FEATURE_COLUMNS:
        raise ValueError("Checkpoint feature order does not match this starterpack")
    if config.get("targets") != list(TARGET_COLUMNS):
        raise ValueError("Checkpoint target order does not match this starterpack")
    model_name = config.get("model")
    if model_name not in MODELS:
        raise ValueError(f"Checkpoint config contains an unknown model: {model_name!r}")
    if model_name in MODELS_WITH_CONFIGURABLE_HEAD:
        head_size = config.get("head_size")
        if not isinstance(head_size, int) or isinstance(head_size, bool) or head_size < 1:
            raise ValueError(
                "Checkpoint config must contain a positive head_size; update its config.json"
            )
    elif config.get("head_size") is not None:
        raise ValueError(f"Checkpoint model {model_name} does not support head_size")
    if config.get("config_schema_version") != CONFIG_SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint config must use schema version {CONFIG_SCHEMA_VERSION}; "
            "update its config.json"
        )
    return model_name


def _saved_features(config):
    name = config.get("feature_engineering", "none")
    if name == "none":
        return None
    return create_feature_engineering(name, config.get("feature_parameters", {}))


def _compile_model_features(model):
    if hasattr(model, "branches"):
        for branch in model.branches:
            if getattr(branch, "compute_features", None) is not None:
                branch.compute_features = compile_feature_engineering(branch.compute_features)
        return
    if getattr(model, "compute_features", None) is not None:
        nested = getattr(model.compute_features, "compute_features", None)
        if nested is not None:
            model.compute_features.compute_features = compile_feature_engineering(nested)
        elif model.__class__.__name__ != "GRUWithTCNFeatures":
            model.compute_features = compile_feature_engineering(model.compute_features)


def model_from_checkpoint(
    checkpoint: Mapping,
    *,
    device="cpu",
    expected_model=None,
    feature_builder: Callable[[dict], object] | None = None,
    compile_features=False,
    training=False,
):
    """Construct one model from its complete saved configuration and weights."""
    if "config" not in checkpoint or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint must contain config and model_state_dict")
    config = copy.deepcopy(checkpoint["config"])
    model_name = validate_model_config(config)
    if expected_model is not None and model_name != expected_model:
        raise ValueError(f"Expected a {expected_model} checkpoint, found {model_name}")
    features = (
        feature_builder(config) if feature_builder is not None else _saved_features(config)
    )
    construction = SimpleNamespace(**config)
    construction.normalize = False
    model, metadata = build_model(construction, compute_features=features)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.train(training)
    if compile_features:
        _compile_model_features(model)
    return model, config, metadata


def load_model(
    source,
    *,
    device="cpu",
    expected_model=None,
    feature_builder=None,
    compile_features=True,
    training=False,
):
    """Load a model and compile its composed single-row feature path by default."""
    path = None
    if isinstance(source, Mapping):
        checkpoint = dict(source)
    else:
        path, checkpoint = load_checkpoint(source)
    model, config, metadata = model_from_checkpoint(
        checkpoint,
        device=device,
        expected_model=expected_model,
        feature_builder=feature_builder,
        compile_features=compile_features,
        training=training,
    )
    return LoadedModel(model, checkpoint, config, metadata, path)
