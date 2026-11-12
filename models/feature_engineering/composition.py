"""Composition of independent causal feature transforms."""

import torch
from torch import nn

from utils import FEATURE_COLUMNS

class CombinedFeatureState(tuple):
    """Independent callback states with the trainer's detach interface."""

    def detach(self):
        return CombinedFeatureState(
            None if state is None else state.detach() for state in self
        )


class CombinedFeatures(nn.Module):
    """Apply callbacks to the same inputs, retaining original inputs once.

    Components are ordered dictionaries with name and parameters entries.
    random_ema returns projections only; other callbacks prefix their outputs
    with the original inputs. Overlapping engineered statistics are retained.
    """

    def __init__(self, components, *, feature_columns=FEATURE_COLUMNS):
        super().__init__()
        self.components = components
        self.callbacks = []
        self.input_size = len(feature_columns)
        self.output_size = self.input_size
        for index, component in enumerate(components):
            from models.feature_engineering.feature_engineering import (
                create_feature_engineering,
            )

            name = component["name"]
            if name == "combined":
                raise ValueError("Nested combined features are not supported")
            callback = create_feature_engineering(
                name,
                component.get("parameters", {}),
                feature_columns=feature_columns,
            )
            if isinstance(callback, nn.Module):
                self.add_module(f"component_{index}", callback)
            self.callbacks.append(callback)
            self.output_size += callback.output_size - (
                0 if name == "random_ema" else self.input_size
            )

    def forward(self, features, state=None):
        states = [None] * len(self.callbacks) if state is None else state
        if len(states) != len(self.callbacks):
            raise ValueError("Expected one state per feature callback")
        outputs, next_states = [features], []
        for component, callback, previous in zip(
            self.components, self.callbacks, states
        ):
            output, next_state = callback(features, previous)
            outputs.append(
                output
                if component["name"] == "random_ema"
                else output[..., self.input_size :]
            )
            next_states.append(next_state)
        return torch.cat(outputs, dim=-1), CombinedFeatureState(next_states)
