"""Standalone streaming runtime for the exported mixed-BF16 pair.

Compiled mode requires a compatible PyTorch build and a C++ toolchain. It
compiles on the target CPU, so AVX-512/BF16 code is not built on an AVX2 host.
"""
from pathlib import Path

import numpy as np
import torch


class PredictionModel:
    def __init__(self, directory=None, precision='bf16', backend='scripted'):
        torch.set_num_threads(1)
        directory = Path(directory) if directory else Path(__file__).resolve().parent
        if backend == 'scripted':
            self.model = torch.jit.load(str(directory/f'{precision}.pt')).eval()
        else:
            # Register only for exported programs; the submission uses plain ATen
            # TorchScript and does not require the newer custom-op/export APIs.
            from analysis.gru_ensemble_optimization import bf16_ops  # noqa: F401
            self.model = torch.export.load(directory/f'{precision}.pt2').module()
            if backend == 'compiled':
                self.model = torch.compile(self.model, fullgraph=True, dynamic=False)
            elif backend != 'eager':
                raise ValueError('backend must be compiled, scripted, or eager')
        self.initial = tuple(torch.zeros(s) for s in
                             ((4, 1, 128), (1, 4, 30), (1, 4, 30), (1, 4, 1), (1, 4, 1)))
        self.sequence, self.state = None, self.initial
        self.features = torch.empty((1, 1, 112))
        self.feature_array = self.features.numpy()
        self.warm_up()

    @torch.inference_mode()
    def warm_up(self):
        self.features.zero_()
        for _ in range(3):
            output = self.model(self.features, *self.initial)
            assert all(x.dtype == torch.float32 for x in output)

    @torch.inference_mode()
    def predict(self, point):
        if point.seq_ix != self.sequence:
            self.sequence, self.state = point.seq_ix, self.initial
        self.feature_array[0, 0] = point.state
        prediction, *self.state = self.model(self.features, *self.state)
        return prediction[0, 0].numpy().copy() if point.need_prediction else None
