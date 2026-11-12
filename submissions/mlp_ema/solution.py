"""Streaming MLP inference with causal EWMA features."""

from pathlib import Path

import numpy as np
import onnxruntime as ort


class PredictionModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(Path(__file__).resolve().with_name("model.onnx")),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.state_shape = tuple(self.session.get_inputs()[1].shape)
        self.seq_ix = None
        self.mean = None

    def predict(self, data_point):
        features = np.asarray(data_point.state, dtype=np.float32).reshape(1, 1, 112)
        if self.mean is None or data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.mean = np.broadcast_to(features, self.state_shape).copy()
        prediction, self.mean = self.session.run(
            ["prediction", "next_mean"], {"features": features, "mean": self.mean}
        )
        if not data_point.need_prediction:
            return None
        return prediction[0, 0]
