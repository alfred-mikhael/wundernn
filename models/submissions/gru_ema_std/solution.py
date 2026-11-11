"""Single-threaded CPU inference for the best GRU with EMA standard deviations."""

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
        self.input_shapes = {item.name: tuple(item.shape) for item in self.session.get_inputs()}
        self.seq_ix = None
        self.hidden = self.mean = self.variance = None

    def predict(self, data_point):
        features = np.asarray(data_point.state, dtype=np.float32).reshape(1, 1, 112)
        if self.hidden is None or data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.hidden = np.zeros(self.input_shapes["hidden"], dtype=np.float32)
            self.mean = np.broadcast_to(features[:, 0:1], self.input_shapes["mean"]).copy()
            self.variance = np.zeros(self.input_shapes["variance"], dtype=np.float32)
        output, self.hidden, self.mean, self.variance = self.session.run(
            None,
            {"features": features, "hidden": self.hidden,
             "mean": self.mean, "variance": self.variance},
        )
        if not data_point.need_prediction:
            return None
        return output[0, 0]
