"""Streaming split-GRU inference with independent EMA state per instrument."""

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
            sess_options=options, providers=["CPUExecutionProvider"],
        )
        self.state_shapes = {
            item.name: tuple(item.shape)
            for item in self.session.get_inputs() if item.name != "features"
        }
        self.state_names = tuple(self.state_shapes)
        self.output_names = ["prediction", *(f"next_{name}" for name in self.state_names)]
        self.branch_indices = (
            list(range(52)) + list(range(104, 112)),
            list(range(52, 104)) + list(range(104, 112)),
        )
        self.seq_ix = None
        self.feed = None

    def predict(self, data_point):
        features = np.asarray(data_point.state, dtype=np.float32).reshape(1, 1, 112)
        if self.feed is None or data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.feed = {
                name: np.zeros(shape, dtype=np.float32)
                for name, shape in self.state_shapes.items()
            }
            for branch, indices in enumerate(self.branch_indices):
                self.feed[f"mean{branch}"][:] = features[0, 0, indices]
        self.feed["features"] = features
        prediction, *states = self.session.run(self.output_names, self.feed)
        self.feed.update(zip(self.state_names, states))
        if not data_point.need_prediction:
            return None
        return prediction[0, 0]
