"""Stateful CPU ensemble: 70% small GRU and 30% TCN-GRU."""

from pathlib import Path

import numpy as np
import onnxruntime as ort


class StreamingModel:
    def __init__(self, path, options):
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"],
        )
        self.inputs = {item.name: tuple(item.shape) for item in self.session.get_inputs()}
        self.state_names = [name for name in self.inputs if name != "features"]
        self.output_names = ["prediction", *(f"next_{name}" for name in self.state_names)]
        self.feed = None

    def reset(self, features):
        self.feed = {name: np.zeros(self.inputs[name], dtype=np.float32) for name in self.state_names}
        self.feed["mean"][:] = features[:, :1]

    def predict(self, features):
        self.feed["features"] = features
        prediction, *state = self.session.run(self.output_names, self.feed)
        self.feed.update(zip(self.state_names, state))
        return prediction[0, 0]


class PredictionModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        directory = Path(__file__).resolve().parent
        self.small = StreamingModel(directory / "small.onnx", options)
        self.tcn = StreamingModel(directory / "tcn.onnx", options)
        self.seq_ix = None

    def predict(self, data_point):
        features = np.asarray(data_point.state, dtype=np.float32).reshape(1, 1, 112)
        if self.small.feed is None or self.seq_ix != data_point.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.small.reset(features)
            self.tcn.reset(features)
        small = self.small.predict(features)
        tcn = self.tcn.predict(features)
        if not data_point.need_prediction:
            return None
        return np.float32(0.7) * small + np.float32(0.3) * tcn
