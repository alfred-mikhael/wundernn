"""Stateful CPU inference for the lstm128 checkpoint."""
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
        self.state_shape = self.session.get_inputs()[1].shape
        self.seq_ix = None
        self.hidden = None
        self.cell = None

    def predict(self, data_point):
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.hidden = np.zeros(self.state_shape, dtype=np.float32)
            self.cell = np.zeros(self.state_shape, dtype=np.float32)
        features = np.asarray(data_point.state, dtype=np.float32).reshape(1, 1, 112)
        output, self.hidden, self.cell = self.session.run(
            None, {"features": features, "hidden": self.hidden, "cell": self.cell}
        )
        if not data_point.need_prediction:
            return None
        return output[0, 0]
