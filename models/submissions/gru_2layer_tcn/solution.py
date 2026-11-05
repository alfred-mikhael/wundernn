"""Equal-weight streaming ensemble of the two-layer GRU and TCN."""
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
        self.state_inputs = self.session.get_inputs()[1:]
        self.seq_ix = None
        self.state = {}

    def predict(self, data_point):
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.state = {
                item.name: np.zeros(item.shape, dtype=np.float32)
                for item in self.state_inputs
            }
        features = np.asarray(data_point.state, dtype=np.float32).reshape(1, 1, 112)
        output, *buffers = self.session.run(None, {"features": features, **self.state})
        self.state = {item.name: value for item, value in zip(self.state_inputs, buffers)}
        if not data_point.need_prediction:
            return None
        return output[0, 0]
