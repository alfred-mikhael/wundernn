"""Equal-weight, stateful ONNX ensemble of the seed 42 and seed 43 GRUs."""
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
        self.seq_ix = None
        self.hidden_0 = None
        self.hidden_1 = None

    def predict(self, data_point):
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.hidden_0 = np.zeros((1, 1, 128), dtype=np.float32)
            self.hidden_1 = np.zeros((1, 1, 128), dtype=np.float32)
        features = np.asarray(data_point.state, dtype=np.float32).reshape(1, 1, 112)
        # The graph keeps each GRU's state separate and averages raw predictions.
        output, self.hidden_0, self.hidden_1 = self.session.run(
            None,
            {
                "features": features,
                "hidden_0": self.hidden_0,
                "hidden_1": self.hidden_1,
            },
        )
        if not data_point.need_prediction:
            return None
        return output[0, 0]
