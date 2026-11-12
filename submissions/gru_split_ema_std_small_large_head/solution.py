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
        self.features = np.empty((1, 1, 112), dtype=np.float32)
        self.prediction = np.empty((1, 1, 2), dtype=np.float32)
        self.states = [
            {name: np.zeros(shape, dtype=np.float32) for name, shape in self.state_shapes.items()}
            for _ in range(2)
        ]
        self.bindings = [self._make_binding(index) for index in range(2)]
        self.current = 0
        self.seq_ix = None

    def _make_binding(self, index):
        binding = self.session.io_binding()
        binding.bind_cpu_input("features", self.features)
        for name, value in self.states[index].items():
            binding.bind_cpu_input(name, value)
        outputs = {"prediction": self.prediction}
        outputs.update((f"next_{name}", value) for name, value in self.states[1 - index].items())
        for name, value in outputs.items():
            binding.bind_output(name, device_type="cpu", device_id=0,
                                element_type=np.float32, shape=value.shape,
                                buffer_ptr=value.ctypes.data)
        return binding

    def predict(self, data_point):
        self.features[0, 0] = data_point.state
        if self.seq_ix is None or data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            for value in self.states[self.current].values():
                value.fill(0)
            self.states[self.current]["mean"][:] = self.features[0, 0]
        self.session.run_with_iobinding(self.bindings[self.current])
        self.current = 1 - self.current
        if not data_point.need_prediction:
            return None
        return self.prediction[0, 0].copy()
