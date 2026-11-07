"""Evaluate a PyTorch GRU checkpoint or a stateful ONNX GRU/ensemble.

From the starterpack root:
    python -m models.evaluate --checkpoint models/runs/gru_subset/best.pt \
        --batch-size 32 --device cuda
    python -m models.evaluate \
        --checkpoint models/submissions/gru_clipped_weighted_ensemble/model.onnx \
        --batch-size 32 --device cpu

Evaluates the full validation set by default. --sequences selects a reproducible
random subset. Reports masked MSE and the official dataset-global Weighted
Pearson score. Model inference runs on the chosen device; metric aggregation
uses the existing CPU scorer. ONNX files are detected by their .onnx extension.
Dynamic ONNX models use batches/chunks; fixed single-row exports are stepped
internally. ONNX CUDA requires ONNX Runtime's CUDA execution provider.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from explore_features import positive_int
from models.data import select_groups
from models.feature_engineering import FEATURE_CALLBACKS
from models.architectures.gru import GRURegressor
from models.train import run_epoch
from utils import FEATURE_COLUMNS, TARGET_COLUMNS


class OnnxRegressor(torch.nn.Module):
    """Adapt the starterpack's stateful ONNX exports to run_epoch validation."""

    def __init__(self, path, device, threads):
        super().__init__()
        import onnxruntime as ort

        cuda_available = "CUDAExecutionProvider" in ort.get_available_providers()
        self.device_name = (
            ("cuda" if cuda_available else "cpu") if device == "auto" else device
        )
        if self.device_name == "cuda" and not cuda_available:
            raise ValueError(
                "ONNX CUDA is unavailable. Use onnxruntime-gpu or --device cpu."
            )
        provider = (
            "CUDAExecutionProvider"
            if self.device_name == "cuda"
            else "CPUExecutionProvider"
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=[provider]
        )
        if self.session.get_providers()[0] != provider:
            raise ValueError(
                f"ONNX Runtime could not initialize {provider}; use --device cpu."
            )

        inputs = {item.name: item for item in self.session.get_inputs()}
        outputs = {item.name: item for item in self.session.get_outputs()}
        features = inputs.get("features")
        if (
            features is None
            or len(features.shape) != 3
            or features.shape[2] != len(FEATURE_COLUMNS)
        ):
            raise ValueError("ONNX features must have shape [batch, steps, 112].")
        if any(isinstance(size, int) and size != 1 for size in features.shape[:2]):
            raise ValueError("ONNX batch and step axes must be dynamic or fixed to 1.")
        self.single_batch = features.shape[0] == 1
        self.single_step = features.shape[1] == 1
        self.states = [item for name, item in inputs.items() if name != "features"]
        if not self.states or any(
            not item.name.startswith("hidden")
            or len(item.shape) != 3
            or not all(
                isinstance(item.shape[i], int) and item.shape[i] > 0 for i in (0, 2)
            )
            or isinstance(item.shape[1], int)
            and item.shape[1] != 1
            for item in self.states
        ):
            raise ValueError(
                "ONNX hidden states must have shape [layers, batch, hidden_size]."
            )
        self.single_batch |= any(item.shape[1] == 1 for item in self.states)
        prediction_names = [
            name for name in ("prediction", "predictions") if name in outputs
        ]
        if len(prediction_names) != 1:
            raise ValueError("ONNX must expose a prediction or predictions output.")
        self.output_names = prediction_names + [
            f"next_{item.name}" for item in self.states
        ]
        if any(name not in outputs for name in self.output_names):
            raise ValueError(
                "ONNX must expose a next_hidden output for each hidden input."
            )
        prediction = outputs[prediction_names[0]]
        if len(prediction.shape) != 3 or prediction.shape[2] != len(TARGET_COLUMNS):
            raise ValueError("ONNX predictions must have shape [batch, steps, 2].")
        if any(
            item.type != "tensor(float)"
            for item in [*inputs.values(), *outputs.values()]
        ):
            raise ValueError("ONNX inputs and outputs must use float32.")

    def _predict(self, features, hidden):
        feed = {item.name: state for item, state in zip(self.states, hidden)}
        feed["features"] = features
        prediction, *hidden = self.session.run(self.output_names, feed)
        return prediction, hidden

    def forward(self, features, hidden=None):
        # ONNX Runtime owns device transfers; the shared evaluator uses CPU tensors.
        features = features.numpy()
        batch, steps = features.shape[:2]
        if hidden is None:
            hidden = [
                np.zeros((item.shape[0], batch, item.shape[2]), dtype=np.float32)
                for item in self.states
            ]
        if not self.single_batch and not self.single_step:
            prediction, hidden = self._predict(features, hidden)
            return torch.from_numpy(prediction), hidden

        prediction = np.empty((batch, steps, len(TARGET_COLUMNS)), dtype=np.float32)
        batch_size = 1 if self.single_batch else batch
        chunk_size = 1 if self.single_step else steps
        for start in range(0, batch, batch_size):
            rows = slice(start, start + batch_size)
            states = [state[:, rows] for state in hidden]
            for step in range(0, steps, chunk_size):
                window = slice(step, step + chunk_size)
                prediction[rows, window], states = self._predict(
                    features[rows, window], states
                )
            for state, updated in zip(hidden, states):
                state[:, rows] = updated
        return torch.from_numpy(prediction), hidden


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="PyTorch checkpoint or .onnx model",
    )
    parser.add_argument(
        "--validation", type=Path, default=Path("datasets/valid.parquet")
    )
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--chunk-size", type=positive_int, default=1024)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument(
        "--sequences", type=positive_int, help="default: all validation sequences"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, help="optional JSON report; must not already exist"
    )
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output already exists; choose a new --output path.")
    torch.set_num_threads(args.threads)
    is_onnx = args.checkpoint.suffix.lower() == ".onnx"
    checkpoint_epoch = None
    if is_onnx:
        try:
            model = OnnxRegressor(args.checkpoint, args.device, args.threads)
        except ValueError as error:
            parser.error(str(error))
        device_name = model.device_name
        evaluation_device = torch.device("cpu")
    else:
        device_name = args.device
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name == "cuda" and not torch.cuda.is_available():
            parser.error(
                "CUDA is unavailable. Use a CUDA-enabled PyTorch environment or --device cpu."
            )
        evaluation_device = torch.device(device_name)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if config["features"] != FEATURE_COLUMNS or config["targets"] != list(
            TARGET_COLUMNS
        ):
            raise ValueError(
                "Checkpoint feature/target order does not match this starterpack"
            )
        feature_name = config.get("feature_engineering", "none")
        compute_features = (
            None
            if feature_name == "none"
            else FEATURE_CALLBACKS[feature_name](**config.get("feature_parameters", {}))
        )
        model = GRURegressor(
            config["hidden_size"], config["layers"], compute_features=compute_features
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(evaluation_device).eval()
        checkpoint_epoch = checkpoint["epoch"]
    if evaluation_device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with pq.ParquetFile(args.validation) as parquet, torch.inference_mode():
        groups = select_groups(
            parquet, args.sequences, np.random.default_rng(args.seed)
        )
        print(
            f"Backend: {'ONNX' if is_onnx else 'PyTorch'}; device: {device_name}; "
            f"sequences: {len(groups)}; batch size: {args.batch_size}"
        )
        metrics = run_epoch(
            model,
            parquet,
            groups,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            device=evaluation_device,
            progress=not args.no_progress,
        )
    if evaluation_device.type == "cuda":
        torch.cuda.synchronize()
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": checkpoint_epoch,
        "backend": "onnx" if is_onnx else "pytorch",
        "validation": str(args.validation.resolve()),
        "device": device_name,
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "seed": args.seed,
        "row_groups": groups,
        "elapsed_seconds": time.perf_counter() - started,
        "metrics": metrics,
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
