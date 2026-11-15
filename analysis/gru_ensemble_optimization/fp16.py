"""Convert an exported streaming ONNX graph to FP16 with FP32 interfaces.

Example (run from the starterpack directory):
    python -m analysis.gru_ensemble_optimization.fp16 input.onnx output.onnx

This changes floating-point precision, not integer quantization. CPU runtimes
may promote FP16 operations to FP32, so benchmark before deploying.
"""
import argparse
from pathlib import Path

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel


def convert_streaming_graph(source: Path, destination: Path):
    """Preserve the existing FP32 features, predictions, and state interface."""
    if source.resolve() == destination.resolve():
        raise ValueError("Use a separate output path to preserve the FP32 graph")
    model = convert_float_to_float16(onnx.load(source), keep_io_types=True)
    # Conversion inserts boundary casts; restore ONNX's required node order.
    OnnxModel(model).topological_sort()
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert_streaming_graph(args.source, args.destination)
    print(f"Saved {args.destination} ({args.destination.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
