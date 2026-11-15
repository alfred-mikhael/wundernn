"""Export compatible equal-weight GRUs as one packed, single-row ONNX graph.

Run from the starterpack with PYTHONPATH=. and pass explicit checkpoint paths.
The original checkpoints are read only; the output graph must be a new file.
"""

import argparse
import hashlib
import json
from pathlib import Path

import onnx
import torch

from analysis.gru_ensemble_optimization.packed import InferenceRowFeatures, PackedGRUs
from models.utils import load_model


def export_ensemble(checkpoints, output, *, fold=True, simplify_variance=True):
    """Preserve checkpoint identity and emit a graph plus provenance metadata."""
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Choose a new output graph path")
    models, provenance = [], []
    for path in checkpoints:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        loaded = load_model(path, compile_features=False)
        if digest != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError(f"Checkpoint changed during loading: {path}")
        models.append(loaded.model.eval())
        provenance.append(dict(path=str(path), sha256=digest, epoch=loaded.checkpoint.get("epoch")))
    profile = models[0].compute_features
    transform = InferenceRowFeatures(profile, simplify_variance=simplify_variance)
    wrapper = PackedGRUs(models, transform, fold=fold).eval()
    shapes = dict(hidden=(len(models),1,models[0].gru.hidden_size),
                  mean=(1,len(profile.spans),len(profile.indices)),
                  variance=(1,len(profile.spans),len(profile.indices)),
                  weight=(1,len(profile.spans),1), squared=(1,len(profile.spans),1))
    example = (torch.zeros(1,1,112), *(torch.zeros(shape) for shape in shapes.values()))
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapper, example, output, dynamo=False, opset_version=17,
                      input_names=["features",*shapes],
                      output_names=["prediction",*("next_"+name for name in shapes)])
    onnx.checker.check_model(onnx.load(output))
    metadata = dict(checkpoints=provenance, weights=[1/len(models)]*len(models),
                    precision="FP32", fold=fold, simplify_variance=simplify_variance,
                    graph_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-fold", action="store_true")
    parser.add_argument("--original-variance", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    metadata = export_ensemble(args.checkpoints, args.output, fold=not args.no_fold,
                               simplify_variance=not args.original_variance)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
