"""Export mixed-BF16 GRU/FiLM inference without altering FP32 checkpoints."""
import argparse
import json
from pathlib import Path

import torch

from analysis.gru_ensemble_optimization.film_pair import PackedFiLMPair
from analysis.gru_ensemble_optimization.bf16_ops import bf16_bmm
from models.utils import load_model


class BF16FiLMPair(PackedFiLMPair):
    """Use BF16 operands/results for the three large projections only.

    Bias addition, features, gates, normalization, FiLM, head, and persistent
    state remain FP32. The backend controls the dot-product accumulation.
    """

    def __init__(self, models):
        super().__init__(models)
        self.preserve_library_call = True
        for name in ('input_weight', 'recurrent_weight', 'layer_weight'):
            setattr(self, name, getattr(self, name).to(torch.bfloat16))

    def input_projection(self, engineered):
        return self.bf16_projection(engineered, self.input_weight)+self.input_bias

    def bf16_projection(self, values, weights):
        values = values.to(torch.bfloat16)
        if self.preserve_library_call:
            return bf16_bmm(values, weights)
        return torch.bmm(values, weights).float()

    def project(self, values, weights, bias=None):
        if weights.dtype == torch.bfloat16:
            result = self.bf16_projection(values, weights)
        else:
            result = torch.bmm(values, weights)
        return result if bias is None else result+bias


def example_inputs(model):
    spans, indices = len(model.features.spans), len(model.features.indices)
    shapes = ((1, 1, 112), (4, 1, model.width), (1, spans, indices),
              (1, spans, indices), (1, spans, 1), (1, spans, 1))
    return tuple(torch.zeros(shape) for shape in shapes)


def export_models(checkpoints, output):
    output.mkdir(parents=True, exist_ok=True)
    models = [load_model(path, compile_features=False).model.eval() for path in checkpoints]
    reports = {}
    for name, cls in (('fp32', PackedFiLMPair), ('bf16', BF16FiLMPair)):
        model = cls(models).eval().requires_grad_(False)
        example = example_inputs(model)
        program = torch.export.export(model, example)
        torch.export.save(program, output/f'{name}.pt2')
        if isinstance(model, BF16FiLMPair):
            model.preserve_library_call = False
        traced = torch.jit.freeze(torch.jit.trace(model, example))
        torch.jit.save(traced, output/f'{name}.pt')
        with torch.inference_mode():
            eager, exported = model(*example), program.module()(*example)
            assert all(x.dtype == torch.float32 for x in eager)
            for left, right in zip(eager, exported):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
        reports[name] = dict(input_shapes=[list(x.shape) for x in example],
                             bf16_buffers=[n for n, b in model.named_buffers() if b.dtype == torch.bfloat16])
        print('Exported', name, reports[name], flush=True)
    (output/'export.json').write_text(json.dumps(dict(torch_version=torch.__version__,
        checkpoints=[str(p) for p in checkpoints], models=reports), indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('analysis/gru_ensemble_optimization/film_pair'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    names = ('gru_lag_profile_long_horizon_debiased_full_training', 'gru_film_smooth_loss_full_train')
    export_models([args.directory/f'{name}.pt' for name in names], args.directory/'bf16')


if __name__ == '__main__':
    main()
