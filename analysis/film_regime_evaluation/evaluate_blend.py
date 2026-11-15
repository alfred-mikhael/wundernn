"""Evaluate fixed GRU blends on scored and all validation rows."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from models.engine import accumulate_validation_scores
from scripts.error_analysis import load_predictor, run_inference, write_csv
from utils import GlobalAccumulator, WARMUP


def main():
    torch.set_num_threads(1)
    output = Path(__file__).resolve().parent
    experiments = dict(gru=('gru_lag_profile_long_horizon_debiased_full_training', 'gru'),
                       film=('gru_film_smooth_loss_full_train', 'gru_film'),
                       linear=('linear_lag_profile_alpha0.5', 'linear'),
                       mlp=('mlp_lag_profile_alpha0.5', 'mlp'))
    blends = {
        'gru25_film75': ('film', 0.25),
        'gru50_film50': ('film', 0.5),
        'gru75_film25': ('film', 0.75),
        'gru80_film20': ('film', 0.8),
        'gru80_linear20': ('linear', 0.8),
        'gru80_mlp20': ('mlp', 0.8),
    }
    predictors, checkpoints = {}, {}
    for name, (experiment, architecture) in experiments.items():
        predictors[name], checkpoints[name] = load_predictor(
            Path('experiments') / experiment / 'best.pt', architecture, 'cuda', 2048)
    accumulators = {name: {panel: GlobalAccumulator() for panel in ('scored', 'unscored', 'all')}
                    for name in (*predictors, *blends)}
    started = time.monotonic()

    def consume(groups, ids, raw, targets, masks, predictions, vectors):
        for name, values in predictions.items():
            accumulate_validation_scores(accumulators[name], targets, values, masks)
        for name, (other, weight) in blends.items():
            blended = weight * predictions['gru'] + (1 - weight) * predictions[other]
            accumulate_validation_scores(accumulators[name], targets, blended, masks)
        print(f'Processed {groups[-1] + 1} sequences in {time.monotonic() - started:.1f}s', flush=True)

    args = SimpleNamespace(inference_batch_size=64, chunk_size=2048, no_progress=True)
    result = run_inference(predictors, Path('datasets/valid.parquet'), args, True, consume,
                           'GRU blend sweep', capture_vectors=False)
    rows = [dict(model=name, panel=panel, **accumulator.result())
            for name, panels in accumulators.items() for panel, accumulator in panels.items()]
    # These two checkpoints were selected on the complete validation dataset.
    for name in ('gru', 'film'):
        scores = accumulators[name]['scored'].result()
        np.testing.assert_allclose(scores['weighted_pearson'],
                                   checkpoints[name]['checkpoint_metrics']['valid_wp'], atol=1e-7)
    write_csv(output / 'blend_sweep_metrics.csv', rows)
    metadata = dict(checkpoints=checkpoints, dataset='datasets/valid.parquet', device='cuda',
                    weights={name: dict(gru=weight, **{other: 1-weight})
                             for name, (other, weight) in blends.items()},
                    blend='Raw predictions averaged before metric clipping',
                    panels=dict(scored='need_prediction AND is_scored',
                                unscored='Post-warmup complement of scored rows',
                                all=f'All rows after the first {WARMUP} warm-up rows of each sequence'),
                    inference_result=result, metrics=rows)
    (output / 'blend_sweep_results.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()
