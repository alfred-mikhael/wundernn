"""GPU evaluation of FiLM, a plain GRU, and an a6-conditioning ablation."""

import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from analysis.overfit_to_extremes.analyze import save_summary, sequence_quartiles
from scripts.error_analysis import load_predictor, run_inference, write_csv
from utils import FEATURE_COLUMNS, TARGET_COLUMNS, weighted_pearson


OUTPUT = Path(__file__).resolve().parent
HIGH = 0.9141107499599457
TRAIN_HIGH = 0.6427917778491974
LOW = -0.644656777381897


def region_masks(a6):
    return dict(all=np.ones(len(a6), dtype=bool), low=a6 <= LOW,
                middle=(a6 > LOW) & (a6 < HIGH), high=a6 >= HIGH,
                training_q4=a6 > TRAIN_HIGH)


def sufficient_statistics(targets, predictions):
    y, p = np.clip(targets, -2, 2).astype(float), np.clip(predictions, -2, 2).astype(float)
    w = np.abs(y)
    return np.stack([w.sum(0), (w*y).sum(0), (w*p).sum(0),
                     (w*y*y).sum(0), (w*p*p).sum(0), (w*y*p).sum(0)], axis=-1)


def correlations(statistics):
    w, y, p, yy, pp, yp = np.moveaxis(statistics, -1, 0)
    w = np.maximum(w, 1e-30)
    covariance = yp - y*p/w
    denominator = np.sqrt(np.maximum(yy-y*y/w, 0) * np.maximum(pp-p*p/w, 0))
    return np.clip(np.divide(covariance, denominator, out=np.zeros_like(covariance),
                             where=denominator > 1e-16), -1, 1)


def summarize_regions(records):
    rows, bootstrap = [], {}
    rng = np.random.default_rng(42)
    count = len(next(iter(records.values())))
    draws = rng.multinomial(count, np.full(count, 1/count), size=1000)
    for (name, region), items in records.items():
        moments = np.stack([item[0] for item in items])
        scores = correlations(moments.sum(0))
        errors = np.sum([item[1] for item in items], axis=0)
        n = sum(item[2] for item in items)
        rows.append(dict(model=name, region=region, rows=n, t0=scores[0], t1=scores[1],
                         weighted_pearson=scores.mean(), t0_mse=errors[0]/n, t1_mse=errors[1]/n))
        bootstrap[name, region] = correlations((draws @ moments.reshape(count, -1)).reshape(1000, 2, 6))
    comparisons = []
    for region in region_masks(np.zeros(1)):
        for other in ('baseline', 'film_without_a6'):
            difference = bootstrap['film', region] - bootstrap[other, region]
            film = next(row for row in rows if row['model'] == 'film' and row['region'] == region)
            reference = next(row for row in rows if row['model'] == other and row['region'] == region)
            for target, values in [('t0', difference[:, 0]), ('t1', difference[:, 1]),
                                   ('weighted_pearson', difference.mean(1))]:
                lower, upper = np.quantile(values, [.025, .975])
                comparisons.append(dict(region=region, comparison=f'film minus {other}', target=target,
                                        delta=film[target]-reference[target], ci95_lower=lower, ci95_upper=upper))
    return rows, comparisons


def load_models():
    experiments = dict(film=('gru_film_smooth_loss_full_train', 'gru_film'),
                       baseline=('gru_lag_profile_long_horizon_debiased_full_training', 'gru'))
    predictors, checkpoints = {}, {}
    for name, (experiment, architecture) in experiments.items():
        predictors[name], checkpoints[name] = load_predictor(
            Path('experiments')/experiment/'best.pt', architecture, 'cuda', 2048)
    predictors['film_without_a6'] = copy.deepcopy(predictors['film'])
    with torch.no_grad():
        predictors['film_without_a6'].model.conditioning.weight[:, 6].zero_()
    print(json.dumps(checkpoints), flush=True)
    return predictors, checkpoints


def high_regime_quartiles(targets, predictions, a6):
    rows = []
    for side, target in enumerate(TARGET_COLUMNS):
        y, p = targets[:, side], predictions[:, side]
        edges = np.quantile(np.abs(y), [0, .25, .5, .75, 1])
        bins = np.searchsorted(edges[1:-1], np.abs(y), side='left')
        for q in range(4):
            mask = (bins == q) & (a6 >= HIGH)
            error = p[mask].astype(float) - np.clip(y[mask], -2, 2).astype(float)
            rows.append(dict(target=target, quartile=q+1, rows=int(mask.sum()),
                             lower=edges[q], upper=edges[q+1],
                             score=weighted_pearson(y[mask], p[mask]), mse=np.mean(error**2)))
    return rows


def main():
    torch.set_num_threads(1)
    predictors, checkpoints = load_models()
    records = {(name, region): [] for name in predictors for region in region_masks(np.zeros(1))}
    target_chunks, a6_chunks = [], []
    prediction_chunks = {name: [] for name in predictors}
    quartiles = []
    started = time.monotonic()

    def consume(groups, ids, raw, targets, masks, predictions, vectors):
        for index, sequence in enumerate(ids):
            selected = masks[index]
            y = targets[index][selected]
            a6 = raw[index][selected, FEATURE_COLUMNS.index('a6')]
            target_chunks.append(y.copy())
            a6_chunks.append(a6.copy())
            for name in predictors:
                p = predictions[name][index][selected]
                prediction_chunks[name].append(p.copy())
                for region, mask in region_masks(a6).items():
                    errors = p[mask].astype(float)-np.clip(y[mask], -2, 2).astype(float)
                    records[name, region].append((sufficient_statistics(y[mask], p[mask]),
                                                 (errors**2).sum(0), int(mask.sum())))
            quartiles.extend(sequence_quartiles(sequence, y, predictions['film'][index][selected], 'absolute'))
        print(f'Processed {groups[-1]+1} sequences in {time.monotonic()-started:.1f}s', flush=True)

    args = SimpleNamespace(inference_batch_size=64, chunk_size=2048, no_progress=True)
    result = run_inference(predictors, Path('datasets/valid.parquet'), args, True, consume,
                           'FiLM regimes', capture_vectors=False)
    targets, a6 = np.concatenate(target_chunks), np.concatenate(a6_chunks)
    rows, comparisons = summarize_regions(records)
    write_csv(OUTPUT/'regime_metrics.csv', rows)
    write_csv(OUTPUT/'paired_comparisons.csv', comparisons)
    global_rows, high_rows = [], []
    for name, chunks in prediction_chunks.items():
        predictions = np.concatenate(chunks)
        global_rows.extend(dict(model=name, **row) for row in sequence_quartiles('all', targets, predictions, 'absolute'))
        high_rows.extend(dict(model=name, **row) for row in high_regime_quartiles(targets, predictions, a6))
        direct = [weighted_pearson(targets[:, side], predictions[:, side]) for side in range(2)]
        pooled = next(row for row in rows if row['model'] == name and row['region'] == 'all')
        np.testing.assert_allclose(direct, [pooled['t0'], pooled['t1']], atol=1e-10)
    write_csv(OUTPUT/'global_quartile_metrics.csv', global_rows)
    write_csv(OUTPUT/'high_a6_quartile_metrics.csv', high_rows)
    metadata = dict(checkpoints=checkpoints, inference_result=result, high_a6_min=HIGH,
                    training_q4_min=TRAIN_HIGH, low_a6_max=LOW, dataset='datasets/valid.parquet',
                    mask='need_prediction AND is_scored', device='cuda',
                    ablation='Only conditioning.weight[:,6] zeroed in memory; raw a6 and recurrence preserved',
                    quartiles='Global raw absolute targets per target; ties in lower bin; high slices use same edges',
                    errors='Raw predictions minus targets clipped to [-2,2]',
                    bootstrap='1000 paired resamples of complete sequences; pooled WP recomputed; seed=42',
                    caveat='Baseline differs in head size, EMA spans, alpha, and learning rate; ablation is not retraining')
    save_summary(quartiles, metadata, OUTPUT/'per_sequence')
    (OUTPUT/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('REGIMES', json.dumps(rows), flush=True)


if __name__ == '__main__':
    main()
