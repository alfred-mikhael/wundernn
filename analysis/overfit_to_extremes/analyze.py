"""Run from starterpack root: PYTHONPATH=. python analysis/overfit_to_extremes/analyze.py."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.error_analysis import load_predictor, run_inference, write_csv
from utils import METRIC_CLIP, TARGET_COLUMNS, weighted_pearson


OUTPUT = Path(__file__).resolve().parent


def sequence_quartiles(sequence_id, targets, predictions, basis="signed"):
    """Partition raw targets before applying the official metric's clipping."""
    rows = []
    for index, target in enumerate(TARGET_COLUMNS):
        y, p = targets[:, index], predictions[:, index]
        clipped_y = np.clip(y.astype(np.float64), -METRIC_CLIP, METRIC_CLIP)
        error = p.astype(np.float64) - clipped_y
        for basis in (basis,):
            values = np.abs(y) if basis == "absolute" else y
            edges = np.quantile(values, [0, .25, .5, .75, 1])
            bins = np.searchsorted(edges[1:-1], values, side="left")
            assert sum(np.count_nonzero(bins == q) for q in range(4)) == len(y)
            for q in range(4):
                selected = bins == q
                if not selected.any():
                    continue
                e, weights = error[selected], np.abs(clipped_y[selected])
                rows.append(dict(
                    seq_ix=sequence_id, target=target, basis=basis, quartile=q + 1,
                    rows=int(selected.sum()), lower=float(edges[q]), upper=float(edges[q + 1]),
                    score=weighted_pearson(y[selected], p[selected]),
                    mae=float(np.abs(e).mean()), mse=float(np.square(e).mean()),
                    zero_prediction_mse=float(np.square(clipped_y[selected]).mean()),
                    bias=float(e.mean()), mean_abs_target=float(np.abs(y[selected]).mean()),
                    weight_share=float(weights.sum() / np.abs(clipped_y).sum()),
                    weighted_clipped_mse=float(np.dot(weights, e * e) / weights.sum())
                    if weights.sum() else 0.,
                ))
    return rows


def save_summary(rows, metadata, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    bases = sorted({item['basis'] for item in rows})
    write_csv(output / "sequence_quartile_metrics.csv", rows)
    metrics = ["score", "mae", "mse", "zero_prediction_mse", "bias",
               "mean_abs_target", "weight_share", "weighted_clipped_mse"]
    grouped = defaultdict(list)
    for item in rows:
        grouped[item['basis'], item['target'], item['quartile']].append(item)
    summary = []
    for (basis, target, quartile), items in sorted(grouped.items()):
        summary.append(dict(basis=basis, target=target, quartile=quartile,
            **{metric: float(np.mean([item[metric] for item in items])) for metric in metrics},
            sequences=len(items), rows=sum(item['rows'] for item in items),
            score_std=float(np.std([item['score'] for item in items], ddof=1))))
    write_csv(output / "quartile_metrics.csv", summary)
    combined = []
    for basis in bases:
        for quartile in range(1, 5):
            items = [item for item in summary if item['basis'] == basis and item['quartile'] == quartile]
            combined.append(dict(basis=basis, quartile=quartile,
                **{metric: float(np.mean([item[metric] for item in items])) for metric in metrics}))
    write_csv(output / "average_scores.csv", combined)
    fig, axes = plt.subplots(len(bases), 2, figsize=(11, 4 * len(bases)), constrained_layout=True, squeeze=False)
    for row, basis in enumerate(bases):
        for col, metric in enumerate(("score", "mae")):
            for target in TARGET_COLUMNS:
                values = [item for item in summary if item['basis'] == basis and item['target'] == target]
                axes[row, col].plot([item['quartile'] for item in values],
                                    [item[metric] for item in values], "o-", label=target)
            axes[row, col].set(title=f"{basis.title()} target quartiles: {metric}",
                               xlabel="Quartile", xticks=[1, 2, 3, 4])
            axes[row, col].grid(alpha=.25)
            axes[row, col].legend()
    fig.savefig(output / "quartile_scores.png", dpi=160)
    plt.close(fig)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(combined, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", choices=("signed", "absolute"), default="signed")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    output = options.output or (OUTPUT if options.basis == "signed" else OUTPUT / "absolute")
    torch.set_num_threads(4)
    predictor, checkpoint = load_predictor(Path("experiments/mlp_ema/best.pt"), "mlp", "cpu", 1024)
    args = SimpleNamespace(inference_batch_size=8, chunk_size=1024, no_progress=True)
    rows = []

    def consume(groups, ids, raw, targets, masks, predictions, vectors):
        for index, sequence_id in enumerate(ids):
            mask = masks[index]
            if mask.any():
                rows.extend(sequence_quartiles(sequence_id, targets[index][mask],
                                               predictions["mlp_ema"][index][mask], options.basis))
        if groups[-1] % 80 == 79 or len(groups) < 8:
            print(f"Processed {groups[-1] + 1} sequences", flush=True)

    result = run_inference({"mlp_ema": predictor}, Path("datasets/valid.parquet"),
                           args, True, consume, "Target quartiles", capture_vectors=False)
    save_summary(rows, dict(checkpoint=checkpoint, dataset="datasets/valid.parquet",
        loss="weighted_clipped_mse", inference_result=result,
        quartiles=f"Per sequence and target, raw {options.basis} targets; quantile ties stay in lower bin; empty bins excluded",
        mask="need_prediction AND is_scored", averaging="Equal sequence weight, then equal target weight",
        errors="Raw predictions minus targets clipped to [-2,2]",
        score="Reference weighted Pearson; clips both predictions and targets; degenerate scores are zero"), output)


if __name__ == "__main__":
    main()
