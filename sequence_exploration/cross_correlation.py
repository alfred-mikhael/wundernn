"""Plot pooled Pearson corr(t0[s], t1[s + lag]) without crossing sequences.

Uses all training sequences and all rows (including warm-up), without clipping
or weighting. Positive lag means t1 occurs later than t0. Run this file from
any directory; outputs default to the directory containing this script.

Use --mode sampled-acf for individual random-sequence cross-correlations and
pooled target ACFs. ACF uses Pearson normalization over overlapping pairs at
each lag, rather than a fixed full-series variance denominator.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import validate_sequence, SEQUENCE_LENGTH


def lag_moments(x, y, lags):
    """Return count, sums, squared sums and products for each valid overlap."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError("Targets must be nonempty, equally sized vectors")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Targets contain nonfinite values")
    if np.any(np.abs(lags) >= len(x)):
        raise ValueError("Lags must be shorter than the sequence")
    start = np.maximum(0, -lags)
    stop = np.minimum(len(x), len(x) - lags)
    moments = [stop - start]
    for values, offset in ((x, 0), (y, lags), (x*x, 0), (y*y, lags)):
        prefix = np.concatenate(([0.0], np.cumsum(values)))
        moments.append(prefix[stop + offset] - prefix[start + offset])
    size = 1 << (2 * len(x) - 1).bit_length()
    products = np.fft.irfft(
        np.conj(np.fft.rfft(x, size)) * np.fft.rfft(y, size), n=size,
    )
    moments.append(products[lags % size])
    return np.asarray(moments)


def pearson_from_moments(moments):
    """Normalize pooled moments; undefined correlations remain NaN."""
    count, sx, sy, sxx, syy, sxy = moments
    covariance = sxy - sx * sy / count
    denominator = np.sqrt(np.maximum(sxx - sx*sx/count, 0)
                          * np.maximum(syy - sy*sy/count, 0))
    result = np.full(count.shape, np.nan)
    np.divide(covariance, denominator, out=result, where=(count > 1) & (denominator > 0))
    return np.clip(result, -1, 1)


def calculate(data, lags):
    totals = np.zeros((6, len(lags)))
    with pq.ParquetFile(data) as parquet:
        if not parquet.num_row_groups:
            raise ValueError("Dataset has no sequences")
        for group in range(parquet.num_row_groups):
            table = parquet.read_row_group(group, columns=[
                "seq_ix", "step_in_seq", "need_prediction", "t0", "t1",
            ])
            validate_sequence(table)
            totals += lag_moments(table["t0"].to_numpy(), table["t1"].to_numpy(), lags)
            if (group + 1) % 1000 == 0:
                print(f"Processed {group + 1}/{parquet.num_row_groups} sequences", flush=True)
        return totals, parquet.num_row_groups


def save_outputs(output, data, lags, moments, sequences):
    output.mkdir(parents=True, exist_ok=True)
    correlation = pearson_from_moments(moments)
    save_curves(output, "cross_correlation", lags, {"": moments},
                f"corr(t0[s], t1[s + lag]) — {sequences:,} training sequences",
                "Lag (steps): positive means t1 occurs later")
    metadata = dict(data=str(data.resolve()), sequences=sequences,
                    max_lag=int(lags[-1]), definition="corr(t0[s], t1[s + lag])",
                    aggregation="Pearson over all within-sequence pairs at each lag",
                    rows="All rows including warm-up; no clipping or weighting")
    (output / "cross_correlation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Zero-lag correlation: {correlation[lags == 0][0]:.6f}")
    print(f"Outputs: {output.resolve()}")


def calculate_sampled_acf(data, lags, sample_count, seed):
    """Pool same-target moments and retain individual sampled cross moments."""
    totals = {target: np.zeros((6, len(lags))) for target in ("t0", "t1")}
    samples = []
    with pq.ParquetFile(data) as parquet:
        if not parquet.num_row_groups:
            raise ValueError("Dataset has no sequences")
        selected = set(np.random.default_rng(seed).choice(
            parquet.num_row_groups, min(sample_count, parquet.num_row_groups), replace=False,
        ).tolist())
        for group in range(parquet.num_row_groups):
            table = parquet.read_row_group(group, columns=[
                "seq_ix", "step_in_seq", "need_prediction", "t0", "t1",
            ])
            sequence, _ = validate_sequence(table)
            values = {target: table[target].to_numpy() for target in totals}
            for target, x in values.items():
                totals[target] += lag_moments(x, x, lags)
            if group in selected:
                samples.append(dict(row_group=group, seq_ix=sequence,
                                    moments=lag_moments(values["t0"], values["t1"], lags)))
            if (group + 1) % 1000 == 0:
                print(f"Processed {group + 1}/{parquet.num_row_groups} sequences", flush=True)
        return totals, samples, parquet.num_row_groups


def save_curves(output, stem, lags, curves, title, xlabel):
    """Save labeled moment series as one plot and a table per curve."""
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for name, moments in curves.items():
        correlation = pearson_from_moments(moments)
        ax.plot(lags, correlation, linewidth=1.3, label=name)
        filename = f"{stem}_{name}.csv" if name else f"{stem}.csv"
        np.savetxt(output / filename,
                   np.column_stack((lags, correlation, moments[0])), delimiter=",",
                   header="lag_steps,pearson_correlation,pair_count", comments="",
                   fmt=["%d", "%.12g", "%d"])
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.axvline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.set(xlabel=xlabel, ylabel="Pearson correlation", title=title, ylim=(-1.02, 1.02))
    ax.grid(alpha=0.2)
    if any(curves):
        ax.legend()
    fig.savefig(output / f"{stem}.png", dpi=180)
    plt.close(fig)


def save_sampled_acf(output, data, lags, totals, samples, sequences, seed):
    output.mkdir(parents=True, exist_ok=True)
    curves = {f"sequence_{sample['seq_ix']}": sample["moments"] for sample in samples}
    save_curves(output, "sampled_cross_correlation", lags, curves,
                "corr(t0[s], t1[s + lag]) — individual random sequences",
                "Lag (steps): positive means t1 occurs later")
    save_curves(output, "pooled_acf", lags, totals,
                f"Target autocorrelation — pooled over {sequences:,} sequences",
                "Lag (steps)")
    metadata = dict(
        data=str(data.resolve()), sequences=sequences, seed=seed,
        samples=[{key: sample[key] for key in ("row_group", "seq_ix")} for sample in samples],
        max_lag=int(lags[-1]), rows="All rows including warm-up; no clipping or weighting",
        cross_correlation="corr(t0[s], t1[s + lag]) separately per sampled sequence",
        acf="corr(target[s], target[s + lag]) pooled over all within-sequence pairs",
        normalization="Lag-specific Pearson means and variances, no per-sequence centering",
    )
    (output / "sampled_acf_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Sampled sequence IDs: {[sample['seq_ix'] for sample in samples]}")
    print(f"Outputs: {output.resolve()}")


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=directory.parent / "datasets/train.parquet")
    parser.add_argument("--max-lag", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=directory)
    parser.add_argument("--mode", choices=("pooled", "sampled-acf"), default="pooled")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 <= args.max_lag < SEQUENCE_LENGTH:
        parser.error(f"--max-lag must be between 0 and {SEQUENCE_LENGTH - 1}")
    if args.samples < 1:
        parser.error("--samples must be positive")
    lags = np.arange(-args.max_lag, args.max_lag + 1)
    if args.mode == "sampled-acf":
        totals, samples, sequences = calculate_sampled_acf(
            args.data, lags, args.samples, args.seed,
        )
        save_sampled_acf(args.output, args.data, lags, totals, samples, sequences, args.seed)
        return
    moments, sequences = calculate(args.data, lags)
    save_outputs(args.output, args.data, lags, moments, sequences)


if __name__ == "__main__":
    main()
