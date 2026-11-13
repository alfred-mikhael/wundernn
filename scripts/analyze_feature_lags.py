"""Rank features by mean absolute per-sequence lagged Pearson correlation.

Run from the starterpack directory:
    python -m scripts.analyze_feature_lags

Positive lag compares feature[t] with target[t + lag]. All overlapping rows,
including warm-up, are used without clipping or weighting. Correlations are
computed independently within sequences before taking absolute values and
averaging. Undefined correlations (zero variance) are excluded and counted.
"""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from sequence_exploration.cross_correlation import lag_moments, pearson_from_moments
import matplotlib.pyplot as plt
from utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, TARGET_COLUMNS, validate_sequence


def sequence_correlations(features, targets, lags):
    """Return signed Pearson correlations with shape (target, lag, feature)."""
    features = np.asarray(features, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if (features.ndim != 2 or targets.ndim != 2
            or len(features) != len(targets) or len(features) < 2):
        raise ValueError("Features and targets must be matrices with matching rows")
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise ValueError("Features and targets must be finite")
    # Center before calculating moments to reduce cancellation for large offsets.
    features = features - features.mean(axis=0)
    targets = targets - targets.mean(axis=0)
    result = np.empty((targets.shape[1], len(lags), features.shape[1]))
    for target in range(targets.shape[1]):
        for feature in range(features.shape[1]):
            result[target, :, feature] = pearson_from_moments(
                lag_moments(features[:, feature], targets[:, target], lags)
            )
    return result


def sample_correlations(data, sequences, seed, lags):
    """Read a reproducible sample of complete training sequences."""
    records, correlations = [], []
    columns = ["seq_ix", "step_in_seq", "need_prediction",
               *FEATURE_COLUMNS, *TARGET_COLUMNS]
    with pq.ParquetFile(data) as parquet:
        missing = set(columns) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        if parquet.num_row_groups < sequences:
            raise ValueError(f"Requested {sequences} sequences; only "
                             f"{parquet.num_row_groups} available")
        groups = np.sort(np.random.default_rng(seed).choice(
            parquet.num_row_groups, sequences, replace=False,
        ))
        for index, group in enumerate(groups, start=1):
            table = parquet.read_row_group(int(group), columns=columns)
            sequence, _ = validate_sequence(table)
            features = np.column_stack([table[name].to_numpy() for name in FEATURE_COLUMNS])
            targets = np.column_stack([table[name].to_numpy() for name in TARGET_COLUMNS])
            correlations.append(sequence_correlations(features, targets, lags))
            records.append({"row_group": int(group), "seq_ix": sequence})
            print(f"Processed sequence {index}/{sequences}", flush=True)
    return np.stack(correlations), records


def summarize_correlations(correlations):
    """Average magnitudes equally across valid sequences, preserving sign diagnostics."""
    valid = np.isfinite(correlations)
    counts = valid.sum(axis=0)
    values = np.where(valid, correlations, 0)
    summaries = {}
    for name, totals in (("mean_abs_correlation", np.abs(values).sum(axis=0)),
                         ("mean_signed_correlation", values.sum(axis=0))):
        summaries[name] = np.divide(
            totals, counts, out=np.full(counts.shape, np.nan), where=counts > 0,
        )
    summaries["min_signed_correlation"] = np.where(
        counts > 0, np.where(valid, correlations, np.inf).min(axis=0), np.nan,
    )
    summaries["max_signed_correlation"] = np.where(
        counts > 0, np.where(valid, correlations, -np.inf).max(axis=0), np.nan,
    )
    summaries["valid_sequences"] = counts
    summaries["positive_sequences"] = (valid & (correlations > 0)).sum(axis=0)
    summaries["negative_sequences"] = (valid & (correlations < 0)).sum(axis=0)
    return summaries


def ranked_indices(scores, limit):
    """Select finite scores descending, breaking ties by original array order."""
    flattened = scores.ravel()
    valid = np.flatnonzero(np.isfinite(flattened))
    return valid[np.argsort(-flattened[valid], kind="stable")[:limit]]


def write_rankings(path, summaries, per_lag):
    """Write top three features per lag or top twenty feature/lag pairs per target."""
    scores = summaries["mean_abs_correlation"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["target", "lag", "rank", "feature", *summaries])
        for target, name in enumerate(TARGET_COLUMNS):
            groups = range(scores.shape[1]) if per_lag else [None]
            for group in groups:
                selected = scores[target] if group is None else scores[target, group]
                for rank, index in enumerate(ranked_indices(selected, 3 if per_lag else 20), 1):
                    lag, feature = (divmod(int(index), scores.shape[2])
                                    if group is None else (group, int(index)))
                    writer.writerow([name, lag, rank, FEATURE_COLUMNS[feature],
                                     *(values[target, lag, feature] for values in summaries.values())])


def plot_target(correlations, summaries, target):
    """Plot magnitudes alongside signed sequence values for the leading pairs."""
    scores = summaries["mean_abs_correlation"][target]
    finite_scores = summaries["mean_abs_correlation"]
    finite_scores = finite_scores[np.isfinite(finite_scores)]
    magnitude_limit = min(1.0, float(finite_scores.max()) * 1.1) if finite_scores.size else 1.0
    magnitude_limit = max(magnitude_limit, 0.01)
    pairs = [divmod(int(index), scores.shape[1])
             for index in ranked_indices(scores, 20)]
    fig, axes = plt.subplots(2, 2, figsize=(17, 12), layout="constrained")
    heatmap, curves, ranking, signed = axes.flat
    image = heatmap.imshow(scores.T, aspect="auto", origin="lower", vmin=0, vmax=magnitude_limit,
                           extent=(-0.5, scores.shape[0] - 0.5, -0.5, scores.shape[1] - 0.5),
                           cmap="viridis", interpolation="nearest")
    ticks = np.arange(0, len(FEATURE_COLUMNS), 8)
    heatmap.set(yticks=ticks, yticklabels=np.asarray(FEATURE_COLUMNS)[ticks],
                xlabel="Lag (steps)", title="All features · mean |r| (shared scale across targets)")
    fig.colorbar(image, ax=heatmap, label="Mean |Pearson r|")
    # The winning feature may change at every lag.
    ordered = np.sort(np.where(np.isfinite(scores), scores, -np.inf), axis=1)[:, ::-1]
    for rank in range(min(3, scores.shape[1])):
        values = np.where(np.isfinite(ordered[:, rank]), ordered[:, rank], np.nan)
        curves.plot(values, label=f"Rank {rank + 1}", linewidth=1.5)
    curves.set(xlabel="Lag (steps)", ylabel="Mean |Pearson r|", ylim=(0, magnitude_limit),
               title="Top three magnitudes at each lag · features may change")
    curves.legend()
    labels = [f"{FEATURE_COLUMNS[feature]} · lag {lag}" for lag, feature in pairs]
    positions = np.arange(len(pairs))
    ranking.barh(positions, [scores[lag, feature] for lag, feature in pairs], color="#247c9c")
    ranking.set(yticks=positions, yticklabels=labels, xlim=(0, magnitude_limit),
                xlabel="Mean |Pearson r|", title="Top 20 feature / lag pairs")
    ranking.invert_yaxis()
    for position, (lag, feature) in enumerate(pairs):
        values = correlations[:, target, lag, feature]
        signed.scatter(values, position + np.linspace(-0.22, 0.22, len(values)),
                       s=18, alpha=0.7, color="#247c9c")
        signed.scatter(summaries["mean_signed_correlation"][target, lag, feature],
                       position, marker="D", s=25, color="#d47b19")
    signed.axvline(0, color="gray", linewidth=1)
    signed.set(yticks=positions, yticklabels=labels, xlim=(-1.02, 1.02),
               xlabel="Signed Pearson r", title="Same pairs · blue: sequences; orange: signed mean")
    signed.invert_yaxis()
    for axis in (curves, ranking, signed):
        axis.grid(axis="x", alpha=0.2)
    fig.suptitle(f"{TARGET_COLUMNS[target]} · {len(correlations)} training sequences", fontsize=18)
    return fig


def ranking_table(summaries, target, lag=None):
    """Build an inspectable ranking table with sign diagnostics in hover text."""
    scores = summaries["mean_abs_correlation"][target]
    selected = scores if lag is None else scores[lag]
    rows = []
    for rank, index in enumerate(ranked_indices(selected, 20 if lag is None else 3), 1):
        step, feature = divmod(int(index), scores.shape[1]) if lag is None else (lag, int(index))
        values = {key: value[target, step, feature] for key, value in summaries.items()}
        detail = (f"Signed range: {values['min_signed_correlation']:.4f} to "
                  f"{values['max_signed_correlation']:.4f}; "
                  f"valid sequences: {values['valid_sequences']}")
        rows.append(f'<tr title="{detail}"><td>{rank}</td><td>{step}</td>'
                    f'<td>{FEATURE_COLUMNS[feature]}</td><td>{values["mean_abs_correlation"]:.4f}</td>'
                    f'<td>{values["mean_signed_correlation"]:+.4f}</td>'
                    f'<td>{values["positive_sequences"]} / {values["negative_sequences"]}</td></tr>')
    return ('<table><thead><tr><th>Rank</th><th>Lag</th><th>Feature</th><th>Mean |r|</th>'
            '<th>Signed mean</th><th>Positive / negative</th></tr></thead><tbody>'
            + "".join(rows) + '</tbody></table>')


def write_report(output, correlations):
    """Save standalone HTML and exportable PNG figures from existing results."""
    summaries = summarize_correlations(correlations)
    sections = []
    for target, name in enumerate(TARGET_COLUMNS):
        fig = plot_target(correlations, summaries, target)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=150)
        plt.close(fig)
        (output / f"{name}_correlations.png").write_bytes(buffer.getvalue())
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        lag_tables = "".join(
            f'<details><summary>Lag {lag}</summary>{ranking_table(summaries, target, lag)}</details>'
            for lag in range(correlations.shape[2])
        )
        sections.append(f'<section id="{name}"><h2>{name}</h2>'
                        f'<a href="{name}_correlations.png">Download figure</a>'
                        f'<img alt="{name} correlation magnitude and sign plots" src="data:image/png;base64,{encoded}">'
                        '<h3>Top 20 pairs</h3>' + ranking_table(summaries, target)
                        + '<details><summary>Inspect top three features at each lag</summary>'
                        + lag_tables + '</details></section>')
    document = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<title>Feature correlations across lags</title><style>'
                'body{font:16px system-ui;color:#203047;background:#f5f7fa;max-width:1500px;margin:32px auto;padding:0 20px}'
                'section{background:white;padding:24px;margin:24px 0;border-radius:12px}'
                'img{width:100%;height:auto}table{border-collapse:collapse;width:100%;margin:16px 0}'
                'td,th{text-align:left;padding:8px;border-bottom:1px solid #dde3eb}'
                'tbody tr:hover{background:#eaf4fa}summary{cursor:pointer;padding:8px}a{color:#176582}'
                '</style><h1>Feature correlations across lags</h1>'
                f'<p>{len(correlations)} sequences · lags 0–{correlations.shape[2] - 1} · '
                'ranked by mean absolute per-sequence Pearson correlation.</p>'
                '<p>Positive lag compares feature[t] with target[t + lag]. All overlapping rows include '
                'warm-up; no clipping or weighting. Undefined correlations are excluded. '
                'Blue dots on both sides of zero reveal sign reversals across sequences. '
                'Hover table rows for signed ranges and valid counts.</p>'
                '<nav><a href="#t0">Target t0</a> · <a href="#t1">Target t1</a> · '
                '<a href="top3_features_per_lag.csv">Top three CSV</a> · '
                '<a href="top20_feature_lag_pairs.csv">Top 20 CSV</a></nav>'
                + "".join(sections) + '</html>')
    (output / "report.html").write_text(document, encoding="utf-8")


def save_outputs(output, data, seed, correlations, records):
    output.mkdir(parents=True, exist_ok=True)
    summaries = summarize_correlations(correlations)
    write_rankings(output / "top3_features_per_lag.csv", summaries, per_lag=True)
    write_rankings(output / "top20_feature_lag_pairs.csv", summaries, per_lag=False)
    np.savez_compressed(
        output / "sequence_correlations.npz", correlations=correlations,
        features=np.asarray(FEATURE_COLUMNS), targets=np.asarray(TARGET_COLUMNS),
        lags=np.arange(correlations.shape[2]),
        seq_ix=np.asarray([record["seq_ix"] for record in records]),
    )
    metadata = {
        "data": str(data.resolve()), "seed": seed, "sequences": records,
        "definition": "Pearson corr(feature[t], target[t + lag])",
        "aggregation": "Arithmetic mean of absolute per-sequence correlations",
        "undefined": "Excluded from averages and rankings; valid_sequences reports count",
        "rows": "All overlapping rows including warm-up; no clipping or weighting",
        "lags": [0, correlations.shape[2] - 1],
        "array_axes": ["sequence", "target", "lag", "feature"],
        "array_values": "Signed per-sequence Pearson correlations",
        "ties": "Feature order within each lag; lag then feature order across lags",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_report(output, correlations)
    print(f"Outputs: {output.resolve()}")


def main():
    directory = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=directory / "datasets/train.parquet")
    parser.add_argument("--output", type=Path, default=directory / "analysis/feature_lags")
    parser.add_argument("--sequences", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-lag", type=int, default=512)
    parser.add_argument("--report-only", action="store_true",
                        help="Generate plots and HTML from the existing output NPZ")
    args = parser.parse_args()
    if args.report_only:
        with np.load(args.output / "sequence_correlations.npz") as saved:
            write_report(args.output, saved["correlations"])
        print(f"Report: {(args.output / 'report.html').resolve()}")
        return
    if args.sequences < 1:
        parser.error("--sequences must be positive")
    if not 0 <= args.max_lag < SEQUENCE_LENGTH - 1:
        parser.error(f"--max-lag must be between 0 and {SEQUENCE_LENGTH - 2}")
    correlations, records = sample_correlations(
        args.data, args.sequences, args.seed, np.arange(args.max_lag + 1),
    )
    save_outputs(args.output, args.data, args.seed, correlations, records)


if __name__ == "__main__":
    main()
