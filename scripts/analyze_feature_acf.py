"""Average feature autocorrelations over 64 random training sequences.

Run from the starterpack directory: python -m scripts.analyze_feature_acf
ACF is Pearson corr(x[t], x[t + lag]) over each lag's overlapping rows,
including warm-up. Signed per-sequence correlations are averaged equally.
Undefined correlations are excluded, with contributing counts reported.
"""

import argparse
import base64
import csv
import html
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from sequence_exploration.cross_correlation import lag_moments, pearson_from_moments
import matplotlib.pyplot as plt
from utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, validate_sequence


def sequence_acf(features, lags):
    """Calculate overlapping-pair Pearson ACF with shape (lag, feature)."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or len(features) < 2:
        raise ValueError("Expected a feature matrix with at least two rows")
    if not np.isfinite(features).all():
        raise ValueError("Features must be finite")
    result = np.empty((len(lags), features.shape[1]))
    for feature, values in enumerate(features.T):
        centered = values - values.mean()
        result[:, feature] = pearson_from_moments(lag_moments(centered, centered, lags))
    return result


def sample_acf(data, sequences, seed, lags):
    """Sample complete sequences without replacement and keep their signed ACFs."""
    columns = ["seq_ix", "step_in_seq", "need_prediction", *FEATURE_COLUMNS]
    results, records = [], []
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
        for index, group in enumerate(groups, 1):
            table = parquet.read_row_group(int(group), columns=columns)
            sequence, _ = validate_sequence(table)
            features = np.column_stack([table[name].to_numpy() for name in FEATURE_COLUMNS])
            results.append(sequence_acf(features, lags))
            records.append({"row_group": int(group), "seq_ix": sequence})
            print(f"Processed sequence {index}/{sequences}", flush=True)
    return np.stack(results), records


def average_acf(correlations):
    """Return equal-weight signed means and counts, excluding undefined entries."""
    valid = np.isfinite(correlations)
    counts = valid.sum(axis=0)
    values = np.where(valid, correlations, 0)
    average = np.divide(values.sum(axis=0), counts, out=np.full(counts.shape, np.nan),
                        where=counts > 0)
    return average, counts


def save_figure(output, stem, figure):
    """Save a PNG and return an embedded image for an offline HTML report."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150)
    plt.close(figure)
    (output / f"{stem}.png").write_bytes(buffer.getvalue())
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return (f'<a href="{stem}.png">Download PNG</a>'
            f'<img alt="{stem}" src="data:image/png;base64,{encoded}">')


def plot_acf_group(lags, correlations, average, counts, indices, names, title):
    """Plot each feature's mean and middle 80% of sequence ACF values."""
    rows = (len(indices) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(16, rows * 2.7),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    for axis, feature in zip(axes.flat, indices):
        valid_lags = counts[:, feature] > 0
        bounds = np.full((2, len(lags)), np.nan)
        if valid_lags.any():
            bounds[:, valid_lags] = np.nanpercentile(
                correlations[:, valid_lags, feature], [10, 90], axis=0,
            )
        axis.fill_between(lags, *bounds, color="#287c9c", alpha=0.18)
        axis.plot(lags, average[:, feature], color="#176582", linewidth=1.4)
        axis.axhline(0, color="gray", linewidth=0.6)
        axis.set(title=str(names[feature]), ylim=(-1.05, 1.05))
        axis.grid(alpha=0.15)
    for axis in list(axes.flat)[len(indices):]:
        axis.set_visible(False)
    fig.supxlabel("Lag (steps)")
    fig.supylabel("Signed ACF")
    fig.suptitle(f"{title} · mean and 10th–90th sequence percentiles", fontsize=15)
    return fig


def acf_summary_table(lags, average, counts, names):
    """Show exact ACF values at representative lags for every feature."""
    selected = sorted(set([0, len(lags) - 1] + [
        int(np.flatnonzero(lags == lag)[0]) for lag in (1, 4, 8, 32, 128)
        if np.any(lags == lag)
    ]))
    rows = []
    for feature, name in enumerate(names):
        cells = ''.join(
            f'<td title="{counts[index, feature]} contributing sequences">'
            + (f'{average[index, feature]:.4f}' if np.isfinite(average[index, feature]) else 'undefined')
            + '</td>' for index in selected
        )
        rows.append(f'<tr><th>{html.escape(str(name))}</th>{cells}</tr>')
    return ('<table><thead><tr><th>Feature</th>'
            + ''.join(f'<th>Lag {lags[index]}</th>' for index in selected)
            + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>')


def write_acf_report(output, lags, correlations, names):
    """Generate an overview, grouped feature plots, and standalone HTML."""
    average, counts = average_acf(correlations)
    fig, axis = plt.subplots(figsize=(15, 22), layout="constrained")
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#bdbdbd")
    image = axis.imshow(average.T, aspect="auto", interpolation="nearest", cmap=cmap,
                        vmin=-1, vmax=1, extent=(lags[0] - .5, lags[-1] + .5, len(names) - .5, -.5))
    axis.set(yticks=np.arange(len(names)), yticklabels=names,
             xlabel="Lag (steps)", title=f"Mean signed feature ACF · {len(correlations)} sequences")
    axis.tick_params(axis="y", labelsize=8)
    fig.colorbar(image, ax=axis, label="Mean signed ACF", shrink=.6)
    overview = save_figure(output, "acf_heatmap", fig)
    groups = {}
    for index, name in enumerate(names):
        group = str(name).rstrip("0123456789")
        groups.setdefault(group, []).append(index)
    sections = []
    for group, indices in groups.items():
        figure = plot_acf_group(lags, correlations, average, counts, indices, names, group)
        sections.append(f'<section id="{group}"><h2>{group}</h2>'
                        + save_figure(output, f"acf_{group}", figure) + '</section>')
    navigation = ' · '.join(f'<a href="#{group}">{group}</a>' for group in groups)
    document = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<title>Feature autocorrelations</title><style>'
                'body{font:16px system-ui;max-width:1500px;margin:32px auto;padding:0 20px;background:#f5f7fa;color:#203047}'
                'section{background:white;padding:24px;margin:24px 0;border-radius:12px}'
                'img{width:100%;height:auto}td,th{text-align:right;padding:8px;border-bottom:1px solid #dde3eb}'
                'table{border-collapse:collapse;width:100%}tbody tr:hover{background:#eaf4fa}a{color:#176582}'
                '</style><h1>Feature autocorrelations</h1>'
                f'<p>{len(names)} features · {len(correlations)} training sequences · lags {lags[0]}–{lags[-1]}.</p>'
                '<p>Equal-weight mean of signed Pearson corr(x[t], x[t + lag]), using each lag’s '
                'overlapping rows, including warm-up. Undefined correlations are excluded. '
                'Shading shows the 10th–90th percentiles across sequences, not a confidence interval. '
                'All curve panels use the same signed scale. Gray heatmap cells are undefined.</p>'
                '<p><a href="acf.csv">ACF CSV</a> · <a href="acf_metadata.json">Sampling metadata</a></p>'
                '<nav>' + navigation + '</nav><section><h2>Overview</h2>' + overview + '</section>'
                + ''.join(sections) + '<section><h2>Selected lag values</h2>'
                '<p>Hover values for contributing sequence counts.</p><div style="overflow:auto">'
                + acf_summary_table(lags, average, counts, names) + '</div></section></html>')
    (output / "acf_report.html").write_text(document, encoding="utf-8")


def save_acf(output, data, seed, lags, correlations, records):
    """Write averages, contributing counts, original sequence ACFs, and metadata."""
    output.mkdir(parents=True, exist_ok=True)
    average, counts = average_acf(correlations)
    with (output / "acf.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["feature", "lag", "mean_signed_acf", "valid_sequences"])
        for feature, name in enumerate(FEATURE_COLUMNS):
            for index, lag in enumerate(lags):
                writer.writerow([name, int(lag), average[index, feature], counts[index, feature]])
    np.savez_compressed(
        output / "acf_sequences.npz", correlations=correlations, lags=lags,
        features=np.asarray(FEATURE_COLUMNS),
        seq_ix=np.asarray([record["seq_ix"] for record in records]),
    )
    metadata = {
        "data": str(data.resolve()), "seed": seed, "sequences": records,
        "features": FEATURE_COLUMNS, "lags": [int(lags[0]), int(lags[-1])],
        "definition": "Pearson corr(feature[t], feature[t + lag]) within each sequence",
        "normalization": "Means and variances calculated over overlapping pairs at each lag",
        "aggregation": "Arithmetic mean of signed per-sequence ACF, with equal sequence weights",
        "undefined": "Zero-variance correlations excluded; valid_sequences reports count",
        "rows": "All overlapping rows including warm-up; no clipping or weighting",
        "array_axes": ["sequence", "lag", "feature"],
        "array_values": "Signed per-sequence ACF",
    }
    (output / "acf_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_acf_report(output, lags, correlations, FEATURE_COLUMNS)
    print(f"Outputs: {output.resolve()}")


def main():
    directory = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=directory / "datasets/train.parquet")
    parser.add_argument("--output", type=Path, default=directory / "feature_exploration")
    parser.add_argument("--sequences", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-lag", type=int, default=512)
    parser.add_argument("--report-only", action="store_true",
                        help="Generate plots and HTML from saved acf_sequences.npz")
    args = parser.parse_args()
    if args.report_only:
        with np.load(args.output / "acf_sequences.npz") as saved:
            write_acf_report(args.output, saved["lags"], saved["correlations"], saved["features"])
        print(f"Report: {(args.output / 'acf_report.html').resolve()}")
        return
    if args.sequences < 1:
        parser.error("--sequences must be positive")
    if not 0 <= args.max_lag < SEQUENCE_LENGTH - 1:
        parser.error(f"--max-lag must be between 0 and {SEQUENCE_LENGTH - 2}")
    lags = np.arange(args.max_lag + 1)
    correlations, records = sample_acf(args.data, args.sequences, args.seed, lags)
    save_acf(args.output, args.data, args.seed, lags, correlations, records)


if __name__ == "__main__":
    main()
