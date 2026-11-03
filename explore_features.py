"""Explore sampled feature distributions without loading the entire dataset.

Run: python explore_features.py --data datasets/train.parquet
Writes feature_stats.csv, sample_metadata.json and a standalone report.html.
Statistics include eligible warm-up rows and describe the sample only.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from utils import FEATURE_COLUMNS


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def sample_features(path, sequences, rows_per_sequence, seed):
    """Read one row group at a time and retain a reproducible bounded sample."""
    rng = np.random.default_rng(seed)
    with pq.ParquetFile(path) as parquet:
        missing = set(FEATURE_COLUMNS) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing feature columns: {sorted(missing)}")
        if not parquet.num_row_groups:
            raise ValueError("Parquet file has no row groups")
        groups = np.sort(rng.choice(
            parquet.num_row_groups,
            size=min(sequences, parquet.num_row_groups), replace=False,
        ))
        samples = []
        for index, group in enumerate(groups, start=1):
            table = parquet.read_row_group(int(group), columns=FEATURE_COLUMNS)
            selected = np.sort(rng.choice(
                table.num_rows, size=min(rows_per_sequence, table.num_rows),
                replace=False,
            ))
            samples.append(np.column_stack([
                table[name].to_numpy(zero_copy_only=False)[selected]
                for name in FEATURE_COLUMNS
            ]).astype(np.float32))
            print(f"Sampled row group {index}/{len(groups)}", flush=True)
        metadata = {
            "data": str(path.resolve()), "seed": seed,
            "total_rows": parquet.metadata.num_rows,
            "total_row_groups": parquet.num_row_groups,
            "sampled_row_groups": groups.tolist(),
            "max_rows_per_group": rows_per_sequence,
            "includes_warmup": True,
        }
    sample = np.concatenate(samples, axis=0)
    if not len(sample):
        raise ValueError("Selected row groups contain no rows")
    metadata["sampled_rows"] = len(sample)
    return sample, metadata


def summarize(name, values):
    finite = values[np.isfinite(values)].astype(np.float64)
    result = {
        "feature": name, "sample_count": len(values),
        "finite_count": len(finite),
        "nan_count": int(np.isnan(values).sum()),
        "positive_inf_count": int(np.isposinf(values).sum()),
        "negative_inf_count": int(np.isneginf(values).sum()),
    }
    fields = [
        "mean", "std", "min", "p001", "p01", "p25", "median", "p75",
        "p99", "p999", "max", "iqr", "zero_fraction", "negative_fraction",
        "skewness", "outside_3std_fraction",
    ]
    result.update(dict.fromkeys(fields))
    if not len(finite):
        return result
    quantiles = np.quantile(finite, [0, .001, .01, .25, .5, .75, .99, .999, 1])
    result.update(zip(
        ["min", "p001", "p01", "p25", "median", "p75", "p99", "p999", "max"],
        map(float, quantiles),
    ))
    mean, std = float(finite.mean()), float(finite.std())
    result.update({
        "mean": mean, "std": std,
        "iqr": result["p75"] - result["p25"],
        "zero_fraction": float(np.mean(finite == 0)),
        "negative_fraction": float(np.mean(finite < 0)),
        "skewness": float(np.mean(((finite - mean) / std) ** 3)) if std else None,
        "outside_3std_fraction": float(np.mean(np.abs(finite - mean) > 3 * std)),
    })
    return result


def histogram_svg(values, low, high):
    """Plot finite observations in the interval without clipping tails into bins."""
    finite = values[np.isfinite(values)].astype(np.float64)
    if not len(finite):
        return "<p>No finite values.</p>"
    if low == high:
        omitted = int(np.sum(finite != low))
        return (f"<p>Constant displayed range: {low:.6g}</p>"
                f"<small>Outside displayed range: {omitted:,}.</small>")
    counts, _ = np.histogram(finite, bins=48, range=(low, high))
    peak = max(int(counts.max()), 1)
    bars = []
    for index, count in enumerate(counts):
        height = 100 * int(count) / peak
        bars.append(
            f'<rect x="{index * 10}" y="{110 - height:.2f}" '
            f'width="9" height="{height:.2f}" fill="#287caa"/>'
        )
    omitted = int(((finite < low) | (finite > high)).sum())
    return (
        '<svg viewBox="0 0 480 135" role="img" aria-label="Feature histogram">'
        + "".join(bars)
        + f'<text x="0" y="130">{low:.5g}</text>'
        + f'<text x="480" y="130" text-anchor="end">{high:.5g}</text></svg>'
        + f"<small>Peak bin: {peak:,} rows; outside displayed range: {omitted:,}.</small>"
    )


def write_report(output, sample, metadata):
    output.mkdir(parents=True, exist_ok=True)
    summaries = [summarize(name, sample[:, index])
                 for index, name in enumerate(FEATURE_COLUMNS)]
    with (output / "feature_stats.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (output / "sample_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    cards = []
    for index, stats in enumerate(summaries):
        table = "".join(
            f"<tr><th>{html.escape(key)}</th><td>"
            + (f"{value:.6g}" if isinstance(value, float) else html.escape(str(value)))
            + "</td></tr>"
            for key, value in stats.items() if key != "feature"
        )
        plots = "<p>No finite values.</p>"
        if stats["finite_count"]:
            plots = "<h3>Full sampled range</h3>" + histogram_svg(
                sample[:, index], stats["min"], stats["max"])
            plots += "<h3>1st–99th percentile range</h3>" + histogram_svg(
                sample[:, index], stats["p01"], stats["p99"])
        cards.append(
            f'<section><h2>{html.escape(stats["feature"])}</h2>{plots}'
            f"<details><summary>Statistics</summary><table>{table}</table></details></section>"
        )
    document = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Feature distributions</title><style>
body{font:16px system-ui;margin:2rem;color:#243342;background:#f5f7fa}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:1rem}
section{background:white;padding:1rem;border:1px solid #dce3ea;border-radius:8px}
svg{width:100%;font-size:12px}h3,small{font-size:13px}th{text-align:left}
td{text-align:right}table{width:100%;font-size:13px}summary{cursor:pointer;margin-top:1rem}
</style></head><body><h1>Feature distributions</h1>"""
    document += (
        f"<p>Source: {html.escape(metadata['data'])}<br>"
        f"{metadata['sampled_rows']:,} sampled rows from "
        f"{len(metadata['sampled_row_groups']):,} randomly selected row groups; "
        f"seed {metadata['seed']}. Warm-up rows are eligible.</p>"
        "<p>Statistics and extremes describe this sample, not the entire dataset. "
        "Nonfinite values are counted separately and excluded from statistics and plots. "
        "Fractions use finite rows as their denominator; standard deviation is population std. "
        "Each histogram has its own count scale. Central plots omit tails rather than clip them.</p>"
        "<main>" + "".join(cards) + "</main></body></html>"
    )
    (output / "report.html").write_text(document, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument("--sequences", type=positive_int, default=64,
                        help="maximum row groups to sample (default: 64)")
    parser.add_argument("--rows-per-sequence", type=positive_int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("feature_exploration"))
    args = parser.parse_args()
    sample, metadata = sample_features(
        args.data, args.sequences, args.rows_per_sequence, args.seed)
    write_report(args.output, sample, metadata)
    print(f"Report: {(args.output / 'report.html').resolve()}")
    print(f"Statistics: {(args.output / 'feature_stats.csv').resolve()}")


if __name__ == "__main__":
    main()
