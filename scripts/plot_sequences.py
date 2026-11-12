"""Plot complete random sequences as standalone HTML, without plotting dependencies.

Run from the starterpack directory:
    python -m scripts.plot_sequences --data datasets/train.parquet --sequences 3
    python -m scripts.plot_sequences --features i0_p0 i0_v0 i0_dp0 a0
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from models.cli.arguments import positive_int
from utils import FEATURE_COLUMNS, TARGET_COLUMNS, WARMUP, validate_sequence


def trace_svg(values, bins):
    """Keep endpoints and chronological extrema in each bucket, including spikes."""
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        return "<p>Cannot plot: column contains nonfinite values.</p>"
    low, high = float(values.min()), float(values.max())
    span = high - low
    indices = {0, len(values) - 1}
    for bucket in np.array_split(np.arange(len(values)), min(bins, len(values))):
        indices.add(int(bucket[np.argmin(values[bucket])]))
        indices.add(int(bucket[np.argmax(values[bucket])]))
    selected = np.array(sorted(indices))
    x = 85 + 900 * selected / (len(values) - 1)
    y = 20 + 140 * (high - values[selected]) / span if span else np.full(len(x), 90)
    points = " ".join(f"{px:.2f},{py:.2f}" for px, py in zip(x, y))
    warmup_width = 900 * WARMUP / (len(values) - 1)
    return (
        '<svg viewBox="0 0 1010 195" role="img" aria-label="Value versus step in sequence">'
        f'<rect x="85" y="20" width="{warmup_width:.2f}" height="140" fill="#fff0c2"/>'
        '<path d="M85 20 V160 H985" fill="none" stroke="#bcc7d2"/>'
        f'<polyline points="{points}" fill="none" stroke="#287caa" stroke-width="1"/>'
        f'<text x="78" y="27" text-anchor="end">{high:.5g}</text>'
        f'<text x="78" y="160" text-anchor="end">{low:.5g}</text>'
        '<text x="85" y="180">0</text>'
        f'<text x="985" y="180" text-anchor="end">{len(values) - 1}</text>'
        '<text x="535" y="190" text-anchor="middle">step_in_seq</text></svg>'
    )


def write_html(path, title, body):
    path.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>"
        "body{font:16px system-ui;max-width:1200px;margin:2rem auto;padding:0 1rem;"
        "color:#243342;background:#f5f7fa}section{background:white;padding:1rem;"
        "margin:1rem 0;border:1px solid #dce3ea;border-radius:8px}"
        "svg{width:100%;font-size:12px}h2{font-size:18px}a{color:#17618b}"
        "</style></head><body>"
        f"<h1>{html.escape(title)}</h1>{body}</body></html>",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument("--sequences", type=positive_int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--features",
        nargs="+",
        choices=FEATURE_COLUMNS,
        default=FEATURE_COLUMNS,
        help="columns to plot; default: all 112",
    )
    parser.add_argument(
        "--bins",
        type=positive_int,
        default=600,
        help="time buckets per trace; extrema retained (default: 600)",
    )
    parser.add_argument("--output", type=Path, default=Path("sequence_exploration"))
    args = parser.parse_args()
    features = list(dict.fromkeys(args.features))
    with pq.ParquetFile(args.data) as parquet:
        columns = ["seq_ix", "step_in_seq", "need_prediction", *features]
        missing = set(columns) - set(parquet.schema_arrow.names)
        if missing:
            parser.error(f"Missing columns: {sorted(missing)}")
        if not parquet.num_row_groups:
            parser.error("Parquet file has no row groups")
        targets = [
            name for name in TARGET_COLUMNS if name in parquet.schema_arrow.names
        ]
        groups = np.sort(
            np.random.default_rng(args.seed).choice(
                parquet.num_row_groups,
                min(args.sequences, parquet.num_row_groups),
                replace=False,
            )
        )
        args.output.mkdir(parents=True, exist_ok=True)
        records, links = [], []
        for group in groups:
            table = parquet.read_row_group(int(group), columns=columns + targets)
            seq, _ = validate_sequence(table)
            filename = f"sequence_group_{group}.html"
            title = f"Sequence {seq} (row group {group})"
            body = (
                '<p><a href="index.html">All selected sequences</a></p>'
                "<p>Complete sequence; yellow marks warm-up. Each plot has its own y-axis. "
                "Local minima and maxima are retained in chronological order within time "
                "buckets; connecting lines summarize the intervening observations. "
                "Targets are shown only for offline analysis.</p>"
            )
            for name in targets + features:
                values = table[name].to_numpy()
                body += (
                    f"<section><h2>{html.escape(name)}</h2>"
                    + trace_svg(values, args.bins)
                    + "</section>"
                )
            write_html(args.output / filename, title, body)
            links.append(f'<li><a href="{filename}">{html.escape(title)}</a></li>')
            records.append({"row_group": int(group), "seq_ix": seq, "file": filename})
            print(f"Wrote {args.output / filename}", flush=True)
    metadata = {
        "data": str(args.data.resolve()),
        "seed": args.seed,
        "features": features,
        "targets": targets,
        "bins": args.bins,
        "sequences": records,
    }
    (args.output / "sample_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    write_html(
        args.output / "index.html",
        "Sequence feature traces",
        f"<p>Source: {html.escape(str(args.data.resolve()))}; seed: {args.seed}. "
        "Sequences are sampled uniformly without replacement. "
        "Sequence IDs do not represent chronological order.</p><ul>"
        + "".join(links)
        + "</ul>",
    )
    print(f"Open {(args.output / 'index.html').resolve()}")


if __name__ == "__main__":
    main()
