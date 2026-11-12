"""Average pairwise update overlap and absolute-change correlations by sequence.

Run from the starterpack directory:
    python -m scripts.analyze_feature_changes --sequences 5 --seed 42
Outputs labeled CSV matrices, contributing-sequence counts, and HTML heatmaps.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from models.cli.arguments import positive_int
from utils import FEATURE_COLUMNS, validate_sequence


def sequence_matrices(features):
    """Return overlap and Pearson correlation of absolute first differences.

    Differences include warm-up and never cross sequence boundaries. A change
    means exact inequality, without a tolerance. Each pair's correlation uses
    only steps where at least one feature changes. Fewer than two selected
    steps or zero variance gives NaN; no updates gives NaN overlap as well.
    """
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or len(features) < 2 or not np.isfinite(features).all():
        raise ValueError("Expected at least two rows of finite feature values")
    changes = np.abs(np.diff(features, axis=0))
    updated = (changes != 0).astype(np.float64)
    intersection = updated.T @ updated
    totals = updated.sum(axis=0)
    union = totals[:, None] + totals[None, :] - intersection
    overlap = np.divide(
        intersection, union, out=np.full_like(union, np.nan), where=union > 0
    )
    correlation = np.full_like(overlap, np.nan)
    for i in range(changes.shape[1]):
        for j in range(i, changes.shape[1]):
            selected = (changes[:, i] != 0) | (changes[:, j] != 0)
            if np.count_nonzero(selected) < 2:
                continue
            left = changes[selected, i]
            right = changes[selected, j]
            left -= left.mean()
            right -= right.mean()
            denominator = np.sqrt(np.sum(left**2) * np.sum(right**2))
            if denominator > 0:
                correlation[i, j] = correlation[j, i] = (
                    np.sum(left * right) / denominator
                )
    return overlap, np.clip(correlation, -1, 1)


def write_matrix(path, matrix):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["feature", *FEATURE_COLUMNS])
        for name, row in zip(FEATURE_COLUMNS, matrix):
            writer.writerow([name, *row])


def heatmap(matrix, counts, signed):
    size, margin = 12, 100
    extent = margin + size * len(FEATURE_COLUMNS) + 10
    parts = [
        f'<svg width="{extent}" height="{extent}" '
        f'viewBox="0 0 {extent} {extent}" role="img" '
        'aria-label="Pairwise feature matrix">'
    ]
    for i, name in enumerate(FEATURE_COLUMNS):
        position = margin + (i + 0.5) * size
        parts.append(f'<text x="95" y="{position + 3}" text-anchor="end">{name}</text>')
        parts.append(
            f'<text transform="translate({position},95) rotate(-90)" '
            f'text-anchor="start">{name}</text>'
        )
        for j, other in enumerate(FEATURE_COLUMNS):
            value = matrix[i, j]
            color = "#bdbdbd"
            if np.isfinite(value):
                base = (40, 110, 180) if value >= 0 or not signed else (190, 55, 45)
                color = (
                    "rgb("
                    + ",".join(str(round(255 + abs(value) * (v - 255))) for v in base)
                    + ")"
                )
            parts.append(
                f'<rect x="{margin + j * size}" y="{margin + i * size}" '
                f'width="{size}" height="{size}" fill="{color}">'
                f"<title>{name} / {other}: {value:.5f}; "
                f"{counts[i, j]} contributing sequences</title></rect>"
            )
    return "".join(parts) + "</svg>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument("--sequences", type=positive_int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("feature_changes"))
    args = parser.parse_args()
    shape = (2, len(FEATURE_COLUMNS), len(FEATURE_COLUMNS))
    sums = np.zeros(shape)
    counts = np.zeros(shape, dtype=np.int64)
    records = []
    with pq.ParquetFile(args.data) as parquet:
        columns = ["seq_ix", "step_in_seq", "need_prediction", *FEATURE_COLUMNS]
        missing = set(columns) - set(parquet.schema_arrow.names)
        if missing:
            parser.error(f"Missing columns: {sorted(missing)}")
        if not parquet.num_row_groups:
            parser.error("Parquet file has no row groups")
        groups = np.sort(
            np.random.default_rng(args.seed).choice(
                parquet.num_row_groups,
                min(args.sequences, parquet.num_row_groups),
                replace=False,
            )
        )
        for index, group in enumerate(groups, start=1):
            table = parquet.read_row_group(int(group), columns=columns)
            seq, _ = validate_sequence(table)
            features = np.column_stack(
                [table[name].to_numpy() for name in FEATURE_COLUMNS]
            )
            matrices = np.array(sequence_matrices(features))
            valid = np.isfinite(matrices)
            sums += np.where(valid, matrices, 0)
            counts += valid
            records.append({"row_group": int(group), "seq_ix": seq})
            print(f"Processed sequence {index}/{len(groups)}", flush=True)
    averages = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    args.output.mkdir(parents=True, exist_ok=True)
    sections = []
    for index, name in enumerate(["update_overlap", "absolute_change_correlation"]):
        write_matrix(args.output / f"{name}.csv", averages[index])
        write_matrix(args.output / f"{name}_counts.csv", counts[index])
        legend = (
            '<div class="legend"><div class="scale signed"></div>'
            '<div class="labels"><span>−1: negative</span><span>0</span>'
            "<span>+1: positive</span></div></div>"
            if index
            else '<div class="legend"><div class="scale unsigned"></div>'
            '<div class="labels"><span>0: no overlap</span>'
            "<span>1: complete overlap</span></div></div>"
        )
        sections.append(
            f'<h2>{name.replace("_", " ").title()}</h2>'
            f'<p><a href="{name}.csv">Matrix CSV</a> · '
            f'<a href="{name}_counts.csv">Sequence counts CSV</a></p>'
            + legend
            + "<p>Gray cells: undefined. Hover for exact values.</p>"
            + '<div class="matrix">'
            + heatmap(averages[index], counts[index], signed=bool(index))
            + "</div>"
        )
    metadata = {
        "data": str(args.data.resolve()),
        "seed": args.seed,
        "sequences": records,
        "features": FEATURE_COLUMNS,
        "includes_warmup": True,
        "update_definition": "exact nonzero first difference within a sequence",
        "overlap": "both update / either updates; NaN when neither ever updates",
        "correlation": "Pearson of absolute first differences on steps where either feature changes",
        "aggregation": "arithmetic mean across sequences, excluding undefined entries per pair",
    }
    (args.output / "sample_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "report.html").write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Feature changes</title><style>body{font:16px system-ui;margin:2rem;"
        "color:#243342}text{font-size:9px}.legend{max-width:420px;margin:1rem 0}"
        ".scale{height:20px;border:1px solid #bbb}"
        ".signed{background:linear-gradient(to right,rgb(190,55,45),white,rgb(40,110,180))}"
        ".unsigned{background:linear-gradient(to right,white,rgb(40,110,180))}"
        ".labels{display:flex;justify-content:space-between;font-size:13px}"
        ".matrix{overflow:auto;max-height:85vh;"
        "border:1px solid #ddd}</style></head><body><h1>Feature changes</h1>"
        f"<p>{len(records)} random complete sequences; seed {args.seed}. Source: "
        f"{html.escape(str(args.data.resolve()))}.</p>"
        "<p>Each sequence has equal weight. Warm-up is included; differences never cross "
        "sequence boundaries. Updates use exact inequality. Overlap = both update / either "
        "updates. Correlation = Pearson correlation of absolute changes on steps where "
        "at least one feature in the pair changes. Steps where only one changes are retained. "
        "Fewer than two selected steps or zero variance makes correlation undefined.</p>"
        "<p>Undefined entries are excluded separately for each pair. Hover over cells for "
        "values and contributing-sequence counts. Gray = undefined; white = 0; blue = +1; "
        "red = −1 (correlation only). Both matrices are symmetric; the diagonal compares "
        "each feature with itself.</p>" + "".join(sections) + "</body></html>",
        encoding="utf-8",
    )
    print(f"Open {(args.output / 'report.html').resolve()}")


if __name__ == "__main__":
    main()
