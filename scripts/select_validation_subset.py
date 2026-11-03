"""Create a reproducible validation subset containing complete sequences."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq


DEFAULT_INPUT = Path("datasets/valid.parquet")
DEFAULT_OUTPUT = Path("datasets/valid_64.parquet")


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def select_sequences(
    input_path: Path,
    output_path: Path,
    count: int,
    seed: int,
    overwrite: bool,
) -> None:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must be different")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Pass --overwrite to replace it."
        )

    source = pq.ParquetFile(input_path)
    if count > source.num_row_groups:
        raise ValueError(
            f"requested {count} sequences, but the dataset has only "
            f"{source.num_row_groups} row groups"
        )

    # Each validation row group is one complete sequence. Sorting the sampled
    # indices retains their original dataset order in the output file.
    selected_groups = sorted(
        random.Random(seed).sample(range(source.num_row_groups), count)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")

    sequence_ids = []
    writer = None
    try:
        for position, group_index in enumerate(selected_groups, start=1):
            table = source.read_row_group(group_index, use_threads=True)
            unique_ids = table.column("seq_ix").unique().to_pylist()
            if len(unique_ids) != 1:
                raise ValueError(
                    f"row group {group_index} contains {len(unique_ids)} sequence IDs"
                )
            sequence_ids.append(int(unique_ids[0]))
            if writer is None:
                writer = pq.ParquetWriter(
                    temporary_path,
                    table.schema,
                    compression="zstd",
                )
            writer.write_table(table, row_group_size=table.num_rows)
            print(
                f"Wrote sequence {position}/{count} "
                f"(seq_ix={sequence_ids[-1]}, source row group={group_index})",
                flush=True,
            )
    except BaseException:
        if writer is not None:
            writer.close()
        temporary_path.unlink(missing_ok=True)
        raise
    else:
        if writer is not None:
            writer.close()
        temporary_path.replace(output_path)

    manifest_path = output_path.with_suffix(".json")
    manifest_path.write_text(
        json.dumps(
            {
                "source": str(input_path),
                "output": str(output_path),
                "seed": seed,
                "sequence_count": count,
                "source_row_groups": selected_groups,
                "sequence_ids": sequence_ids,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Created {output_path}")
    print(f"Selection manifest: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--count",
        type=positive_int,
        default=64,
        help="number of complete sequences to select (default: 64)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random sampling seed (default: 42)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output file",
    )
    args = parser.parse_args()
    select_sequences(args.input, args.output, args.count, args.seed, args.overwrite)


if __name__ == "__main__":
    main()
