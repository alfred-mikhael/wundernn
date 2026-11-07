"""Sequence selection and buffered Parquet loading for model training."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, TARGET_COLUMNS, validate_sequence


def select_groups(parquet, count, rng):
    """Select a sorted random sample of row groups, or all available sequences."""
    total = parquet.num_row_groups
    if not total:
        raise ValueError("Dataset has no sequences")
    if count is not None and count > total:
        raise ValueError(f"Requested {count} sequences, but dataset contains {total}")
    return np.sort(rng.choice(total, count or total, replace=False)).tolist()


def resolve_groups(parquet, count, rng, groups=None) -> list[int]:
    """Select sequences or validate an explicit, ordered collection of indices."""
    if groups is not None and count is not None:
        raise ValueError("Use explicit groups or sequence counts, not both")
    selected = select_groups(parquet, count, rng) if groups is None else list(groups)
    if (
        not selected
        or any(
            not isinstance(group, (int, np.integer))
            or not 0 <= group < parquet.num_row_groups
            for group in selected
        )
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("Groups must be nonempty, unique, valid row-group indices")
    return list(map(int, selected))


def load_batch(parquet, groups, validation, buffers=None):
    """Load whole sequences and their eligible-row masks into reusable arrays."""
    columns = [
        "seq_ix",
        "step_in_seq",
        "need_prediction",
        *FEATURE_COLUMNS,
        *TARGET_COLUMNS,
    ]
    if validation:
        columns.append("is_scored")
    if not len(groups):
        raise ValueError("Cannot load an empty batch")
    if buffers is None:
        shape = (len(groups), SEQUENCE_LENGTH)
        buffers = (
            np.empty((*shape, len(FEATURE_COLUMNS)), dtype=np.float32),
            np.empty((*shape, len(TARGET_COLUMNS)), dtype=np.float32),
            np.empty(shape, dtype=bool),
        )
    features, targets, masks = (array[: len(groups)] for array in buffers)
    for index, group in enumerate(groups):
        table = parquet.read_row_group(int(group), columns=columns)
        _, need = validate_sequence(table)
        x, y = features[index], targets[index]
        for column, name in enumerate(FEATURE_COLUMNS):
            x[:, column] = table[name].to_numpy()
        for column, name in enumerate(TARGET_COLUMNS):
            y[:, column] = table[name].to_numpy()
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Nonfinite data in row group {group}")
        masks[index] = (
            need & table["is_scored"].to_numpy().astype(bool) if validation else need
        )
    return features, targets, masks


def prefetch_batches(parquet, groups, batch_size, validation):
    """Alternate two buffers; a yielded batch is valid until the next iteration."""
    if not len(groups):
        return
    buffers = [None, None]
    with ThreadPoolExecutor(max_workers=1) as loader:
        future = loader.submit(load_batch, parquet, groups[:batch_size], validation)
        slot = 0
        for offset in range(0, len(groups), batch_size):
            batch = future.result()
            buffers[slot] = batch
            next_offset = offset + batch_size
            if next_offset < len(groups):
                future = loader.submit(
                    load_batch,
                    parquet,
                    groups[next_offset : next_offset + batch_size],
                    validation,
                    buffers[1 - slot],
                )
            yield batch
            slot = 1 - slot
