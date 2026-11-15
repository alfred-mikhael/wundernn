"""Sequence selection and double-buffered Parquet loading for model training."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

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


def allocate_batch_buffers(batch_size, *, pin_memory=False):
    """Allocate final CPU storage once; NumPy views can fill it without copying."""
    shape = (batch_size, SEQUENCE_LENGTH)
    return tuple(
        torch.empty(size, dtype=dtype, device="cpu", pin_memory=pin_memory)
        for size, dtype in (
            ((*shape, len(FEATURE_COLUMNS)), torch.float32),
            ((*shape, len(TARGET_COLUMNS)), torch.float32),
            (shape, torch.bool),
        )
    )


def load_batch(parquet, groups, validation, buffers=None, *, use_threads=True):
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
        buffers = tuple(tensor.numpy() for tensor in allocate_batch_buffers(len(groups)))
    features, targets, masks = (array[: len(groups)] for array in buffers)
    for index, group in enumerate(groups):
        table = parquet.read_row_group(int(group), columns=columns, use_threads=use_threads)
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


@contextmanager
def parquet_read_threads(count):
    """Temporarily size Arrow's process-wide column-read pool for this loader."""
    previous = pa.cpu_count()
    if count:
        pa.set_cpu_count(count)
    try:
        yield
    finally:
        if count:
            pa.set_cpu_count(previous)


def buffered_batches(parquet, groups, batch_size, validation, *, use_threads, pin_memory):
    """Prefetch one batch into the other buffer; reuse only after consumption."""
    buffers = [
        allocate_batch_buffers(min(batch_size, len(groups) - offset), pin_memory=pin_memory)
        for offset in (0, batch_size) if offset < len(groups)
    ]
    arrays = [tuple(tensor.numpy() for tensor in batch) for batch in buffers]
    copy_stream = torch.cuda.current_stream() if pin_memory else None
    with ThreadPoolExecutor(max_workers=1) as loader:
        future = loader.submit(load_batch, parquet, groups[:batch_size], validation,
                               arrays[0], use_threads=use_threads)
        for index, offset in enumerate(range(0, len(groups), batch_size)):
            future.result()
            slot = index % 2
            next_offset = offset + batch_size
            if next_offset < len(groups):
                future = loader.submit(
                    load_batch, parquet, groups[next_offset:next_offset + batch_size],
                    validation, arrays[1 - slot], use_threads=use_threads,
                )
            count = min(batch_size, len(groups) - offset)
            try:
                yield tuple(tensor[:count] for tensor in buffers[slot])
            finally:
                # Non-blocking copies must finish before the loader overwrites the source.
                if copy_stream is not None:
                    copy_stream.synchronize()


def create_data_loader(source, groups, batch_size, validation, *,
                       num_workers=0, pin_memory=False):
    """Yield borrowed tensor views, valid until advancing or closing the iterator.

    One background thread fills at most two buffers. num_workers controls Arrow
    column-read threads, with zero disabling Arrow threading. Pinned transfers
    must use the CUDA stream current when iteration starts.
    """
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Batch size must be positive and thread count nonnegative")
    if not len(groups):
        return
    reader = pq.ParquetFile(source) if isinstance(source, (str, Path)) else nullcontext(source)
    with reader as parquet, parquet_read_threads(num_workers):
        yield from buffered_batches(parquet, groups, batch_size, validation,
                                    use_threads=num_workers > 0, pin_memory=pin_memory)


def prefetch_batches(parquet, groups, batch_size, validation):
    """Yield borrowed NumPy views for existing analysis consumers."""
    with closing(create_data_loader(parquet, groups, batch_size, validation)) as batches:
        for batch in batches:
            yield tuple(tensor.numpy() for tensor in batch)
