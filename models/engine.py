"""Reusable chunk, batch, and epoch execution for causal sequence models."""

import math
import time
from contextlib import closing

import numpy as np
import torch
from tqdm import tqdm

from models.data import create_data_loader
from models.loss import raw_mse
from utils import SEQUENCE_LENGTH, TARGET_COLUMNS, WARMUP, GlobalAccumulator


def accumulate_validation_scores(accumulators, targets, predictions, masks):
    """Score the selected rows, their eligible complement, and their union."""
    eligible = np.arange(SEQUENCE_LENGTH) >= WARMUP
    for labels, output, selected in zip(targets, predictions, masks):
        accumulators["scored"].add(labels, output, selected)
        accumulators["unscored"].add(labels, output, eligible & ~selected)
        accumulators["all"].add(labels, output, eligible)


class TrainingTimeLimitReached(Exception):
    """Stop at a chunk boundary without reporting an incomplete epoch."""


def check_deadline(deadline):
    """Use monotonic wall time so clock corrections cannot affect the budget."""
    if deadline is not None and time.monotonic() >= deadline:
        raise TrainingTimeLimitReached
    return time.monotonic()


def run_chunk(model, features, targets, mask, hidden, *, device, optimizer, loss_fn):
    """Advance state on every row and optimize only selected predictions."""
    inputs = torch.as_tensor(features).to(device, non_blocking=True)
    labels = torch.as_tensor(targets).to(device, non_blocking=True)
    indices = np.flatnonzero(mask.reshape(-1))
    selected = torch.from_numpy(indices)
    if torch.device(device).type == "cuda":
        selected = selected.pin_memory()
    selected = selected.to(device, non_blocking=True)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    output, hidden = model(inputs, hidden)
    if not torch.isfinite(output).all():
        raise FloatingPointError("Model produced nonfinite predictions")
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    if indices.size:
        selected_output = output.reshape(-1, len(TARGET_COLUMNS)).index_select(
            0, selected
        )
        selected_labels = labels.reshape(-1, len(TARGET_COLUMNS)).index_select(
            0, selected
        )
        loss = loss_fn(selected_output, selected_labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        errors = (selected_output.detach() - selected_labels).square()
        totals[0] = errors.double().sum()
        totals[1] = loss.detach().double() * errors.numel()
        if optimizer is not None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
    if optimizer is not None and hidden is not None:
        hidden = hidden.detach()
    return output.detach(), hidden, totals, indices.size * len(TARGET_COLUMNS)


def run_batch(
    model,
    features,
    targets,
    masks,
    *,
    chunk_size,
    device,
    optimizer,
    loss_fn,
    progress,
    deadline=None,
):
    """Process complete independent sequences with truncated backpropagation."""
    hidden, elements = None, 0
    predictions = np.empty_like(targets) if optimizer is None else None
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for start in range(0, features.shape[1], chunk_size):
        check_deadline(deadline)
        end = min(start + chunk_size, features.shape[1])
        output, hidden, chunk_totals, count = run_chunk(
            model,
            features[:, start:end],
            targets[:, start:end],
            masks[:, start:end],
            hidden,
            device=device,
            optimizer=optimizer,
            loss_fn=loss_fn,
        )
        totals += chunk_totals
        elements += count
        if predictions is not None:
            predictions[:, start:end] = output.cpu().numpy()
        progress.update(1)
    check_deadline(deadline)
    return predictions, totals.tolist(), elements


def run_epoch(
    model,
    parquet,
    groups,
    *,
    batch_size,
    chunk_size,
    device,
    optimizer=None,
    progress=True,
    loss_fn=raw_mse,
    validation=True,
    on_batch=None,
    description=None,
    deadline=None,
    data_path=None,
    loader_workers=0,
):
    """Train or evaluate complete sequences using the dataset-global scorer."""
    training = optimizer is not None
    check_deadline(deadline)
    if training and on_batch is not None:
        raise ValueError("on_batch is supported only for inference")
    model.train(training)
    accumulators = None if training else {
        name: GlobalAccumulator() for name in ("scored", "unscored", "all")
    }
    squared_error, total_loss, elements = 0.0, 0.0, 0
    steps = math.ceil(len(groups) / batch_size) * math.ceil(
        SEQUENCE_LENGTH / chunk_size
    )
    batches = create_data_loader(
        parquet if parquet is not None else data_path, groups, batch_size,
        validation and not training, num_workers=loader_workers,
        pin_memory=torch.device(device).type == "cuda",
    )
    with tqdm(
        total=steps,
        desc=description or ("Train" if training else "Validate"),
        unit="chunk",
        disable=not progress,
    ) as bar, torch.set_grad_enabled(training), closing(batches):
        for batch_index, (features, targets, masks) in enumerate(batches):
            masks = masks.numpy()
            predictions, (batch_error, batch_loss), count = run_batch(
                model,
                features,
                targets,
                masks,
                chunk_size=chunk_size,
                device=device,
                optimizer=optimizer,
                loss_fn=loss_fn if training else raw_mse,
                progress=bar,
                deadline=deadline,
            )
            squared_error += batch_error
            total_loss += batch_loss
            elements += count
            # Preserve NumPy metrics and callback APIs after tensor inference.
            features, targets = features.numpy(), targets.numpy()
            if elements:
                bar.set_postfix(mse=f"{squared_error / elements:.5f}", refresh=False)
            if accumulators is not None:
                accumulate_validation_scores(accumulators, targets, predictions, masks)
            if on_batch is not None:
                start = batch_index * batch_size
                on_batch(
                    groups[start : start + len(features)],
                    features,
                    targets,
                    masks,
                    predictions,
                )
            del features, targets, masks, predictions
    if not elements:
        raise ValueError("No eligible rows in the selected sequences")
    result = {"mse": squared_error / elements, "loss": total_loss / elements}
    if accumulators is not None:
        result.update(accumulators["scored"].result())
        for name in ("unscored", "all"):
            accumulator = accumulators[name]
            result[f"{name}_weighted_pearson"] = (
                accumulator.result()["weighted_pearson"]
                if accumulator.selected_rows else float("nan")
            )
    return result
