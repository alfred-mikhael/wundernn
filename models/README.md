# Sequence model training

Run commands from the starterpack root in your chosen Python environment:

```bash
python -m pip install -r models/requirements.txt
python -m models.train --help
```

## Code layout

- `train.py`: generic chunk/batch/epoch training, validation, early stopping, and CLI.
- `data.py`: sequence selection, Parquet loading, masks, and buffered prefetching.
- `model_factory.py`: model registry, architecture options, and model construction.
- `feature_engineering.py`: causal feature callbacks and their registry.
- `loss.py`: training objectives and their registry.
- `history.py`: shared CSV writing, epoch metrics, console reporting, learning
  curves, and timescale comparison plots.
- `artifacts.py`: run configuration and best-checkpoint persistence.
- Architecture files in `architectures/` (`gru.py`, `lstm.py`, `tcn.py`, `transformer.py`, and
  `gru_layer_norm.py`): model implementations with the shared
  `forward(features, hidden=None)` interface.

Register new objectives in `loss.LOSS_FUNCTIONS`, feature callbacks in
`feature_engineering.FEATURE_CALLBACKS`, and architectures in
`model_factory.MODELS`. Architecture-specific construction belongs in
`model_factory.py`; the training loop does not branch on model type.

The timescale experiment reuses the shared loader, trainer, scorer, CSV writer,
plots, and model factory. Its checkpoint loader injects the saved `StudyFeatures`
callback into `build_model`; device setup uses `train.configure_device` without
resetting random generators. Its sampled-row MLP probes and adaptive feature
banks remain experiment-specific.

LightGBM keeps its NumPy feature implementation: it computes two EWMA spans for
six columns and supports single-row CPU inference without importing PyTorch.
The recurrent EWMA callback is differentiable and uses all 112 columns. The
timescale banks additionally support normalized inputs and adaptive decay;
their Torch and NumPy implementations serve training and CPU caching,
respectively. These feature definitions and execution requirements differ, so
they are not interchangeable. `lightgbm_model.py` delegates feature computation
to `lightgbm_features.py`.

Previous experiments are archived in `runs/old_runs.zip`, with paths relative
to `runs/`. Extract selected runs there when needed. New experiments should use
fresh output directories.

## Training

When ready to train, an example subset run is:

```bash
python -m models.train --train-sequences 128 --valid-sequences 32 \
  --output models/runs/gru_subset
```

Omit the sequence limits to use the full datasets. Subsets are sampled once,
recorded in `config.json`, and held fixed across epochs. Only training sequence
order is shuffled each epoch. Use a new output directory for each experiment.

The default model is a two-layer, 128-unit causal GRU with dropout and a
two-target nonlinear head that also receives the current inputs. It takes the
original 112 features; normalization and causal feature callbacks are optional.
Training uses AdamW, raw-target MSE by default, gradient clipping, and contiguous 256-row
chunks. Hidden state carries between chunks and is detached after each training
chunk (truncated backpropagation). Each batch contains independent complete
sequences; hidden state resets between batches. Warm-up inputs update the state
but do not contribute to loss. Chunks entirely inside warm-up do not backpropagate.

Validation carries state through all rows without gradient tracking. Validation
MSE and the official `utils.GlobalAccumulator` use only `need_prediction AND
is_scored` when the validation file includes that column; otherwise all required
rows are scored. Global WP is pooled across all selected validation sequences, not
averaged by chunk or sequence. Training MSE uses every non-warm-up row, so its
population differs from validation MSE. Training loss is measured during updates;
validation loss uses the fixed end-of-epoch model.

Early stopping defaults to validation Global WP, with patience 5 and minimum
improvement 0.0001. `--monitor mse` instead selects on validation MSE. Training
uses the objective selected by `--loss`: `raw_mse`, `clipped_mse`,
`weighted_clipped_mse`, or `smooth_l1`. Correlation on individual chunks is not
the dataset-global competition objective, so training loss and checkpoint
selection remain separate. Improvements must exceed `--min-delta` to save a
checkpoint and reset patience. The cosine schedule runs over `--epochs`;
`--no-lr-scheduler` keeps the learning rate constant.

Each epoch updates `history.csv` and `learning_curves.png` (training/validation
MSE, validation Global WP, and learning rate). `best.pt` holds model weights, configuration,
epoch, and metrics for the best qualifying checkpoint; it is not an ONNX
submission or an optimizer-resume checkpoint. For the default raw-input GRU,
load on CPU with:

```python
import torch
from models.architectures.gru import GRURegressor

checkpoint = torch.load("models/runs/gru_subset/best.pt", map_location="cpu", weights_only=True)
model = GRURegressor(checkpoint["config"]["hidden_size"], checkpoint["config"]["layers"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

Use `python -m models.train --help` for batch size, chunk size, device, thread,
learning-rate, and early-stopping options. CUDA is used when available with
`--device auto`. A fixed seed helps repeatability but does not guarantee identical
results across hardware or library versions.

## Small causal Transformer

From the starterpack root:

```bash
python -m models.train --model transformer --loss weighted_clipped_mse \
  --output models/runs/transformer_112_window32
```

Defaults are two blocks, width 112, two attention heads, a feed-forward width
of 224, and a 32-row causal attention window per block (current row plus 31
previous rows). The raw 112 inputs enter directly without compression; only
an explicit different `--hidden-size` adds an input projection. Learned relative
position biases distinguish row ages. `--layers`, `--hidden-size`,
`--attention-heads`, `--attention-window`, and `--dropout` configure the model.
Input normalization and engineered feature callbacks remain GRU/LSTM options.

Each block caches its previous keys and values. The cache has a fixed size,
masks unfilled entries during warm-up, and carries across chunks using the
same `forward(features, hidden=None)` / `hidden.detach()` interface as the
other models. Pass `None` for a new sequence. Single-row evaluation reuses
cached representations; it does not recompute the previous rows. Two blocks
with 32-row attention have a maximum raw-input receptive field of 63 rows.
Training uses a dense band mask within each chunk; the default 256-row chunks
bound its attention memory. This is a trainable model, not a packaged submission.
Training performs validation each epoch; the standalone `models.evaluate`
PyTorch loader currently supports GRU checkpoints only. Use the model below
with `models.train.run_epoch` for separate Transformer checkpoint evaluation.

To reload a Transformer checkpoint:

```python
from models.architectures.transformer import TransformerRegressor

checkpoint = torch.load("models/runs/transformer_112_window32/best.pt",
                        map_location="cpu", weights_only=True)
config = checkpoint["config"]
model = TransformerRegressor(
    config["hidden_size"], config["layers"], config["dropout"],
    num_heads=config["attention_heads"], window_size=config["attention_window"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```
