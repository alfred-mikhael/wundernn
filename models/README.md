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
- `adaptive_ema.py`: shared adaptive EMA recurrence and training-only calibration.
- `loss.py`: training objectives and their registry.
- `history.py`: shared CSV writing, epoch metrics, console reporting, learning
  curves, and timescale comparison plots.
- `artifacts.py`: run configuration and best-checkpoint persistence.
- `resume.py`: checkpoint loading, saved settings, history, and random-state restoration.
- Architecture files in `architectures/` (`gru.py`, `lstm.py`, `tcn.py`, `transformer.py`, and
  `gru_layer_norm.py`): model implementations with the shared
  `forward(features, hidden=None)` interface.

Register new objectives in `loss.LOSS_FUNCTIONS`, feature callbacks in
`feature_engineering.FEATURE_CALLBACKS`, and architectures in
`model_factory.MODELS`. Architecture-specific construction belongs in
`model_factory.py`; the training loop does not branch on model type.

The timescale experiment reuses the shared loader, trainer, scorer, CSV writer,
plots, model factory, and adaptive EMA recurrence. Its checkpoint loader injects the saved `StudyFeatures`
callback into `build_model`; device setup uses `train.configure_device` without
resetting random generators. Its sampled-row MLP probes and study-specific
feature selection remain experiment-specific.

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
epoch, metrics, and optimization state for the best qualifying checkpoint.
`last.pt` holds the latest completed epoch and its full resume state. Neither
is an ONNX submission. For the default raw-input GRU,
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

## GRU with learned TCN features

`GRUWithTCNFeatures` runs a causal TCN on the input channels and appends its
learned `k`-dimensional representation to the GRU inputs. Engineered features
are computed once and supplied to both networks. The existing GRU prediction
head also receives these concatenated inputs through its skip connection.
Both networks train jointly with the selected prediction loss.

```bash
python -m models.train --model gru_tcn --tcn-features 32 \
  --features ema_std --ema-spans 4 16 64 \
  --loss weighted_clipped_mse --output models/runs/gru_tcn_ema_std
```

`--tcn-features` sets `k` (default 32). `--tcn-channels`, `--tcn-blocks`, and
`--tcn-kernel-size` configure the encoder independently of the GRU's
`--hidden-size` and `--layers`. Defaults use 64 TCN channels and four blocks,
covering the current row plus 30 previous rows. Omit `--features` for raw
inputs only; optional `--normalize` runs before feature engineering and both
networks. `--dropout` applies to the TCN and existing GRU readout.

TCN buffers, engineered-feature state, and GRU hidden state carry across
chunks, detach together during training, and reset for each sequence.
Configuration and checkpoints support the standard `--resume` workflow.
Run the CPU checks with `python -m unittest models.test_gru_tcn -v`.

## Causally standardized GRU

```bash
python -m models.train --model gru_local --ema-spans 64 \
  --loss weighted_clipped_mse --batch-size 128 \
  --output models/runs/gru_local64
```

This experiment uses the existing two-layer, 128-unit GRU and prediction head.
The recurrence receives only the 104 instrument channels, transformed as
`(input - EW mean) / max(EW std, scale_floor)`. The head receives the normalized
GRU output, all 112 raw inputs (including unchanged a0–a7), and 104 EW standard
deviations. Targets and predictions are not rescaled. `--normalize` and other
feature combinations are intentionally unsupported for this experiment.

One EMA span is supported, defaulting to 64 rows, with alpha `2/(span+1)`.
Statistics include the current row, initialize means from the first row and
variances to zero, process warm-up, carry across chunks, and reset per sequence.
No future rows or complete-sequence statistics enter the running normalization.

The channel-specific scale floor is 1% of sampled training standard deviation.
Calibration reuses the adaptive EMA training sampler: at most 64 selected
training sequences and 256 rows per sequence, with no validation data or targets.
Its existing unit-scale fallback handles near-constant training channels.
Calibration is saved in configuration and the floor is a model buffer. Resume
reconstructs the callback from saved settings without recalibrating:

```bash
python -m models.train --resume models/runs/gru_local64
```

## Volatility-adaptive EMA features

Use the existing EMA spans with an adaptive decay rate:

```bash
python -m models.train --model tcn --features adaptive_ema \
  --ema-spans 16 64 256 --volatility-span 256 \
  --output models/runs/tcn_adaptive_ema
```

The feature is available for GRU, LSTM, linear, MLP, and TCN models. It retains
the original 112 inputs and appends `input - adaptive EMA` per span, ordered by
span then channel. Three spans produce 448 inputs. Use
`--features adaptive_ema ema_std` to combine independent callbacks.

Volatility means the exponentially weighted RMS of first differences across
training-standardized input channels, computed separately for each sequence.
It is an input-change proxy, not observed price-return volatility. The previous
row's estimate determines the current half-life multiplier:

```text
ratio_t = clip(reference_volatility / volatility_(t-1), 0.25, 4)
alpha_base = 2 / (span + 1)
alpha_t = 1 - (1 - alpha_base) ** (1 / ratio_t)
EMA_t = EMA_(t-1) + alpha_t * (input_t - EMA_(t-1))
```

Higher volatility shortens memory; lower volatility lengthens it. The current
row updates the volatility estimate for the next row. EMA means start at the
first input; volatility starts at the training reference. All rows, including
warm-up, update state. State carries across chunks and resets at new sequences.
`--ema-spans` defaults to 64 and requires spans >= 2 for this callback;
`--volatility-span` defaults to 256 and controls volatility smoothing.

Calibration reads up to 64 selected training sequences and samples up to 256
within-sequence differences from each, using a local generator seeded by
`--seed`. It reads no validation data or targets. The resulting input scales,
reference volatility, and sampled group IDs are stored in feature metadata;
the model also saves its calibration buffers. Resume restores these values
without recalibration. Optional model normalization is accounted for, and
appended deviations use the same units as the model's input features. The
timescale study and this callback share `models/adaptive_ema.py`.

Run feature and resume checks with:

```bash
python -m unittest models.test_adaptive_ema models.test_resume -v
```

## Resuming training

Continue an interrupted run from its last completed epoch:

```bash
python -m models.train --resume models/runs/tcn_ema_std
```

The directory resolves to `last.pt`. Model settings, feature definitions,
normalization buffers, training/validation sequence selections, AdamW state,
learning-rate schedule, history, early-stopping counters, and random states are
restored. The existing output directory is reused. An interrupted epoch is
repeated from its beginning; partial-epoch weights in `time_limit/best.pt` are
not resumable. An initial epoch-zero checkpoint also permits restarting when
no epoch has completed yet. Ctrl+C during training or validation leaves the
last completed checkpoint available.

To add ten epochs after the checkpoint's epoch, including after early stopping:

```bash
python -m models.train --resume models/runs/tcn_ema_std --additional-epochs 10
```

Additional epochs retain AdamW moments and the best-validation score, reset the
patience counter, and start a new cosine schedule at the configured initial
learning rate. Use `--learning-rate 0.0001` to choose a different starting rate;
`--min-lr` and `--patience` may also be overridden for this new phase. Constant-LR
runs remain constant. Ordinary resume preserves the existing schedule exactly;
use `--additional-epochs`, not `--epochs`, to extend training. Early stopping may
finish the added phase before all requested epochs have run.

`--output` may select a fresh directory to branch a run. Resuming `best.pt`
defaults to a fresh sibling directory named `<run>_resumed`, retaining history
only through that checkpoint's epoch. If a directory has no `last.pt`, its
`best.pt` is used this way. Legacy checkpoints with optimizer and scheduler state
can be continued, but they lack RNG state, so exact replay is not possible.
Checkpoints without optimizer state are rejected. Existing later history is
never silently truncated, and a branch requires its matching best checkpoint.

During resume, `--device`, `--threads`, `--no-progress`, and
`--time-limit-seconds` can be overridden; the time budget applies to the new
invocation. Architecture, features, data selections, and other training settings
come from the checkpoint and cannot be changed through resume. Dataset paths
are interpreted as saved, so run from the same starterpack root. Reproducibility
still depends on the hardware, software, and unchanged input datasets.

Checkpoints are replaced atomically after writing a temporary file. Run the CPU
resume integration checks with `python -m unittest models.test_resume -v`.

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
