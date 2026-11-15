# Sequence model training

Run commands from the starterpack root in your chosen Python environment:

```bash
python -m pip install -r models/requirements.txt
python -m models.train --help
```

## Code layout

- `engine.py`: reusable chunk, batch, and epoch execution for training and evaluation.
- `training.py`: optimizer, early-stopping, resume, and checkpoint orchestration.
- `cli/`: argument parsing and command-line entry points for training and evaluation.
- `train.py` and `evaluate.py`: compatibility entry points for `python -m` commands.
- `data.py`: sequence selection, Parquet loading, masks, and buffered prefetching.
- `model_factory.py`: model registry, architecture options, and model construction.
- `feature_engineering/`: causal transforms, adaptive EMA calibration, composition,
  the shared feature interface, and optional one-row `torch.compile` support.
- `loss.py`: training objectives and their registry.
- `history.py`: shared CSV writing, epoch metrics, console reporting, learning
  curves, and timescale comparison plots.
- `artifacts.py`: run configuration and best-checkpoint persistence.
- `resume.py`: checkpoint loading, saved settings, history, and random-state restoration.
- `utils.py`: the single construction and loading path for saved PyTorch models.
- Architecture files in `architectures/` (`gru.py`, `lstm.py`, `tcn.py`, `transformer.py`, and
  `gru_layer_norm.py`): model implementations with the shared
  `forward(features, hidden=None)` interface.

Experiment entry points live in `scripts/`: `scripts.error_analysis`,
`scripts.investigate_timescales`, and `scripts.predict_residual`. Generated data
lives outside the Python packages under `experiments`,
`submissions`, and `analysis`.

Register new objectives in `loss.LOSS_FUNCTIONS`, feature callbacks in
`feature_engineering.FEATURE_CALLBACKS`, and architectures in
`model_factory.MODELS`. Architecture-specific construction belongs in
`model_factory.py`; the training loop does not branch on model type.

The timescale experiment reuses the shared model loader, trainer, execution
engine, scorer, CSV writer, plots, model factory, and adaptive EMA recurrence.
Its loader injects the saved `StudyFeatures` callback through `models.utils`;
device setup uses `models.training.configure_device` without resetting random
generators. Its sampled-row MLP probes and study-specific feature selection
remain experiment-specific.

The recurrent EWMA callback is differentiable and uses all 112 columns. The
timescale banks additionally support normalized inputs and adaptive decay;
their Torch and NumPy implementations serve training and CPU caching,
respectively. These feature definitions and execution requirements differ, so
they are not interchangeable.

Existing experiments are stored under `experiments`. Use a fresh output
directory for each new experiment.

## Training

When ready to train, an example subset run is:

```bash
python -m models.train --train-sequences 128 --valid-sequences 32 \
  --output experiments/gru_subset
```

Omit the sequence limits to use the full datasets. Subsets are sampled once,
recorded in `config.json`, and held fixed across epochs. Only training sequence
order is shuffled each epoch. Use a new output directory for each experiment.

The default model is a two-layer, 128-unit causal GRU with dropout and a
two-target nonlinear head that also receives the current inputs. The head width
is configurable with `--head-size`; it defaults to 64 for `gru_split` and 32
for the other recurrent architectures that use this nonlinear head. The model
takes the original 112 features; normalization and causal feature callbacks
are optional.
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

For `weighted_clipped_mse`, `--loss-alpha` controls weights
`abs(clip(target, -2, 2)) ** alpha`, normalized separately per target.
The default `1` preserves the original loss; `0` gives unweighted MSE against
clipped targets, including rows whose target is zero. Predictions stay unclipped.
Exponents must be finite and nonnegative.

Add `--loss-alpha-final` to interpolate alpha with a cosine schedule, independently
of the learning-rate schedule. For example, `--loss-alpha 0 --loss-alpha-final 1`
starts with clipped MSE and gradually increases emphasis on large targets.
The first epoch uses the initial alpha and the last planned epoch uses the final
alpha; a one-epoch run uses the initial alpha. Early stopping may end the schedule
sooner. The current alpha is printed and saved in `history.csv` and checkpoints.
Ordinary resume preserves the phase; `--additional-epochs` starts a new phase
over the extra epochs using the saved initial and final alpha settings, like the
fresh learning-rate phase. Legacy checkpoints default to constant alpha 1.

Training and validation use two reusable CPU buffers through `models.data`.
One background thread fills the next batch while the current batch is consumed,
using the already-open Parquet reader. CUDA buffers are allocated in pinned memory
up front and filled through NumPy views, avoiding full-batch staging and
interprocess copies. Transfers retain `non_blocking=True` on the compute stream;
that stream is synchronized before a consumed buffer can be refilled. PyTorch's
pinned allocator may round storage sizes up, so two buffers can reserve more than
twice their tensor sizes (about 8 GiB for features at batch size 256).

`--loader-workers` controls PyArrow's column-read/decode threads (default: 1),
not worker processes or prefetch depth. Zero disables Arrow threading while
retaining the background prefetch thread. Arrow's CPU pool is process-wide;
the previous size is restored when the iterator finishes or closes. Copying
decoded columns into the buffers is done by the single background thread.
The setting can be changed when resuming. Batches preserve sequence order and
include the final partial batch. Tensor batches and the NumPy views returned by
`prefetch_batches` are borrowed storage, valid until the iterator advances;
consumers retaining data must copy it. Close iterators on early exit to finish
pending reads and release resources. Pinned consumers must submit transfers on
the CUDA stream current when iteration starts.

Each epoch updates `history.csv` and `learning_curves.png` (training/validation
MSE, validation Global WP, and learning rate). `best.pt` holds model weights, configuration,
epoch, metrics, and optimization state for the best qualifying checkpoint.
`last.pt` holds the latest completed epoch and its full resume state. Neither
is an ONNX submission. Load any saved PyTorch architecture through the shared
loader:

```python
from models.utils import load_model

loaded = load_model("experiments/gru_subset", device="cpu")
model = loaded.model
```

`load_model` accepts a run directory, checkpoint path, or checkpoint mapping.
For file-based loads, an adjacent `config.json` is authoritative. Every saved
GRU/LSTM-family configuration must contain a positive `head_size`; the loader
does not infer it from weight shapes. Legacy run configurations in
`experiments` have been updated explicitly. A copied legacy checkpoint needs
its matching updated `config.json` before it can be loaded by path.
`load_model` compiles the composed one-row feature pipeline lazily by default,
so the pipeline remains one Python call per streamed row. Pass
`compile_features=False`, or `--no-compile-features` to
`python -m models.evaluate`, for export or eager debugging.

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
  --loss weighted_clipped_mse --output experiments/gru_tcn_ema_std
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
Run the CPU checks with `python -m unittest discover -s tests -v`.

## Causally standardized GRU

```bash
python -m models.train --model gru_local --ema-spans 64 \
  --loss weighted_clipped_mse --batch-size 128 \
  --output experiments/gru_local64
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
python -m models.train --resume experiments/gru_local64
```

## Volatility-adaptive EMA features

Use the existing EMA spans with an adaptive decay rate:

```bash
python -m models.train --model tcn --features adaptive_ema \
  --ema-spans 16 64 256 --volatility-span 256 \
  --output experiments/tcn_adaptive_ema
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
timescale study and model callbacks share the implementation in
`models/feature_engineering/`.

Run feature and resume checks with:

```bash
python -m unittest discover -s tests -v
```

## Resuming training

Continue an interrupted run from its last completed epoch:

```bash
python -m models.train --resume experiments/tcn_ema_std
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
python -m models.train --resume experiments/tcn_ema_std --additional-epochs 10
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
integration checks with `python -m unittest discover -s tests -v`.

## Small causal Transformer

From the starterpack root:

```bash
python -m models.train --model transformer --loss weighted_clipped_mse \
  --output experiments/transformer_112_window32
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
Training performs validation each epoch. The standalone `models.evaluate`
command uses the same shared PyTorch loader and `models.engine.run_epoch` as
the other architectures.

To reload a Transformer checkpoint:

```python
from models.utils import load_model

loaded = load_model("experiments/transformer_112_window32", device="cpu")
model = loaded.model
```
