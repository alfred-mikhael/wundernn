# GRU training harness

Run commands from the starterpack root in your chosen Python environment:

```bash
python -m pip install -r models/requirements.txt
python -m models.smoke_test
```

The smoke test uses temporary synthetic Parquet files, never competition data.

When ready to train, an example subset run is:

```bash
python -m models.train --train-sequences 128 --valid-sequences 32 \
  --output models/runs/gru_subset
```

Omit the sequence limits to use the full datasets. Subsets are sampled once,
recorded in `config.json`, and held fixed across epochs. Only training sequence
order is shuffled each epoch. Use a new output directory for each experiment.

The model is a one-layer, 128-unit causal GRU with a linear two-target head.
It takes the original 112 features without additional scaling, changes, or EWMA.
Training uses Adam, raw-target MSE, gradient clipping, and contiguous 256-row
chunks. Hidden state carries between chunks and is detached after each training
chunk (truncated backpropagation). Each batch contains independent complete
sequences; hidden state resets between batches. Warm-up inputs update the state
but do not contribute to loss. Chunks entirely inside warm-up do not backpropagate.

Validation carries state through all rows without gradient tracking. Validation
MSE and the official `utils.GlobalAccumulator` use only `need_prediction AND
is_scored`; Global WP is pooled across all selected validation sequences, not
averaged by chunk or sequence. Training MSE uses every non-warm-up row, so its
population differs from validation MSE. Training loss is measured during updates;
validation loss uses the fixed end-of-epoch model.

Early stopping defaults to validation Global WP, with patience 5 and minimum
improvement 0.0001. `--monitor mse` instead selects on validation MSE. Training
always uses MSE. Correlation on individual chunks is not the dataset-global
competition objective, which is why this baseline separates training loss from
checkpoint selection. Improvements must exceed `--min-delta` to save a checkpoint
and reset patience.

Each epoch updates `history.csv` and `learning_curves.png` (training/validation
MSE and validation Global WP). `best.pt` holds model weights, configuration,
epoch, and metrics for the best qualifying checkpoint; it is not an ONNX
submission or an optimizer-resume checkpoint. Load on CPU with:

```python
import torch
from models.gru import GRURegressor

checkpoint = torch.load("models/runs/gru_subset/best.pt", map_location="cpu", weights_only=True)
model = GRURegressor(checkpoint["config"]["hidden_size"], checkpoint["config"]["layers"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

Use `python -m models.train --help` for batch size, chunk size, device, thread,
learning-rate, and early-stopping options. CUDA is used when available with
`--device auto`. A fixed seed helps repeatability but does not guarantee identical
results across hardware or library versions.
