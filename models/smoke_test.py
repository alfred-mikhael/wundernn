"""Exercise the harness on synthetic data only; temporary artifacts are removed."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from models.gru import GRURegressor
from models.train import load_batch, run_epoch
from utils import FEATURE_COLUMNS, TARGET_COLUMNS, SEQUENCE_LENGTH, WARMUP, weighted_pearson


def write_synthetic(path, sequence_count, validation):
    rng = np.random.default_rng(17 if validation else 29)
    with pq.ParquetWriter(path, schema=synthetic_table(rng, 0, validation).schema) as writer:
        for seq in range(sequence_count):
            writer.write_table(synthetic_table(rng, seq, validation), row_group_size=SEQUENCE_LENGTH)


def synthetic_table(rng, seq, validation):
    n = SEQUENCE_LENGTH
    x = rng.normal(size=(n, len(FEATURE_COLUMNS))).astype(np.float32)
    y = np.column_stack((x[:, 0] * .3, -x[:, 1] * .2)).astype(np.float32)
    need = np.arange(n) >= WARMUP
    scored = need & (np.arange(n) % 3 == 0)
    # Large excluded labels make incorrect warm-up/scoring masks conspicuous.
    y[~need] = 1000
    if validation:
        y[need & ~scored] = 1000
    data = dict(seq_ix=np.full(n, seq), step_in_seq=np.arange(n), need_prediction=need)
    if validation:
        data["is_scored"] = scored
    data.update({name: x[:, i] for i, name in enumerate(FEATURE_COLUMNS)})
    data.update({name: y[:, i] for i, name in enumerate(TARGET_COLUMNS)})
    return pa.table(data)


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="wundernn-gru-smoke-") as directory:
        root = Path(directory)
        train, valid, output = root / "train.parquet", root / "valid.parquet", root / "run"
        write_synthetic(train, 1, False)
        write_synthetic(valid, 2, True)
        subprocess.run([
            sys.executable, "-m", "models.train", "--train", str(train),
            "--validation", str(valid), "--output", str(output), "--hidden-size", "4",
            "--batch-size", "2", "--chunk-size", "512", "--epochs", "3",
            "--patience", "1", "--min-delta", "3", "--device", "cpu", "--no-progress",
        ], check=True)
        checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        assert checkpoint["epoch"] == 1, "Patience test must retain first checkpoint"
        assert len((output / "history.csv").read_text().splitlines()) == 3, "Must stop after epoch 2"
        assert (output / "learning_curves.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        model = GRURegressor(4)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        with pq.ParquetFile(valid) as parquet:
            x, y, mask = load_batch(parquet, [0, 1], validation=True)
            with torch.no_grad():
                predictions, _ = model(torch.from_numpy(x))
                short = torch.from_numpy(x[:, :200])
                full, _ = model(short)
                left, hidden = model(short[:, :75])
                right, _ = model(short[:, 75:], hidden)
                torch.testing.assert_close(full, torch.cat((left, right), dim=1))
                solo, _ = model(short[:1])
                torch.testing.assert_close(full[:1], solo)
            result = run_epoch(model, parquet, [0, 1], batch_size=1, chunk_size=333,
                               device=torch.device("cpu"), progress=False)
        p = predictions.numpy()
        expected_mse = np.mean((p[mask].astype(np.float64) - y[mask])**2)
        expected_wp = np.mean([weighted_pearson(y[mask, i], p[mask, i]) for i in range(2)])
        np.testing.assert_allclose(result["mse"], expected_mse, rtol=1e-5)
        np.testing.assert_allclose(result["weighted_pearson"], expected_wp, atol=1e-6)
        assert result["selected_rows"] == int(mask.sum())
        # Zero learning rate lets us verify training's warm-up mask against a
        # fixed-model reference while still exercising backward and detachment.
        with pq.ParquetFile(train) as parquet:
            x, y, mask = load_batch(parquet, [0], validation=False)
            with torch.no_grad():
                p = model(torch.from_numpy(x))[0].numpy()
            expected = np.mean((p[mask].astype(np.float64) - y[mask])**2)
            result = run_epoch(model, parquet, [0], batch_size=1, chunk_size=64,
                               device=torch.device("cpu"), progress=False,
                               optimizer=torch.optim.Adam(model.parameters(), lr=0))
            np.testing.assert_allclose(result["mse"], expected, rtol=1e-5)
        print("PASS: training, early stopping, checkpoint reload, plot, state continuity/reset, "
              "warm-up and validation masks, and global WP. No competition data used.")


if __name__ == "__main__":
    main()
