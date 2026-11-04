"""Synthetic tests: python -m unittest models.test_lightgbm -v."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from models.lightgbm_model import LightGBMRegressor
from models.lightgbm_features import (
    EWMA_FEATURES, EWMA_SPANS, MODEL_FEATURE_COLUMNS, engineer_sequence, engineer_step,
)
from models.train_lightgbm import (
    MEMORY_LIMIT_BYTES, eligible_counts, labels_and_weights, sample_rows,
    sample_sequences, wp_metric,
)
from utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, WARMUP, weighted_pearson


def write_synthetic(path, groups, validation):
    rng = np.random.default_rng(31 if validation else 17)
    with pq.ParquetWriter(path, synthetic_table(rng, 0, validation).schema) as writer:
        for group in range(groups):
            writer.write_table(synthetic_table(rng, group, validation),
                               row_group_size=SEQUENCE_LENGTH)


def synthetic_table(rng, group, validation):
    steps = np.arange(SEQUENCE_LENGTH)
    features = rng.standard_normal((SEQUENCE_LENGTH, len(FEATURE_COLUMNS))).astype(np.float32)
    labels = np.column_stack((features[:, 0] * 0.5, features[:, 1] * -0.5))
    # Identifiable rows make within-sequence subsampling and mask mistakes visible.
    features[:, -1] = group * SEQUENCE_LENGTH + steps
    labels[:WARMUP] = 1000
    data = dict(seq_ix=np.full(SEQUENCE_LENGTH, group + (100 if validation else 0)),
                step_in_seq=steps, need_prediction=steps >= WARMUP)
    if validation:
        data["is_scored"] = (steps >= WARMUP) & (steps % 3 == 0)
        labels[~data["is_scored"]] = 1000
    data.update({name: features[:, i] for i, name in enumerate(FEATURE_COLUMNS)})
    data.update(t0=labels[:, 0], t1=labels[:, 1])
    return pa.table(data)


class LightGBMTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="wundernn-lightgbm-test-")
        cls.root = Path(cls.directory.name)
        cls.train, cls.valid = cls.root / "train.parquet", cls.root / "valid.parquet"
        write_synthetic(cls.train, 4, False)
        write_synthetic(cls.valid, 2, True)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_whole_sequence_sampling(self):
        x, y, metadata = sample_sequences(self.train, 2, 7, False)
        repeat_x, repeat_y, repeat = sample_sequences(self.train, 2, 7, False)
        self.assertEqual(metadata, repeat)
        np.testing.assert_array_equal(x, repeat_x)
        np.testing.assert_array_equal(y, repeat_y)
        self.assertEqual(x.shape, (2 * (SEQUENCE_LENGTH - WARMUP),
                                   len(MODEL_FEATURE_COLUMNS)))
        with pq.ParquetFile(self.train) as parquet:
            for index, record in enumerate(metadata["sequences"]):
                table = parquet.read_row_group(record["row_group"])
                expected = np.column_stack([table[c].to_numpy()[WARMUP:] for c in FEATURE_COLUMNS])
                start = index * (SEQUENCE_LENGTH - WARMUP)
                np.testing.assert_array_equal(
                    x[start:start + len(expected), :len(FEATURE_COLUMNS)], expected
                )
        # Different stages use different seeds and can select different whole groups.
        selections = {tuple(r["row_group"] for r in sample_sequences(self.train, 2, seed, False)[2]["sequences"])
                      for seed in (10, 11, 12)}
        self.assertGreater(len(selections), 1)

    def test_validation_masks_and_weighted_metric(self):
        counts = eligible_counts(self.valid, True, False)
        x, y, metadata = sample_rows(self.valid, counts, 1000, 9, True, False)
        steps = x[:, FEATURE_COLUMNS.index("a7")].astype(np.int64) % SEQUENCE_LENGTH
        self.assertTrue(np.all((steps >= WARMUP) & (steps % 3 == 0)))
        self.assertEqual(len(x), 1000)
        self.assertEqual(metadata["rows"], 1000)
        self.assertLess(np.abs(y).max(), 1000)
        labels, weights = labels_and_weights(np.array([-5., 0., 1., 8.]), "weighted_clipped_mse")
        np.testing.assert_array_equal(labels, [-2, 0, 1, 2])
        np.testing.assert_array_equal(weights, [2, 0, 1, 2])
        class Dataset:
            def get_label(self):
                return labels
        predictions = np.array([-10, 1, -0.5, 10])
        self.assertEqual(wp_metric(predictions, Dataset()),
                         ("global_wp", weighted_pearson(labels, predictions), True))

    def run_cli(self, name, *extra):
        output = self.root / name
        result = subprocess.run([
            sys.executable, "-m", "models.train_lightgbm", "--train", str(self.train),
            "--validation", str(self.valid), "--output", str(output),
            "--train-sequences", "2", "--valid-rows", "1000", "--stages", "2",
            "--rounds-per-stage", "3", "--num-leaves", "7", "--min-data-in-leaf", "20",
            "--threads", "1", "--no-progress", *extra,
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return output

    def test_staged_training_reload_and_full_score(self):
        output = self.run_cli("normal", "--min-delta", "0", "--patience", "100")
        config = json.loads((output / "config.json").read_text())
        report = json.loads((output / "evaluation.json").read_text())
        self.assertEqual(config["features"], MODEL_FEATURE_COLUMNS)
        self.assertLessEqual(report["memory_limit_bytes"], MEMORY_LIMIT_BYTES)
        self.assertLess(report["peak_rss_bytes"], MEMORY_LIMIT_BYTES)
        with (output / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        for target in ("t0", "t1"):
            self.assertEqual([int(r["iteration"]) for r in history if r["target"] == target], list(range(1, 7)))
        for stage in (1, 2):
            metadata = json.loads((output / f"sample_stage_{stage:03d}.json").read_text())
            self.assertEqual(metadata["seed"], 42 + stage)
            self.assertEqual(metadata["rows"], 2 * (SEQUENCE_LENGTH - WARMUP))
        model = LightGBMRegressor.load(output)
        labels, predictions = [], []
        with pq.ParquetFile(self.valid) as parquet:
            for group in range(parquet.num_row_groups):
                table = parquet.read_row_group(group)
                x = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS])
                mask = table["is_scored"].to_numpy()
                labels.append(np.column_stack([table[c].to_numpy() for c in ("t0", "t1")])[mask])
                predictions.append(model.predict_sequence(x)[mask])
        y, p = np.concatenate(labels), np.concatenate(predictions)
        expected = np.mean([weighted_pearson(y[:, i], p[:, i]) for i in range(2)])
        self.assertAlmostEqual(report["metrics"]["weighted_pearson"], expected, places=10)
        self.assertEqual(report["metrics"]["selected_rows"], len(y))
        self.assertAlmostEqual(report["metrics"]["mse"], np.square(y.astype(float) - p).mean(), places=10)

    def test_patience_and_best_checkpoint_cross_stage(self):
        output = self.run_cli("early_stop", "--min-delta", "2", "--patience", "4")
        report = json.loads((output / "evaluation.json").read_text())
        model = LightGBMRegressor.load(output)
        self.assertEqual(report["completed_stages"], 2)
        for state, booster in zip(report["targets"].values(), model.boosters):
            self.assertTrue(state["stopped"])
            self.assertEqual(state["best_iteration"], 1)
            self.assertEqual(booster.current_iteration(), 1)
        with (output / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        self.assertEqual(max(int(r["iteration"]) for r in history), 5)

    def test_ewma_deviations_are_causal_and_reset(self):
        raw = np.zeros((6, len(FEATURE_COLUMNS)), dtype=np.float32)
        for column, name in enumerate(EWMA_FEATURES):
            raw[:, FEATURE_COLUMNS.index(name)] = np.arange(6) * (column + 1)
        engineered = engineer_sequence(raw)
        self.assertEqual(engineered.shape, (6, len(MODEL_FEATURE_COLUMNS)))
        np.testing.assert_array_equal(engineered[:, :len(FEATURE_COLUMNS)], raw)
        offset = len(FEATURE_COLUMNS)
        for span in EWMA_SPANS:
            for column, name in enumerate(EWMA_FEATURES):
                values = raw[:, FEATURE_COLUMNS.index(name)]
                average = float(values[0])
                expected = []
                for value in values:
                    average += 2 / (span + 1) * (float(value) - average)
                    expected.append(float(value) - average)
                np.testing.assert_allclose(
                    engineered[:, offset + column], expected, rtol=1e-6, atol=1e-6
                )
            offset += len(EWMA_FEATURES)
        changed = raw.copy()
        changed[4:] += 1000
        np.testing.assert_array_equal(engineer_sequence(changed)[:4], engineered[:4])
        self.assertTrue(np.all(engineer_sequence(raw)[0, len(FEATURE_COLUMNS):] == 0))
        state, rows = None, []
        for row in raw:
            transformed, state = engineer_step(row, state)
            rows.append(transformed)
        np.testing.assert_allclose(rows, engineered, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
