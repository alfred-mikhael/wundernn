"""Validation partitions and histories spanning the introduction of new scores."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.engine import run_epoch
from models.history import epoch_metrics, write_history
from utils import GlobalAccumulator, SEQUENCE_LENGTH, WARMUP


class EchoPredictions(torch.nn.Module):
    def forward(self, inputs, hidden=None):
        return inputs, None


class ValidationHistoryTests(unittest.TestCase):
    def evaluate(self, scored_only):
        rng = np.random.default_rng(42)
        targets = rng.normal(size=(1, SEQUENCE_LENGTH, 2)).astype(np.float32)
        eligible = np.arange(SEQUENCE_LENGTH) >= WARMUP
        scored = eligible & (np.arange(SEQUENCE_LENGTH) % 3 == 0)
        predictions = targets.copy()
        predictions[:, ~scored] *= -1
        masks = scored if scored_only else eligible
        batch = tuple(torch.from_numpy(array) for array in
                      (predictions, targets, masks[None]))
        with patch('models.engine.create_data_loader', side_effect=lambda *a, **k: iter_batches(batch)):
            result = run_epoch(EchoPredictions(), None, [0], batch_size=1,
                               chunk_size=1024, device='cpu', progress=False,
                               validation=scored_only)
        expected = GlobalAccumulator()
        expected.add(targets[0], predictions[0], eligible)
        return result, expected.result()['weighted_pearson']

    def test_complement_and_union_use_global_correlations(self):
        result, expected = self.evaluate(True)
        self.assertAlmostEqual(result['weighted_pearson'], 1.)
        self.assertAlmostEqual(result['unscored_weighted_pearson'], -1.)
        self.assertAlmostEqual(result['all_weighted_pearson'], expected)
        self.assertGreater(abs(expected), .1)

    def test_empty_complement_is_nan(self):
        result, expected = self.evaluate(False)
        self.assertTrue(np.isnan(result['unscored_weighted_pearson']))
        self.assertAlmostEqual(result['weighted_pearson'], expected)
        self.assertAlmostEqual(result['all_weighted_pearson'], expected)

    def test_resumed_history_writes_new_columns_and_three_curves(self):
        validation = dict(mse=1., weighted_pearson=.5, t0=.4, t1=.6,
                          unscored_weighted_pearson=.2, all_weighted_pearson=.3)
        row = epoch_metrics(2, dict(loss=1., mse=1.), validation, .001, .001)
        old = {key: value for key, value in row.items()
               if key not in ('valid_unscored_wp', 'valid_all_wp')}
        old['epoch'] = 1
        with tempfile.TemporaryDirectory() as directory, \
                patch('models.history.plt.close') as close:
            output = Path(directory)
            write_history(output, [old, row])
            figure = close.call_args.args[0]
            lines = figure.axes[1].lines
            self.assertEqual(len(lines), 3)
            np.testing.assert_allclose(lines[1].get_ydata(), [np.nan, .2])
            np.testing.assert_allclose(lines[2].get_ydata(), [np.nan, .3])
            with (output / 'history.csv').open() as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual(saved[0]['valid_all_wp'], '')
            self.assertEqual(saved[1]['valid_all_wp'], '0.3')
            self.assertTrue((output / 'learning_curves.png').exists())
        import matplotlib.pyplot as plt
        plt.close(figure)


def iter_batches(batch):
    yield batch
