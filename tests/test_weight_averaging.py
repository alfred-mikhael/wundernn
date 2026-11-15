"""Checkpoint averaging across best epochs, boundaries, and resumed training."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.cli.train import parse_args
from models.resume import load_resume_checkpoint
from models.training import train_epochs


class WeightAveragingTests(unittest.TestCase):
    def run_training(self, output, weights, scores, *, averaging=True, checkpoint=None,
                     patience=20, monitor="wp"):
        args = parse_args([
            "--output", str(output), "--epochs", str(len(weights)),
            "--no-lr-scheduler", "--no-progress", "--loss", "raw_mse",
            "--patience", str(patience), "--monitor", monitor,
            *(["--weight-averaging"] if averaging else []),
        ])
        model = torch.nn.Linear(1, 1, bias=False)
        model.register_buffer("count", torch.tensor(0))
        model.register_buffer("running_mean", torch.tensor(0.0))
        start = 0 if checkpoint is None else checkpoint["epoch"]
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model_state_dict"])
        epochs = iter(range(start, len(weights)))
        current = None

        def run_epoch(model, *unused, optimizer=None, **kwargs):
            nonlocal current
            if optimizer is not None:
                current = next(epochs)
                with torch.no_grad():
                    model.weight.fill_(weights[current])
                    model.count.fill_(current + 1)
                    model.running_mean.fill_(weights[current])
                return dict(loss=1.0, mse=1.0)
            return dict(mse=scores[current], weighted_pearson=scores[current], t0=0., t1=0.)

        config = {key: str(value) if isinstance(value, Path) else value
                  for key, value in vars(args).items()}
        with patch("models.training.run_epoch", side_effect=run_epoch), \
                patch("models.training.write_history"), patch("models.training.report_epoch"):
            train_epochs(
                model, None, SimpleNamespace(schema_arrow=SimpleNamespace(names=[])),
                [0], [0], args=args, config=config, device="cpu",
                rng=np.random.default_rng(1), checkpoint=checkpoint,
                state=None if checkpoint is None else checkpoint["training_state"],
            )
        return tuple(torch.load(output / name, weights_only=True)
                     for name in ("best.pt", "last.pt"))

    def test_middle_best_and_later_epochs_do_not_change_average(self):
        with tempfile.TemporaryDirectory() as directory:
            best, last = self.run_training(Path(directory), [10, 20, 40, 100], [1, 3, 2, 0])
        self.assertAlmostEqual(best["model_state_dict"]["weight"].item(), 22.)
        self.assertAlmostEqual(best["model_state_dict"]["running_mean"].item(), 22.)
        self.assertEqual(best["model_state_dict"]["count"].item(), 2)
        self.assertEqual(best["epoch"], 2)
        self.assertEqual(best["metrics"]["valid_wp"], 3)
        self.assertEqual(last["model_state_dict"]["weight"].item(), 100)
        self.assertIsNotNone(last["optimizer_state_dict"])
        self.assertIsNone(best["optimizer_state_dict"])

    def test_boundaries_and_consecutive_improvements(self):
        for weights, scores, expected in (
            ([10], [1], 10),
            ([10, 20], [2, 1], 12),
            ([10, 20], [1, 2], 18),
        ):
            with self.subTest(weights=weights, scores=scores), tempfile.TemporaryDirectory() as directory:
                best, _ = self.run_training(Path(directory), weights, scores)
                self.assertAlmostEqual(best["model_state_dict"]["weight"].item(), expected)

    def test_resume_finishes_pending_average(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.run_training(output, [10, 20], [1, 3])
            # The public loader must select raw last.pt, never the averaged best.pt.
            _, checkpoint = load_resume_checkpoint(output)
            best, last = self.run_training(output, [10, 20, 40], [1, 3, 2], checkpoint=checkpoint)
        self.assertAlmostEqual(best["model_state_dict"]["weight"].item(), 22.)
        self.assertEqual(last["model_state_dict"]["weight"].item(), 40)

    def test_early_stopping_includes_right_neighbor_and_mse_monitor(self):
        with tempfile.TemporaryDirectory() as directory:
            best, last = self.run_training(Path(directory), [10, 20, 40, 100],
                                           [3, 1, 2, 4], patience=1, monitor="mse")
        self.assertEqual(last["epoch"], 3)
        self.assertAlmostEqual(best["model_state_dict"]["weight"].item(), 22.)

    def test_disabled_preserves_original_checkpoint_behavior(self):
        self.assertFalse(parse_args([]).weight_averaging)
        with tempfile.TemporaryDirectory() as directory:
            best, last = self.run_training(Path(directory), [10, 20, 40], [1, 3, 2], averaging=False)
        self.assertEqual(best["model_state_dict"]["weight"].item(), 20)
        self.assertIsNotNone(best["optimizer_state_dict"])
        self.assertNotIn("weight_averaging", last["training_state"])


if __name__ == "__main__":
    unittest.main()
