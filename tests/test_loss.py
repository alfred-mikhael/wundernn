"""Weighted-loss endpoints, cosine phases, and training/resume integration."""

import contextlib
import copy
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.cli.train import parse_args
from models.loss import clipped_mse, cosine_loss_alpha, weighted_clipped_mse
from models.training import prepare_loss_schedule, train_epochs


class WeightedLossTests(unittest.TestCase):
    def test_zero_alpha_matches_clipped_mse_and_gradients_including_zero_targets(self):
        targets = torch.tensor([[0., 4.], [-3., 0.]])
        predictions = torch.tensor([[1., 3.], [-4., 2.]], requires_grad=True)
        actual = weighted_clipped_mse(predictions, targets, alpha=0)
        expected = clipped_mse(predictions, targets)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, predictions)[0],
                                   torch.autograd.grad(expected, predictions)[0])

    def test_default_and_fractional_exponent_normalize_each_target(self):
        targets = torch.tensor([[0., 1.], [4., -1.]])
        predictions = torch.tensor([[10., 2.], [3., 1.]])
        # t0: only the second row contributes, squared error=1.
        # t1: equal weights, squared errors=1 and 4. Mean across targets=1.75.
        for alpha in (1., .5, 2.):
            self.assertAlmostEqual(weighted_clipped_mse(predictions, targets, alpha).item(), 1.75)
        self.assertEqual(weighted_clipped_mse(predictions, targets).item(), 1.75)

    def test_fractional_exponent_changes_relative_weights(self):
        targets = torch.tensor([[.25], [1.]])
        predictions = torch.tensor([[1.25], [3.]])
        self.assertAlmostEqual(weighted_clipped_mse(predictions, targets, .5).item(), 3.)

    def test_zero_weight_target_and_invalid_exponents(self):
        predictions = torch.ones(3, 2, requires_grad=True)
        loss = weighted_clipped_mse(predictions, torch.zeros_like(predictions), .5)
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertTrue(torch.isfinite(predictions.grad).all())
        for alpha in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                weighted_clipped_mse(predictions, predictions, alpha)


class AlphaScheduleTests(unittest.TestCase):
    def test_endpoints_midpoint_constant_and_one_epoch(self):
        for initial, final in ((0., 1.), (2., .5)):
            values = [cosine_loss_alpha(initial, final, e, start_epoch=3, epochs=5)
                      for e in (3, 5, 7, 9)]
            np.testing.assert_allclose(values, [initial, (initial + final) / 2, final, final])
        self.assertEqual(cosine_loss_alpha(.3, None, 9, start_epoch=1, epochs=5), .3)
        self.assertEqual(cosine_loss_alpha(.3, 1., 1, start_epoch=1, epochs=1), .3)

    def test_resume_preserves_phase_and_extra_epochs_restart_it(self):
        args = SimpleNamespace(loss='weighted_clipped_mse', loss_alpha=0.,
                               loss_alpha_final=1., epochs=5, additional_epochs=None)
        state = {'history': []}
        original = copy.deepcopy(prepare_loss_schedule(args, state, 1))
        self.assertEqual(prepare_loss_schedule(args, state, 3), original)
        args.additional_epochs, args.epochs = 3, 8
        phase = prepare_loss_schedule(args, state, 6)
        self.assertEqual((phase['start_epoch'], phase['epochs']), (6, 3))
        self.assertEqual(cosine_loss_alpha(epoch=8, **phase), 1.)

    def test_changed_resume_alpha_warns_and_restarts_schedule(self):
        checkpoint = dict(config=dict(loss='weighted_clipped_mse', loss_alpha=1.,
                                      loss_alpha_final=0., epochs=10), epoch=3)
        with patch('models.resume.load_resume_checkpoint',
                   return_value=(Path('/tmp/run/last.pt'), checkpoint)):
            with self.assertWarnsRegex(UserWarning, 'Changing --loss-alpha'):
                args = parse_args(['--resume', '/tmp/run', '--loss-alpha', '.5'])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(['--resume', '/tmp/run', '--loss-alpha-final', '.2'])
        state = dict(history=[], loss_alpha_schedule=dict(
            initial=1., final=0., start_epoch=1, epochs=10))
        phase = prepare_loss_schedule(args, state, 4)
        self.assertEqual(phase, dict(initial=.5, final=0., start_epoch=4, epochs=7))
        self.assertEqual(cosine_loss_alpha(epoch=4, **phase), .5)
        self.assertEqual(cosine_loss_alpha(epoch=10, **phase), 0.)
        self.assertEqual(prepare_loss_schedule(args, state, 5), phase)

    def test_cli_defaults_and_invalid_settings(self):
        args = parse_args([])
        self.assertEqual(args.loss_alpha, 1.)
        self.assertIsNone(args.loss_alpha_final)
        args = parse_args(['--loss-alpha', '0', '--loss-alpha-final', '2'])
        self.assertEqual((args.loss_alpha, args.loss_alpha_final), (0., 2.))
        for flags in (['--loss-alpha', '-1'], ['--loss-alpha-final', 'nan'],
                      ['--loss-alpha', 'inf'], ['--loss', 'raw_mse', '--loss-alpha-final', '0']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(flags)

    def test_training_uses_scheduled_loss_and_persists_phase(self):
        used = []

        def fake_epoch(model, parquet, groups, **kwargs):
            if 'optimizer' in kwargs:
                used.append(kwargs['loss_fn'].keywords['alpha'])
                kwargs['optimizer'].step()
            return dict(loss=1., mse=1., weighted_pearson=.5, t0=.5, t1=.5)

        with tempfile.TemporaryDirectory() as directory:
            args = parse_args(['--epochs', '3', '--loss-alpha', '0', '--loss-alpha-final', '1',
                               '--output', directory, '--no-progress'])
            model = torch.nn.Linear(2, 2)
            valid = SimpleNamespace(schema_arrow=SimpleNamespace(names=['is_scored']))
            with patch('models.training.run_epoch', side_effect=fake_epoch), \
                 patch('models.training.write_history'), contextlib.redirect_stdout(io.StringIO()):
                history = train_epochs(model, None, valid, [0], [0], args=args, config={},
                                       device='cpu', rng=np.random.default_rng(42))
            np.testing.assert_allclose(used, [0., .5, 1.])
            np.testing.assert_allclose([r['loss_alpha'] for r in history], used)
            checkpoint = torch.load(Path(directory) / 'last.pt', weights_only=True)
            phase = checkpoint['training_state']['loss_alpha_schedule']
            self.assertEqual(phase, dict(initial=0., final=1., start_epoch=1, epochs=3))


if __name__ == '__main__':
    unittest.main()
