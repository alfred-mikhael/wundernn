"""CPU integration checks: python -m unittest models.test_resume."""

import contextlib
import io
import random
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import utils
from models import train
from models.artifacts import write_checkpoint
from models.history import write_csv
from models.resume import capture_random_state, restore_random_state, restored_model


def write_dataset(path, seed):
    rng = np.random.default_rng(seed)
    tables = []
    for group in range(3):
        inputs = rng.normal(size=(128, len(utils.FEATURE_COLUMNS))).astype(np.float32)
        columns = {name: inputs[:, index] for index, name in enumerate(utils.FEATURE_COLUMNS)}
        columns.update(seq_ix=np.full(128, group), step_in_seq=np.arange(128),
                       need_prediction=np.arange(128) >= utils.WARMUP)
        columns.update(t0=inputs[:, 0] * 0.2, t1=inputs[:, 1] * 0.3)
        tables.append(pa.table(columns))
    pq.write_table(pa.concat_tables(tables), path, row_group_size=128)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        for module in (utils, train, __import__('models.data', fromlist=['data'])):
            self.stack.enter_context(patch.object(module, 'SEQUENCE_LENGTH', 128))
        self.stack.enter_context(patch.object(
            train, 'write_history', lambda output, rows: write_csv(output / 'history.csv', rows)))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        write_dataset(self.root / 'train.parquet', 1)
        write_dataset(self.root / 'valid.parquet', 2)

    def arguments(self, name, *extra):
        return train.parse_args([
            '--train', str(self.root / 'train.parquet'),
            '--validation', str(self.root / 'valid.parquet'),
            '--output', str(self.root / name), '--model', 'tcn',
            '--features', 'ewma', 'ema_std', '--ema-spans', '4', '16',
            '--tcn-channels', '4', '--tcn-blocks', '2', '--dropout', '0.2',
            '--batch-size', '2', '--chunk-size', '64', '--epochs', '3',
            '--patience', '10', '--device', 'cpu', '--no-progress', *extra,
        ])

    def checkpoint(self, name, filename='last.pt'):
        return torch.load(self.root / name / filename, weights_only=True, map_location='cpu')

    def assert_nested_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(left, right)

    def interrupted_fit(self, args, call=3, error=train.TrainingTimeLimitReached):
        run_epoch, calls = train.run_epoch, 0

        def interrupt(*positional, **keywords):
            nonlocal calls
            calls += 1
            result = run_epoch(*positional, **keywords)
            if calls == call:
                raise error
            return result

        with patch.object(train, 'run_epoch', side_effect=interrupt):
            return train.fit(args)

    def test_exact_resume_cosine_and_constant(self):
        for constant, adaptive in ((False, False), (True, False), (False, True)):
            with self.subTest(constant=constant, adaptive=adaptive):
                suffix = str(constant) + str(adaptive)
                options = ['--no-lr-scheduler'] if constant else []
                if adaptive:
                    options += ['--features', 'adaptive_ema', 'ema_std', '--train-sequences', '2']
                train.fit(self.arguments('full' + suffix, *options))
                self.interrupted_fit(self.arguments('split' + suffix, *options))
                self.assertEqual(self.checkpoint('split' + suffix)['epoch'], 1)
                args = train.parse_args(['--resume', str(self.root / ('split' + suffix))])
                with patch('models.model_factory.calibrate_adaptive_ema', side_effect=AssertionError('recalibrated on resume')):
                    train.fit(args)
                full, split = self.checkpoint('full' + suffix), self.checkpoint('split' + suffix)
                for key in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'training_state'):
                    self.assert_nested_equal(full[key], split[key])

    def test_interruption_before_first_completed_epoch(self):
        train.fit(self.arguments('full'))
        self.interrupted_fit(self.arguments('split'), call=1, error=KeyboardInterrupt)
        self.assertEqual(self.checkpoint('split')['epoch'], 0)
        self.assertFalse((self.root / 'split/best.pt').exists())
        train.fit(train.parse_args(['--resume', str(self.root / 'split')]))
        self.assert_nested_equal(self.checkpoint('full')['model_state_dict'],
                                 self.checkpoint('split')['model_state_dict'])

    def test_extra_epochs_restart_schedule_and_can_be_resumed(self):
        train.fit(self.arguments('full'))
        before = self.checkpoint('full')
        args = train.parse_args(['--resume', str(self.root / 'full'),
                                 '--additional-epochs', '2', '--learning-rate', '0.0002'])
        self.assertEqual(args.epochs, 5)
        self.interrupted_fit(args)
        self.assertEqual(self.checkpoint('full')['epoch'], 4)
        train.fit(train.parse_args(['--resume', str(self.root / 'full')]))
        after = self.checkpoint('full')
        self.assertEqual(after['epoch'], 5)
        self.assertEqual(after['scheduler_state_dict']['T_max'], 2)
        self.assertEqual(after['scheduler_state_dict']['last_epoch'], 2)
        self.assertEqual(after['training_state']['history'][:3], before['training_state']['history'])
        self.assertEqual(after['training_state']['history'][3]['learning_rate'], 0.0002)
        self.assertGreaterEqual(after['training_state']['best'], before['training_state']['best'])

    def test_legacy_best_branches_without_overwriting_history(self):
        train.fit(self.arguments('legacy'))
        best = self.checkpoint('legacy', 'best.pt')
        best.pop('training_state')
        write_checkpoint(self.root / 'legacy/best.pt', best)
        (self.root / 'legacy/last.pt').unlink()
        original_history = (self.root / 'legacy/history.csv').read_bytes()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            args = train.parse_args(['--resume', str(self.root / 'legacy'), '--additional-epochs', '1'])
            train.fit(args)
        self.assertTrue(any('Legacy checkpoint' in str(w.message) for w in caught))
        self.assertEqual(args.output, self.root / 'legacy_resumed')
        self.assertEqual(self.checkpoint('legacy_resumed')['epoch'], best['epoch'] + 1)
        self.assertEqual((self.root / 'legacy/history.csv').read_bytes(), original_history)

    def test_rejects_incompatible_or_finished_resume(self):
        train.fit(self.arguments('full'))
        resume = ['--resume', str(self.root / 'full')]
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            train.parse_args([*resume, '--batch-size', '17'])
        with self.assertRaisesRegex(ValueError, 'epoch limit'):
            train.fit(train.parse_args(resume))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            train.parse_args(['--additional-epochs', '2'])
        incomplete = self.checkpoint('full')
        incomplete['metrics']['incomplete'] = True
        write_checkpoint(self.root / 'partial.pt', incomplete)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            train.parse_args(['--resume', str(self.root / 'partial.pt')])

    def test_resume_after_stop_between_best_and_last_save(self):
        original_save = train.save_checkpoint

        def stop_between_saves(*positional, **keywords):
            if keywords.get('filename') == 'last.pt' and positional[3]['epoch'] == 1:
                raise KeyboardInterrupt
            return original_save(*positional, **keywords)

        with patch.object(train, 'save_checkpoint', side_effect=stop_between_saves):
            with self.assertRaises(KeyboardInterrupt):
                train.fit(self.arguments('split'))
        self.assertEqual(self.checkpoint('split')['epoch'], 0)
        self.assertEqual(self.checkpoint('split', 'best.pt')['epoch'], 1)
        train.fit(train.parse_args(['--resume', str(self.root / 'split')]))
        train.fit(self.arguments('full'))
        self.assert_nested_equal(self.checkpoint('full')['model_state_dict'],
                                 self.checkpoint('split')['model_state_dict'])

    def test_early_stopping_requires_explicit_extension(self):
        train.fit(self.arguments('stopped', '--patience', '1', '--min-delta', '10'))
        checkpoint = self.checkpoint('stopped')
        self.assertEqual(checkpoint['epoch'], 2)
        self.assertEqual(checkpoint['training_state']['stale'], 1)
        with self.assertRaisesRegex(ValueError, 'early-stopped'):
            train.fit(train.parse_args(['--resume', str(self.root / 'stopped')]))
        train.fit(train.parse_args(['--resume', str(self.root / 'stopped'), '--additional-epochs', '1']))
        self.assertEqual(self.checkpoint('stopped')['epoch'], 3)

    def test_protects_later_history_and_existing_branch(self):
        self.interrupted_fit(self.arguments('split'))
        path = self.root / 'split/history.csv'
        previous = path.read_text()
        path.write_text(previous + '99,0,0,0,0,0,0,0,0\n')
        with self.assertRaisesRegex(ValueError, 'later history'):
            train.fit(train.parse_args(['--resume', str(self.root / 'split')]))
        path.write_text(previous)
        destination = self.root / 'occupied'
        destination.mkdir()
        (destination / 'keep.txt').write_text('keep')
        with self.assertRaises(FileExistsError):
            train.fit(train.parse_args(['--resume', str(self.root / 'split'), '--output', str(destination)]))
        self.assertEqual((destination / 'keep.txt').read_text(), 'keep')

    def test_restores_normalization_without_dataset_scan(self):
        args = self.arguments('normalized', '--model', 'gru', '--hidden-size', '4')
        model, _ = train.build_model(args)
        model.feature_mean.fill_(1.2)
        model.feature_scale.fill_(2.3)
        checkpoint = dict(config=dict(feature_engineering='combined', feature_parameters={
            'components': [{'name': name, 'parameters': {'spans': [4, 16]}}
                           for name in ('ewma', 'ema_std')]}), model_state_dict=model.state_dict())
        args.normalize = True
        with patch('models.model_factory.calculate_normalization_constants', side_effect=AssertionError):
            restored, _ = restored_model(args, checkpoint)
        self.assert_nested_equal(model.state_dict(), restored.state_dict())

    def test_rng_round_trip(self):
        rng = np.random.default_rng(19)
        state = capture_random_state(rng)
        expected = (random.random(), np.random.rand(), rng.random(), torch.rand(3))
        restore_random_state(state, rng)
        self.assert_nested_equal(expected, (random.random(), np.random.rand(), rng.random(), torch.rand(3)))

    def test_failed_save_preserves_previous_checkpoint(self):
        path = self.root / 'last.pt'
        write_checkpoint(path, {'epoch': 1})
        previous = path.read_bytes()

        def failed_save(checkpoint, temporary):
            temporary.write_bytes(b'incomplete')
            raise OSError('disk full')

        with patch('models.artifacts.torch.save', side_effect=failed_save):
            with self.assertRaises(OSError):
                write_checkpoint(path, {'epoch': 2})
        self.assertEqual(path.read_bytes(), previous)
        self.assertFalse(path.with_suffix('.pt.tmp').exists())


if __name__ == '__main__':
    unittest.main()
