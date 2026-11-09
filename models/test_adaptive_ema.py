"""Adaptive EMA causality, calibration, and shared-study regression checks."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from models.adaptive_ema import EMAState, calibrate_adaptive_ema
from models.feature_engineering import AdaptiveEMAFeatures, CombinedFeatures
from models.investigate_timescales import EMABank, NumpyEMABank
from models.train import parse_args
from models.model_factory import build_model
from models.resume import restored_model
from utils import FEATURE_COLUMNS, N_FEATURES


def calibration():
    return dict(raw_mean=[0.5] * N_FEATURES, raw_scale=[2.0] * N_FEATURES,
                reference_volatility=1.0, volatility_span=4,
                volatility_scaling='inverse', horizon_ratio_bounds=[0.25, 4.0])


class AdaptiveEMATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.callback = AdaptiveEMAFeatures(spans=[4, 16, 64], calibration=calibration())
        self.inputs = torch.randn(2, 29, N_FEATURES)

    def test_streaming_causality_and_state_reset(self):
        whole, state = self.callback(self.inputs)
        outputs, previous = [], None
        for chunk in self.inputs.split([1, 7, 3, 18], dim=1):
            values, previous = self.callback(chunk, previous)
            outputs.append(values)
        torch.testing.assert_close(whole, torch.cat(outputs, dim=1), atol=0, rtol=0)
        for expected, actual in zip(state, previous):
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        modified = self.inputs.clone()
        modified[:, 12:] += 100
        torch.testing.assert_close(whole[:, :12], self.callback(modified)[0][:, :12], atol=0, rtol=0)
        torch.testing.assert_close(whole, self.callback(self.inputs, None)[0], atol=0, rtol=0)
        torch.testing.assert_close(whole[:, :, :N_FEATURES], self.inputs, atol=0, rtol=0)
        self.assertEqual(whole.shape[-1], N_FEATURES * 4)

    def test_lagged_volatility_and_memory_bounds(self):
        callback = AdaptiveEMAFeatures(spans=[16], calibration=calibration())
        means = torch.zeros(1, 1, N_FEATURES)
        row = torch.full((1, 1, N_FEATURES), 2.5)  # Standardized value is one.
        for volatility, ratio in ((0.01, 4.0), (1.0, 1.0), (100.0, 0.25)):
            state = EMAState(means, torch.zeros(1, N_FEATURES), torch.tensor([volatility ** 2]))
            output, updated = callback(row, state)
            alpha = 1 - (1 - 2 / 17) ** (1 / ratio)
            torch.testing.assert_close(updated.means, torch.full_like(means, alpha))
            torch.testing.assert_close(output[:, :, N_FEATURES:], torch.full_like(row, 2 * (1 - alpha)))

    def test_gradients_and_detachment(self):
        inputs = self.inputs.clone().requires_grad_()
        values, state = self.callback(inputs)
        values.square().mean().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertTrue(all(value.grad_fn is None and not value.requires_grad for value in state.detach()))
        constant = torch.ones(2, 29, N_FEATURES, requires_grad=True)
        values, _ = self.callback(constant)
        self.assertTrue(torch.equal(values[:, :, N_FEATURES:], torch.zeros_like(values[:, :, N_FEATURES:])))
        values.sum().backward()
        self.assertTrue(torch.isfinite(constant.grad).all())

    def test_combined_features_and_checkpoint_buffers(self):
        components = [dict(name='adaptive_ema', parameters=dict(spans=[4, 16], calibration=calibration())),
                      dict(name='ema_std', parameters=dict(spans=[4, 16]))]
        combined = CombinedFeatures(components)
        expected, _ = combined(self.inputs)
        restored = CombinedFeatures(copy.deepcopy(components))
        restored.load_state_dict(combined.state_dict(), strict=True)
        torch.testing.assert_close(expected, restored(self.inputs)[0], atol=0, rtol=0)
        self.assertEqual(combined.output_size, N_FEATURES * 5)

    def test_shared_study_torch_numpy_parity(self):
        specs = [dict(span=4, adaptive=False), dict(span=16, adaptive=True)]
        torch_bank, numpy_bank = EMABank(specs, calibration()), NumpyEMABank(specs, calibration())
        expected, _ = torch_bank(self.inputs)
        actual, _ = numpy_bank(self.inputs.numpy())
        np.testing.assert_allclose(expected.detach().numpy(), actual, atol=2e-6, rtol=2e-5)

    def test_calibration_uses_only_selected_training_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.parquet'
            def write(second):
                values = np.concatenate([np.arange(20, dtype=np.float32), np.full(20, second)])
                table = pa.table({name: values for name in FEATURE_COLUMNS})
                pq.write_table(table, path, row_group_size=20)
            write(1)
            first = calibrate_adaptive_ema(path, [0], seed=12, volatility_span=8)
            write(1e8)
            second = calibrate_adaptive_ema(path, [0], seed=12, volatility_span=8)
            self.assertEqual(first, second)
            self.assertEqual(first['sampled_groups'], [0])
            self.assertEqual(first['sampled_rows'], 19)
            normalized = calibrate_adaptive_ema(path, [0], seed=12, volatility_span=8,
                                                normalization_constants=(np.ones(N_FEATURES), np.full(N_FEATURES, 2)))
            self.assertAlmostEqual(first['reference_volatility'], normalized['reference_volatility'])
            self.assertAlmostEqual(first['raw_scale'][0] / 2, normalized['raw_scale'][0])
            raw_values, _ = AdaptiveEMAFeatures(calibration=first)(self.inputs)
            normalized_values, _ = AdaptiveEMAFeatures(calibration=normalized)((self.inputs - 1) / 2)
            torch.testing.assert_close(raw_values[:, :, N_FEATURES:] / 2,
                                       normalized_values[:, :, N_FEATURES:], atol=2e-6, rtol=2e-5)

    def test_factory_and_restore_across_supported_models(self):
        for name in ('gru', 'lstm', 'linear', 'mlp', 'tcn'):
            with self.subTest(model=name):
                flags = [] if name == 'tcn' else ['--normalize']
                args = parse_args(['--model', name, '--features', 'adaptive_ema', 'ema_std',
                                   '--ema-spans', '4', '16', '--hidden-size', '4', '--layers', '1',
                                   '--tcn-channels', '4', '--tcn-blocks', '2', '--dropout', '0', *flags])
                with patch('models.model_factory.calibrate_adaptive_ema', return_value=calibration()), \
                     patch('models.model_factory.calculate_normalization_constants',
                           return_value=(np.zeros(N_FEATURES), np.ones(N_FEATURES))):
                    model, metadata = build_model(args, train_groups=[0])
                checkpoint = dict(config={**vars(args), **metadata}, model_state_dict=model.state_dict())
                with patch('models.model_factory.calibrate_adaptive_ema', side_effect=AssertionError), \
                     patch('models.model_factory.calculate_normalization_constants', side_effect=AssertionError):
                    restored, _ = restored_model(args, checkpoint)
                model.eval()
                restored.eval()
                with torch.no_grad():
                    expected, _ = model(self.inputs)
                    actual, _ = restored(self.inputs)
                torch.testing.assert_close(expected, actual, atol=0, rtol=0)

    def test_invalid_parameters(self):
        for spans in ([], [1], [4, 4], [0]):
            with self.assertRaises(ValueError):
                AdaptiveEMAFeatures(spans=spans, calibration=calibration())
        for value in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                AdaptiveEMAFeatures(calibration=dict(calibration(), reference_volatility=value))
        args = parse_args(['--model', 'tcn', '--features', 'adaptive_ema',
                           '--ema-spans', '4', '16', '64', '--volatility-span', '128'])
        self.assertEqual(args.volatility_span, 128)


if __name__ == '__main__':
    unittest.main()
