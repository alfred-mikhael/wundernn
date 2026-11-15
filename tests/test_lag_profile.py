"""Numerical and streaming contracts for the lag-selected feature group."""

import math
import contextlib
import io
import unittest

import torch

from models.feature_engineering import create_feature_engineering
from models.feature_engineering.lag_profile import adjusted_exponential_moving_statistics
from models.cli.train import parse_args
from models.model_factory import build_features, feature_metadata
from utils import FEATURE_COLUMNS


class LagProfileTests(unittest.TestCase):
    def test_selected_mean_history_preserves_values_state_and_gradients(self):
        torch.manual_seed(31)
        inputs = torch.randn(2, 12, 3, dtype=torch.float64, requires_grad=True)
        spans = (16, 4096, 64)
        means, stds, state = adjusted_exponential_moving_statistics(inputs, spans)
        slow_mean, selected_stds, selected_state = adjusted_exponential_moving_statistics(
            inputs, spans, mean_index=1,
        )
        expected_mean = means[..., 3:6]
        self.assertEqual(slow_mean.shape, inputs.shape)
        torch.testing.assert_close(slow_mean, expected_mean)
        torch.testing.assert_close(selected_stds, stds)
        for actual, expected in zip(selected_state, state):
            torch.testing.assert_close(actual, expected)
        expected_gradient, = torch.autograd.grad(expected_mean.sum() + stds.sum(), inputs)
        actual_gradient, = torch.autograd.grad(slow_mean.sum() + selected_stds.sum(), inputs)
        torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_long_chunk_and_carried_state_remain_finite(self):
        torch.manual_seed(37)
        spans = (2, 4096, 65536)
        inputs = torch.randn(1, 1024, 2, dtype=torch.float64)
        means, stds, state = adjusted_exponential_moving_statistics(inputs, spans)
        previous, mean_chunks, std_chunks = None, [], []
        for chunk in inputs.split(73, dim=1):
            chunk_mean, chunk_std, previous = adjusted_exponential_moving_statistics(chunk, spans, previous)
            mean_chunks.append(chunk_mean)
            std_chunks.append(chunk_std)
        self.assertTrue(torch.isfinite(stds).all())
        torch.testing.assert_close(torch.cat(mean_chunks, dim=1), means)
        torch.testing.assert_close(torch.cat(std_chunks, dim=1), stds)
        for actual, expected in zip(previous, state):
            torch.testing.assert_close(actual, expected)

    def test_long_spans_match_explicit_weights_and_row_streaming(self):
        torch.manual_seed(23)
        spans = (65536, 4, 1024)
        for dtype in (torch.float32, torch.float64):
            inputs = torch.randn(2, 40, 3, dtype=dtype)
            means, stds, _ = adjusted_exponential_moving_statistics(inputs, spans)
            expected_means, expected_stds = [], []
            for end in range(1, inputs.shape[1] + 1):
                row_means, row_stds = [], []
                for span in spans:
                    weights = (1 - 2. / (span + 1)) ** torch.arange(end - 1, -1, -1, dtype=torch.float64)
                    weights /= weights.sum()
                    history = inputs[:, :end].double()
                    mean = (history * weights[None, :, None]).sum(dim=1)
                    variance = ((history - mean[:, None]).square() * weights[None, :, None]).sum(dim=1)
                    std = (variance / (1 - weights.square().sum())).sqrt() if end > 1 else torch.zeros_like(mean)
                    row_means.append(mean)
                    row_stds.append(std)
                expected_means.append(torch.cat(row_means, dim=-1))
                expected_stds.append(torch.cat(row_stds, dim=-1))
            torch.testing.assert_close(means, torch.stack(expected_means, dim=1).to(dtype))
            torch.testing.assert_close(stds, torch.stack(expected_stds, dim=1).to(dtype))
            state, outputs = None, []
            for row in inputs.split(1, dim=1):
                _, output, state = adjusted_exponential_moving_statistics(row, spans, state)
                outputs.append(output)
            torch.testing.assert_close(torch.cat(outputs, dim=1), stds)

    def test_scalar_reference_and_column_selection(self):
        feature = create_feature_engineering(
            "lag_profile", {"spans": [3, 7], "selected_columns": ["b"]},
            feature_columns=("a", "b"),
        )
        inputs = torch.tensor([[[99., 2.], [88., 4.], [77., -1.]]], dtype=torch.float64)
        actual, _ = feature(inputs)
        expected = []
        history = []
        for value in (2., 4., -1.):
            history.append(value)
            means, variances = [], []
            for decay in (0.5, 0.75):
                weights = [decay ** age for age in reversed(range(len(history)))]
                weights = [weight / sum(weights) for weight in weights]
                mean = sum(weight * row for weight, row in zip(weights, history))
                variance = sum(weight * (row - mean) ** 2 for weight, row in zip(weights, history))
                correction = 1 - sum(weight ** 2 for weight in weights)
                means.append(mean)
                variances.append(variance / correction if len(history) > 1 else 0.)
            short, slow = [math.sqrt(variance) for variance in variances]
            expected.append([short, slow, math.log(max(short, 1e-6)) - math.log(max(slow, 1e-6)),
                             (value - means[1]) / max(slow, 1e-6)])
        torch.testing.assert_close(actual[..., :2], inputs)
        torch.testing.assert_close(actual[0, :, 2:], torch.tensor(expected, dtype=inputs.dtype))

    def test_streaming_causality_reset_and_gradients(self):
        torch.manual_seed(19)
        feature = create_feature_engineering("lag_profile")
        inputs = torch.randn(2, 9, len(FEATURE_COLUMNS), requires_grad=True)
        expected, _ = feature(inputs)
        self.assertEqual(feature.output_size, len(FEATURE_COLUMNS) + 120)
        state, outputs = None, []
        for chunk in inputs.split([1, 3, 5], dim=1):
            output, state = feature(chunk, state)
            outputs.append(output)
        torch.testing.assert_close(torch.cat(outputs, dim=1), expected)
        prefix, _ = feature(inputs[:, :4])
        torch.testing.assert_close(prefix, expected[:, :4])
        reset, _ = feature(inputs[:, -1:])
        self.assertEqual(reset[..., len(FEATURE_COLUMNS):].count_nonzero(), 0)
        expected.sum().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertFalse(state.detach().mean.requires_grad)

    def test_constants_and_metadata_round_trip(self):
        feature = create_feature_engineering("lag_profile", {"spans": [8, 128], "epsilon": 1e-5})
        metadata = feature_metadata("lag_profile", feature)
        restored = create_feature_engineering("lag_profile", metadata["feature_parameters"])
        inputs = torch.ones(2, 5, len(FEATURE_COLUMNS))
        actual, _ = restored(inputs)
        self.assertEqual(actual[..., len(FEATURE_COLUMNS):].count_nonzero(), 0)
        self.assertEqual(restored.spans, (8, 128))
        self.assertEqual(restored.epsilon, 1e-5)

    def test_invalid_configuration(self):
        for parameters in ({"spans": [16]}, {"spans": [1, 16]}, {"spans": [16, 16]},
                           {"selected_columns": []}, {"selected_columns": FEATURE_COLUMNS[:31]},
                           {"selected_columns": ["missing"]}, {"epsilon": 0}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                create_feature_engineering("lag_profile", parameters)

    def test_cli_multiple_unsorted_spans(self):
        args = parse_args(["--features", "lag_profile", "--ema-spans", "256", "16", "64"])
        feature = build_features(args, args.feature_engineering)
        self.assertEqual(feature.spans, (256, 16, 64))
        self.assertEqual(feature.output_size, len(FEATURE_COLUMNS) + 150)
        inputs = torch.randn(2, 5, len(FEATURE_COLUMNS))
        actual, _ = feature(inputs)
        reference, _ = create_feature_engineering("lag_profile")(inputs)
        # Extra/interleaved std blocks cannot change the ratio or slow level.
        torch.testing.assert_close(actual[..., -60:], reference[..., -60:])
        offset = len(FEATURE_COLUMNS)
        torch.testing.assert_close(actual[..., offset:offset + 30], reference[..., offset + 30:offset + 60])
        torch.testing.assert_close(actual[..., offset + 30:offset + 60], reference[..., offset:offset + 30])
        metadata = feature_metadata("lag_profile", feature)
        restored = create_feature_engineering("lag_profile", metadata["feature_parameters"])
        torch.testing.assert_close(restored(inputs)[0], actual)
        first, state = feature(inputs[:, :2])
        rest, _ = feature(inputs[:, 2:], state)
        torch.testing.assert_close(torch.cat((first, rest), dim=1), actual)

    def test_cli_defaults_composition_and_invalid_spans(self):
        args = parse_args(["--features", "lag_profile"])
        self.assertEqual(build_features(args, args.feature_engineering).spans, (16, 256))
        args = parse_args(["--features", "lag_profile", "ema_std", "--ema-spans", "8", "32", "128"])
        combined = build_features(args, args.feature_engineering)
        self.assertEqual(combined.callbacks[0].spans, (8, 32, 128))
        self.assertEqual(combined.callbacks[1].spans, (8, 32, 128))
        for spans in (["16"], ["16", "16"], ["1", "64"]):
            with self.subTest(spans=spans), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(["--features", "lag_profile", "--ema-spans", *spans])


if __name__ == "__main__":
    unittest.main()
