"""Causality, streaming, feature routing, and persistence for GRU/TCN models."""

import tempfile
import unittest
from pathlib import Path

import torch

from models.architectures.gru_tcn import GRUWithTCNFeatures
from models.architectures.tcn import TCNRegressor
from models.artifacts import save_checkpoint, write_config
from models.feature_engineering import CombinedFeatures, EMAStdFeatures
from models.model_factory import build_model
from models.resume import restored_model
from models.train import parse_args
from utils import N_FEATURES


class GRUWithTCNFeaturesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(7)
        self.inputs = torch.randn(2, 19, N_FEATURES)

    def make_model(self, compute_features=None, **kwargs):
        return GRUWithTCNFeatures(
            hidden_size=8, num_layers=2, k=5, tcn_channels=7,
            tcn_blocks=2, dropout=0.0, compute_features=compute_features, **kwargs,
        )

    def test_streaming_and_reset_match_full_sequence(self):
        callback = CombinedFeatures([
            {"name": "ema_std", "parameters": {"spans": [4, 16]}},
            {"name": "lags", "parameters": {"lags": [1, 4]}},
        ])
        for features in (None, callback):
            with self.subTest(engineered=features is not None), torch.no_grad():
                model = self.make_model(features).eval()
                expected, _ = model(self.inputs)
                self.assertEqual(expected.shape, (2, 19, 2))
                for chunk_size in (1, 3, 8):
                    state, predictions = None, []
                    for chunk in self.inputs.split(chunk_size, dim=1):
                        result, state = model(chunk, state)
                        predictions.append(result)
                    torch.testing.assert_close(torch.cat(predictions, dim=1), expected)
                reset, _ = model(self.inputs, None)
                torch.testing.assert_close(reset, expected)

    def test_future_inputs_cannot_change_past_predictions(self):
        model = self.make_model(EMAStdFeatures((4,))).eval()
        changed = self.inputs.clone()
        changed[:, 10:] = 100 * torch.randn_like(changed[:, 10:])
        with torch.no_grad():
            original, _ = model(self.inputs)
            perturbed, _ = model(changed)
        torch.testing.assert_close(original[:, :10], perturbed[:, :10])

    def test_engineered_inputs_reach_both_networks_once(self):
        class CountingFeatures(EMAStdFeatures):
            calls = 0

            def __call__(self, features, state=None):
                self.calls += 1
                return super().__call__(features, state)

        callback = CountingFeatures((4,))
        model = self.make_model(callback)
        observed = {}

        def capture(name):
            def hook(module, inputs):
                observed[name] = inputs[0].detach()
            return hook

        model.compute_features.encoder.register_forward_pre_hook(capture("tcn"))
        model.gru.register_forward_pre_hook(capture("gru"))
        model(self.inputs)
        expected, _ = EMAStdFeatures((4,))(self.inputs)
        self.assertEqual(callback.calls, 1)
        self.assertEqual(observed["gru"].shape[-1], callback.output_size + 5)
        torch.testing.assert_close(observed["tcn"], expected)
        torch.testing.assert_close(observed["gru"][..., :-5], expected)

    def test_gradients_and_detached_state_across_training_chunks(self):
        model = self.make_model(EMAStdFeatures((4,)))
        optimizer = torch.optim.AdamW(model.parameters())
        prediction, state = model(self.inputs[:, :8])
        prediction.square().mean().backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for parameter in (model.compute_features.encoder.head.weight, model.gru.weight_ih_l0):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        detached = state.detach()
        self.assertIsNone(detached.hidden.grad_fn)
        for buffer in detached.features.buffers:
            self.assertIsNone(buffer.grad_fn)
        self.assertIsNone(detached.features.features.mean.grad_fn)
        optimizer.step()
        optimizer.zero_grad()
        prediction, _ = model(self.inputs[:, 8:], detached)
        prediction.square().mean().backward()
        self.assertTrue(torch.isfinite(prediction).all())

    def test_optional_normalization_precedes_both_networks(self):
        mean, scale = torch.randn(N_FEATURES), torch.rand(N_FEATURES) + 0.5
        model = self.make_model(normalization_constants=(mean, scale)).eval()
        reference = self.make_model().eval()
        reference.load_state_dict(model.state_dict())
        reference.feature_mean.zero_()
        reference.feature_scale.fill_(1)
        with torch.no_grad():
            actual, _ = model(self.inputs)
            expected, _ = reference((self.inputs - mean) / scale)
        torch.testing.assert_close(actual, expected)

    def test_cli_config_and_resume_restore_nondefault_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = parse_args([
                "--model", "gru_tcn", "--tcn-features", "9", "--tcn-channels", "7",
                "--tcn-blocks", "2", "--tcn-kernel-size", "2", "--hidden-size", "8",
                "--features", "ema_std", "update_age", "--ema-spans", "4", "16",
                "--output", temporary, "--dropout", "0", "--no-lr-scheduler",
            ])
            model, metadata = build_model(args)
            self.assertEqual(metadata["model_input_count"], model.gru.input_size)
            self.assertEqual(metadata["tcn_input_count"] + 9, model.gru.input_size)
            config = write_config(args, "cpu", [0], [1], metadata)
            save_checkpoint(Path(temporary), model, config, {"epoch": 1},
                            optimizer=torch.optim.AdamW(model.parameters()), filename="last.pt")
            resumed_args = parse_args(["--resume", temporary])
            self.assertEqual(resumed_args.tcn_features, 9)
            checkpoint = torch.load(Path(temporary) / "last.pt", weights_only=True)
            restored, restored_metadata = restored_model(resumed_args, checkpoint)
            self.assertEqual(restored_metadata, metadata)
            with torch.no_grad():
                expected, _ = model.eval()(self.inputs)
                actual, _ = restored.eval()(self.inputs)
            torch.testing.assert_close(actual, expected)

    def test_rejects_invalid_compression_dimension(self):
        for k in (0, -1, True, 1.5):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "positive integer"):
                GRUWithTCNFeatures(k=k)

    def test_existing_tcn_keeps_checkpoint_keys_and_streaming_behavior(self):
        model = TCNRegressor(channels=7, num_blocks=2, dropout=0,
                             compute_features=EMAStdFeatures((4,))).eval()
        self.assertIn("input_projection.weight", model.state_dict())
        self.assertIn("blocks.0.convolution.weight", model.state_dict())
        self.assertIn("head.weight", model.state_dict())
        with torch.no_grad():
            expected, _ = model(self.inputs)
            first, state = model(self.inputs[:, :6])
            last, _ = model(self.inputs[:, 6:], state.detach())
        torch.testing.assert_close(torch.cat((first, last), dim=1), expected)


if __name__ == "__main__":
    unittest.main()
