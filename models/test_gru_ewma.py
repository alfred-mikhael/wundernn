"""Synthetic callback checks: python -m unittest models.test_gru_ewma."""

import io
import unittest

import numpy as np
import torch

from models.feature_engineering import FEATURE_CALLBACKS, EWMAFeatures, UpdateAgeFeatures
from models.gru import GRURegressor
from utils import N_FEATURES


class GRUFeatureTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.features = torch.randn(2, 19, N_FEATURES)

    def test_ewma_deviations_match_scalar_recurrence(self):
        for span in (32, 64):
            with self.subTest(span=span):
                augmented, state = EWMAFeatures(span)(self.features)
                torch.testing.assert_close(augmented[..., :N_FEATURES], self.features)
                for batch in range(2):
                    for column in range(N_FEATURES):
                        values = self.features[batch, :, column].tolist()
                        average, expected = values[0], []
                        alpha = 2 / (span + 1)
                        for value in values:
                            average = (1 - alpha) * average + alpha * value
                            expected.append(value - average)
                        torch.testing.assert_close(
                            augmented[batch, :, N_FEATURES + column],
                            torch.tensor(expected), atol=1e-6, rtol=1e-5,
                        )
                        self.assertAlmostEqual(float(state[batch, column]), average, places=6)

    def test_update_flags_and_ages(self):
        features = torch.zeros(2, 19, N_FEATURES)
        groups = [(0, 22), (22, 44), (44, 48), (48, 52),
                  (52, 74), (74, 96), (96, 100), (100, 104)]
        for group, (start, end) in enumerate(groups):
            features[0, group + 1:, end - 1] = 2
            features[1, group + 2:, start] = -3
        features[:, 1:, 104:] = 10  # These columns must not trigger a group.
        augmented, state = UpdateAgeFeatures()(features)
        expected = np.zeros((2, 19, 16), dtype=np.float32)
        for batch in range(2):
            for group, (start, end) in enumerate(groups):
                last_change = 0
                for step in range(19):
                    changed = step > 0 and bool(
                        (features[batch, step, start:end]
                         != features[batch, step - 1, start:end]).any()
                    )
                    if changed:
                        last_change = step
                    expected[batch, step, group] = changed
                    expected[batch, step, 8 + group] = np.log1p(step - last_change)
        torch.testing.assert_close(augmented[..., :N_FEATURES], features)
        torch.testing.assert_close(augmented[..., N_FEATURES:], torch.from_numpy(expected))
        torch.testing.assert_close(state.previous, features[:, -1])
        torch.testing.assert_close(state.ages.log1p(), augmented[:, -1, -8:])
        left, state = UpdateAgeFeatures()(features[:, :9])
        right, _ = UpdateAgeFeatures()(features[:, 9:], state)
        torch.testing.assert_close(torch.cat((left, right), dim=1), augmented)

    def test_chunk_continuity_causality_and_reset(self):
        for callback in (None, EWMAFeatures(), UpdateAgeFeatures()):
            with self.subTest(callback=type(callback).__name__):
                model = GRURegressor(8, 2, dropout=0.2, compute_features=callback).eval()
                with torch.no_grad():
                    full, final_state = model(self.features)
                    for chunk_size in (1, 7):
                        state, pieces = None, []
                        for chunk in self.features.split(chunk_size, dim=1):
                            prediction, state = model(chunk, state)
                            pieces.append(prediction)
                        torch.testing.assert_close(torch.cat(pieces, dim=1), full)
                        torch.testing.assert_close(state, final_state)
                    torch.testing.assert_close(model(self.features[:, :5])[0], full[:, :5])
                    for batch in range(2):
                        single, _ = model(self.features[batch:batch + 1], None)
                        torch.testing.assert_close(single, full[batch:batch + 1])
                    torch.testing.assert_close(model(self.features)[0], full)

    def test_backward_and_detached_state(self):
        for callback in (EWMAFeatures(), UpdateAgeFeatures()):
            with self.subTest(callback=type(callback).__name__):
                model = GRURegressor(8, 2, compute_features=callback)
                optimizer = torch.optim.Adam(model.parameters())
                state = None
                for chunk in self.features.split(10, dim=1):
                    optimizer.zero_grad()
                    predictions, state = model(chunk.detach().requires_grad_(), state)
                    predictions.square().mean().backward()
                    for parameter in model.parameters():
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                    optimizer.step()
                    state = state.detach()
                    self.assertFalse(state.hidden.requires_grad)
                    tensors = ((state.features,) if isinstance(state.features, torch.Tensor)
                               else state.features)
                    for tensor in tensors:
                        self.assertFalse(tensor.requires_grad)

    def test_normalization_and_checkpoint_roundtrip(self):
        mean = torch.arange(N_FEATURES).float() / 10
        std = torch.full((N_FEATURES,), 2.0)
        for name, factory in FEATURE_CALLBACKS.items():
            with self.subTest(callback=name):
                parameters = {"span": 8} if name == "ewma" else {}
                model = GRURegressor(
                    8, 2, normalization_constants=(mean, std),
                    compute_features=factory(**parameters),
                ).eval()
                captured = []
                hook = model.gru.register_forward_pre_hook(
                    lambda module, args: captured.append(args[0])
                )
                with torch.no_grad():
                    predictions, _ = model(self.features)
                hook.remove()
                expected, _ = factory(**parameters)((self.features - mean) / std)
                torch.testing.assert_close(captured[0], expected)
                self.assertEqual(model.head1.in_features, 8 + factory.output_size)
                stream = io.BytesIO()
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "feature_engineering": name,
                    "feature_parameters": parameters,
                }, stream)
                stream.seek(0)
                saved = torch.load(stream, weights_only=True)
                restored = GRURegressor(8, 2, compute_features=(
                    FEATURE_CALLBACKS[saved["feature_engineering"]](**saved["feature_parameters"])
                )).eval()
                restored.load_state_dict(saved["model_state_dict"])
                with torch.no_grad():
                    torch.testing.assert_close(restored(self.features)[0], predictions)
                    restored.double()
                    self.assertEqual(restored(self.features.double())[0].dtype, torch.float64)

    def test_callback_contract(self):
        class WrongShape:
            output_size = N_FEATURES

            def __call__(self, features, state=None):
                return features[..., :1], None

        with self.assertRaisesRegex(ValueError, "shape"):
            GRURegressor(compute_features=WrongShape())(self.features)
        with self.assertRaisesRegex(ValueError, "output_size"):
            GRURegressor(compute_features=lambda features, state: (features, state))
        for features in (self.features[:, :0], self.features[..., :1], self.features[0]):
            with self.assertRaisesRegex(ValueError, "shape"):
                GRURegressor(compute_features=EWMAFeatures())(features)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            EWMAFeatures(span=0)


if __name__ == "__main__":
    unittest.main()
