"""Synthetic checks: python -m unittest models.test_gru_ewma."""
import unittest

import torch

from models.gru_ewma import EWMA_FEATURES, GRUEWMARegressor
from utils import FEATURE_COLUMNS, N_FEATURES


class GRUEWMATest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = GRUEWMARegressor(hidden_size=8, dropout=0.2)
        self.features = torch.randn(2, 19, N_FEATURES)

    def test_deviations_match_recurrence(self):
        captured = []
        hook = self.model.gru.register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach())
        )
        self.model.eval()
        with torch.no_grad():
            predictions, state = self.model(self.features)
        hook.remove()
        self.assertEqual(self.model.gru.num_layers, 1)
        self.assertEqual(predictions.shape, (2, 19, 2))
        self.assertEqual(self.model.dropout.p, 0.2)
        torch.testing.assert_close(captured[0][..., :N_FEATURES], self.features)
        # Independent scalar reference checks feature selection and EWMA timing.
        for batch in range(2):
            for column, name in enumerate(EWMA_FEATURES):
                values = self.features[batch, :, FEATURE_COLUMNS.index(name)]
                average = float(values[0])
                expected = []
                for value in values.tolist():
                    average = (31 * average + 2 * value) / 33
                    expected.append(value - average)
                torch.testing.assert_close(
                    captured[0][batch, :, N_FEATURES + column],
                    torch.tensor(expected), atol=1e-6, rtol=1e-5,
                )
                self.assertAlmostEqual(float(state.average[batch, column]), average, places=6)

    def test_chunk_continuity_causality_and_reset(self):
        self.model.eval()
        with torch.no_grad():
            full, final_state = self.model(self.features)
            for chunk_size in (1, 7):
                state, pieces = None, []
                for chunk in self.features.split(chunk_size, dim=1):
                    prediction, state = self.model(chunk, state)
                    pieces.append(prediction)
                torch.testing.assert_close(torch.cat(pieces, dim=1), full)
                torch.testing.assert_close(state.hidden, final_state.hidden)
                torch.testing.assert_close(state.average, final_state.average)
            prefix, _ = self.model(self.features[:, :5])
            torch.testing.assert_close(prefix, full[:, :5])
            for batch in range(2):
                single, _ = self.model(self.features[batch:batch + 1], None)
                torch.testing.assert_close(single, full[batch:batch + 1])

    def test_backward_and_detached_state(self):
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters())
        features = self.features.clone().requires_grad_()
        state = None
        for chunk in features.split(10, dim=1):
            optimizer.zero_grad()
            predictions, state = self.model(chunk, state)
            predictions.square().mean().backward()
            for parameter in self.model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            optimizer.step()
            state = state.detach()
            self.assertFalse(state.hidden.requires_grad)
            self.assertFalse(state.average.requires_grad)


if __name__ == "__main__":
    unittest.main()
