"""Small synthetic checks: python -m unittest models.test_tcn -v."""

import unittest

import torch

from models.tcn import TCNRegressor
from utils import N_FEATURES


class TCNTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = TCNRegressor(channels=8, num_blocks=3, kernel_size=3, dropout=0.1)
        self.features = torch.randn(2, 23, N_FEATURES)

    def test_defaults_and_shapes(self):
        model = TCNRegressor()
        self.assertEqual(model.receptive_field, 31)
        self.assertEqual(len(model.blocks), 4)
        self.assertEqual(model.input_projection.out_features, 64)
        model.eval()
        with torch.no_grad():
            predictions, state = model(torch.randn(2, 5, N_FEATURES))
        self.assertEqual(predictions.shape, (2, 5, 2))
        self.assertEqual([buffer.shape[-1] for buffer in state.buffers], [2, 4, 8, 16])

    def test_chunk_continuity_causality_and_reset(self):
        self.model.eval()
        with torch.no_grad():
            full, full_state = self.model(self.features)
            for chunk_size in (1, 7, 19):
                state, pieces = None, []
                for chunk in self.features.split(chunk_size, dim=1):
                    prediction, state = self.model(chunk, state)
                    pieces.append(prediction)
                torch.testing.assert_close(torch.cat(pieces, dim=1), full)
                for actual, expected in zip(state.buffers, full_state.buffers):
                    torch.testing.assert_close(actual, expected)
            prefix, _ = self.model(self.features[:, :9])
            torch.testing.assert_close(prefix, full[:, :9])
            for batch in range(len(self.features)):
                prediction, _ = self.model(self.features[batch : batch + 1])
                torch.testing.assert_close(prediction, full[batch : batch + 1])

    def test_backward_and_detached_state(self):
        self.model.train()
        state = None
        for chunk in self.features.split(11, dim=1):
            self.model.zero_grad(set_to_none=True)
            predictions, state = self.model(chunk, state)
            predictions.square().mean().backward()
            for parameter in self.model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            state = state.detach()
            self.assertTrue(all(not buffer.requires_grad for buffer in state.buffers))


if __name__ == "__main__":
    unittest.main()
