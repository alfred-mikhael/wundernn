"""GRU architecture contracts for configurable heads and recurrent state."""

import unittest

import torch

from models.architectures.gru import GRURegressor
from models.feature_engineering import create_feature_engineering
from utils import N_FEATURES, TARGET_COLUMNS


class GRUStreamingTests(unittest.TestCase):
    def test_head_size_controls_the_readout_width(self):
        for head_size in (5, 17):
            with self.subTest(head_size=head_size):
                model = GRURegressor(
                    hidden_size=8,
                    num_layers=1,
                    dropout=0.0,
                    head_size=head_size,
                )
                self.assertEqual(model.head1.out_features, head_size)
                self.assertEqual(model.head2.in_features, head_size)
                output, _ = model(torch.zeros(2, 3, N_FEATURES))
                self.assertEqual(output.shape, (2, 3, len(TARGET_COLUMNS)))

    def test_streaming_matches_full_sequence_and_none_resets_state(self):
        torch.manual_seed(19)
        model = GRURegressor(
            hidden_size=8,
            num_layers=1,
            dropout=0.0,
            head_size=7,
            compute_features=create_feature_engineering(
                "ema_std", {"spans": [2, 5]}
            ),
        ).eval()
        features = torch.randn(2, 8, N_FEATURES)

        with torch.no_grad():
            expected, _ = model(features)
            state = None
            outputs = []
            start = 0
            for width in (3, 1, 4):
                output, state = model(features[:, start : start + width], state)
                outputs.append(output)
                start += width
            streamed = torch.cat(outputs, dim=1)
            reset, _ = model(features, None)

        torch.testing.assert_close(streamed, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(reset, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
