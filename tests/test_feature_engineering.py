"""Streaming contracts for causal feature engineering."""

import unittest

import torch

from models.feature_engineering import (
    compile_feature_engineering,
    create_feature_engineering,
)
from utils import N_FEATURES


class FeatureEngineeringStreamingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.features = torch.randn(2, 7, N_FEATURES)

    def assert_chunk_equivalent(self, name, parameters):
        feature = create_feature_engineering(name, parameters)
        expected, _ = feature(self.features)

        state = None
        outputs = []
        start = 0
        for width in (1, 2, 1, 3):
            output, state = feature(self.features[:, start : start + width], state)
            outputs.append(output)
            start += width

        self.assertEqual(start, self.features.shape[1])
        torch.testing.assert_close(
            torch.cat(outputs, dim=1),
            expected,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_registered_callbacks_match_full_and_chunked_execution(self):
        cases = (
            ("ewma", {"spans": [2, 5]}),
            ("ema_std", {"spans": [2, 5]}),
            (
                "combined",
                {
                    "components": [
                        {"name": "ewma", "parameters": {"spans": [3]}},
                        {"name": "ema_std", "parameters": {"spans": [2, 5]}},
                    ]
                },
            ),
        )
        for name, parameters in cases:
            with self.subTest(feature=name):
                self.assert_chunk_equivalent(name, parameters)

    @unittest.skipUnless(hasattr(torch, "compile"), "torch.compile is unavailable")
    def test_compiling_composed_callback_preserves_state_dict(self):
        parameters = {
            "components": [
                {"name": "ema_std", "parameters": {"spans": [2, 5]}},
                {
                    "name": "random_ema",
                    "parameters": {
                        "num_features": 8,
                        "min_half_life": 1.0,
                        "max_half_life": 8.0,
                        "seed": 11,
                    },
                },
            ]
        }
        feature = create_feature_engineering("combined", parameters)
        row = self.features[:, :1]
        expected, _ = feature(row)
        before = {name: tensor.clone() for name, tensor in feature.state_dict().items()}

        compiled = compile_feature_engineering(feature, backend="eager")

        self.assertIs(compiled, feature)
        self.assertEqual(tuple(compiled.state_dict()), tuple(before))
        for name, tensor in compiled.state_dict().items():
            torch.testing.assert_close(tensor, before[name])
        actual, state = compiled(row)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(len(state), 2)


if __name__ == "__main__":
    unittest.main()
