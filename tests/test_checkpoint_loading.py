"""Shared checkpoint-loader contracts, including explicit legacy configs."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from models.architectures.gru import GRURegressor
from models.config import CONFIG_SCHEMA_VERSION
from models.utils import MODELS_WITH_CONFIGURABLE_HEAD, load_model
from utils import FEATURE_COLUMNS, TARGET_COLUMNS


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIRECTORY = REPOSITORY_ROOT / "experiments"


def gru_config(head_size):
    return {
        "config_schema_version": CONFIG_SCHEMA_VERSION,
        "model": "gru",
        "hidden_size": 4,
        "layers": 1,
        "dropout": 0.0,
        "head_size": head_size,
        "normalize": False,
        "feature_engineering": "none",
        "feature_parameters": {},
        "features": list(FEATURE_COLUMNS),
        "targets": list(TARGET_COLUMNS),
    }


class CheckpointLoadingTests(unittest.TestCase):
    def test_legacy_sidecars_have_explicit_current_architecture_metadata(self):
        configs = sorted(RUNS_DIRECTORY.glob("*/config.json"))
        if not configs:
            self.skipTest("No legacy run configurations are available")
        for path in configs:
            with self.subTest(run=path.parent.name):
                config = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(
                    config.get("config_schema_version"), CONFIG_SCHEMA_VERSION
                )
                if config.get("model", "gru") in MODELS_WITH_CONFIGURABLE_HEAD:
                    head_size = config.get("head_size")
                    self.assertIs(type(head_size), int)
                    self.assertGreater(head_size, 0)

    def test_sidecar_config_is_authoritative_for_head_size(self):
        model = GRURegressor(
            hidden_size=4,
            num_layers=1,
            dropout=0.0,
            head_size=9,
        )
        embedded_config = gru_config(5)
        sidecar_config = gru_config(9)

        with tempfile.TemporaryDirectory() as directory:
            run_directory = Path(directory)
            checkpoint_path = run_directory / "best.pt"
            torch.save(
                {
                    "config": embedded_config,
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
            (run_directory / "config.json").write_text(
                json.dumps(sidecar_config), encoding="utf-8"
            )

            loaded = load_model(run_directory)

        self.assertEqual(loaded.path, checkpoint_path.resolve())
        self.assertEqual(loaded.config["head_size"], 9)
        self.assertEqual(loaded.model.head1.out_features, 9)

    def test_missing_head_size_is_rejected_without_weight_inference(self):
        model = GRURegressor(
            hidden_size=4,
            num_layers=1,
            dropout=0.0,
            head_size=9,
        )
        config = gru_config(9)
        del config["head_size"]
        checkpoint = {"config": config, "model_state_dict": model.state_dict()}

        with self.assertRaisesRegex(ValueError, "positive head_size"):
            load_model(checkpoint)

    def test_available_legacy_representatives_load_through_shared_path(self):
        representatives = (
            ("gru_2split_ema_std_small", "gru_split", 32),
            ("gru_split_ema_std_small_large_head", "gru_split", 64),
            ("mlp_ema", "mlp", None),
        )
        loaded_count = 0
        for run_name, model_name, head_size in representatives:
            run_directory = RUNS_DIRECTORY / run_name
            checkpoint_exists = any(
                (run_directory / filename).exists()
                for filename in ("best.pt", "last.pt")
            )
            if not (run_directory / "config.json").exists() or not checkpoint_exists:
                continue
            with self.subTest(run=run_name):
                loaded = load_model(run_directory)
                self.assertEqual(loaded.config["model"], model_name)
                self.assertEqual(loaded.config.get("head_size"), head_size)
                if head_size is not None:
                    self.assertEqual(loaded.model.head1.out_features, head_size)
                loaded_count += 1
        if loaded_count == 0:
            self.skipTest("No representative run artifacts are available")


if __name__ == "__main__":
    unittest.main()
