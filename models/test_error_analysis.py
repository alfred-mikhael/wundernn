"""Synthetic checks: python -m unittest models.test_error_analysis models.test_lightgbm -v.

Uses temporary synthetic data only; never opens project checkpoints or datasets.
"""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import pyarrow.parquet as pq
import torch

from models import error_analysis
from models.error_analysis import (
    Disagreements, Pearson, Scores, SequencePredictor, compare_validation,
    fit_residuals, load_predictor, paired_interval, residual_split,
    run_inference, prepare_residual_cache, sample_cached_residuals,
    CORRECTION_EXPERIMENTS, correction_feature_columns, sample_correction,
    sample_live_correction, validation_split, corrected_wp_metric,
)
from models.gru import GRURegressor
from models.tcn import TCNRegressor
from models.test_lightgbm import write_synthetic
from models.train_lightgbm import eligible_counts, sample_row_indices, sample_rows
from models import train_lightgbm
from utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, TARGET_COLUMNS, WARMUP, weighted_pearson


class SyntheticRegressor(torch.nn.Module):
    """Cheap causal model for exercising the real shared inference runner."""

    def __init__(self, mode="linear", bias=0.0):
        super().__init__()
        self.mode = mode
        self.batch_sizes = []
        self.head = torch.nn.Linear(2, 2)
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(2))
            if mode == "linear":
                self.head.weight.copy_(torch.diag(torch.tensor([0.5, -0.5])))
            elif mode == "constant":
                self.head.weight.zero_()
            self.head.bias.fill_(bias)

    def forward(self, raw, state=None):
        self.batch_sizes.append(len(raw))
        hidden = raw[..., :2]
        if self.mode == "cumulative":
            hidden = hidden.cumsum(dim=1)
            if state is not None:
                hidden = hidden + state
        return self.head(hidden), hidden[:, -1:]


class ErrorAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="wundernn-analysis-test-")
        cls.root = Path(cls.directory.name)
        cls.train, cls.valid = cls.root / "train.parquet", cls.root / "valid.parquet"
        write_synthetic(cls.train, 4, False)
        write_synthetic(cls.valid, 2, True)
        cls.counts = eligible_counts(cls.train, False, False)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_hidden_vectors_predictions_causality_and_sequence_reset(self):
        torch.manual_seed(8)
        raw = np.random.default_rng(8).normal(size=(37, len(FEATURE_COLUMNS))).astype(np.float32)
        targets = np.full((len(raw), 2), 3.0, dtype=np.float32)
        for model in (GRURegressor(8, 2, dropout=0.7), TCNRegressor(8, 3, dropout=0.7)):
            with self.subTest(model=type(model).__name__):
                predictor = SequencePredictor(model, "cpu", 7)
                predictions, hidden = predictor(raw)
                with torch.inference_mode():
                    expected, _ = model(torch.from_numpy(raw[None]))
                    from_hidden = model.head(torch.from_numpy(hidden))
                np.testing.assert_allclose(predictions, expected[0].numpy(), atol=2e-6)
                np.testing.assert_allclose(predictions, from_hidden.numpy(), atol=2e-6)
                changed = raw.copy()
                changed[15:] += 100
                changed_prediction, changed_hidden = predictor(changed)
                np.testing.assert_allclose(changed_prediction[:15], predictions[:15], atol=2e-6)
                np.testing.assert_allclose(changed_hidden[:15], hidden[:15], atol=2e-6)
                np.testing.assert_array_equal(predictor(raw)[0], predictions)
                features, residual = predictor.residual_features(raw, targets)
                np.testing.assert_array_equal(features[:, :len(FEATURE_COLUMNS)], raw)
                np.testing.assert_array_equal(features[:, len(FEATURE_COLUMNS):], hidden)
                np.testing.assert_array_equal(residual, np.clip(targets, -2, 2) - predictions)
                self.assertEqual(len(model.head._forward_pre_hooks), 0)

    def test_legacy_gru_checkpoint_configuration(self):
        model = GRURegressor(8, 2)
        path = self.root / "gru.pt"
        torch.save(dict(model_state_dict=model.state_dict(), epoch=3, config=dict(
            features=FEATURE_COLUMNS, targets=list(TARGET_COLUMNS), hidden_size=8, layers=2)), path)
        predictor, metadata = load_predictor(path, "gru", "cpu", 16)
        self.assertEqual(metadata["epoch"], 3)
        self.assertEqual(predictor.model.head.in_features, 8)
        with self.assertRaisesRegex(ValueError, "Expected a tcn"):
            load_predictor(path, "tcn", "cpu", 16)

    def test_batched_inference_matches_independent_sequences_and_resets_state(self):
        torch.manual_seed(15)
        raw = np.random.default_rng(15).normal(size=(3, 37, len(FEATURE_COLUMNS))).astype(np.float32)
        targets = np.ones((3, 37, 2), dtype=np.float32)
        for model in (GRURegressor(8, 2), TCNRegressor(8, 3)):
            with self.subTest(model=type(model).__name__):
                predictor = SequencePredictor(model, "cpu", 7)
                predictions, hidden = predictor(raw)
                for index in range(len(raw)):
                    independent, state = predictor(raw[index])
                    np.testing.assert_allclose(predictions[index], independent, rtol=1e-5, atol=2e-6)
                    np.testing.assert_allclose(hidden[index], state, rtol=1e-5, atol=2e-6)
                changed = raw.copy()
                changed[1] += 100
                altered, altered_hidden = predictor(changed)
                np.testing.assert_allclose(altered[[0, 2]], predictions[[0, 2]], atol=2e-6)
                np.testing.assert_allclose(altered_hidden[[0, 2]], hidden[[0, 2]], atol=2e-6)
                features, residuals = predictor.residual_features(raw, targets)
                np.testing.assert_array_equal(features[..., :len(FEATURE_COLUMNS)], raw)
                np.testing.assert_allclose(features[..., len(FEATURE_COLUMNS):], hidden, atol=2e-6)
                np.testing.assert_allclose(residuals, np.clip(targets, -2, 2) - predictions, atol=2e-6)
                # A final short batch must start with fresh state.
                short, short_hidden = predictor(raw[-1:])
                np.testing.assert_allclose(short[0], predictions[-1], rtol=1e-5, atol=2e-6)
                np.testing.assert_allclose(short_hidden[0], hidden[-1], rtol=1e-5, atol=2e-6)
                self.assertEqual(len(model.head._forward_pre_hooks), 0)

    def test_shared_epoch_runner_preserves_ids_masks_and_partial_final_batch(self):
        args = SimpleNamespace(inference_batch_size=3, chunk_size=1024, no_progress=True)
        predictor = SequencePredictor(SyntheticRegressor(), "cpu", args.chunk_size)
        batches = []

        def consume(groups, ids, raw, targets, masks, outputs, hidden):
            batches.append((groups, ids, raw.shape, targets.shape, masks.copy()))
            np.testing.assert_allclose(outputs["test"],
                                       np.stack((raw[..., 0] * 0.5, raw[..., 1] * -0.5), axis=-1), atol=1e-6)
            np.testing.assert_array_equal(hidden["test"], raw[..., :2])

        run_inference({"test": predictor}, self.train, args, False, consume, "Test")
        self.assertEqual([batch[0] for batch in batches], [[0, 1, 2], [3]])
        for groups, ids, raw_shape, target_shape, masks in batches:
            np.testing.assert_array_equal(ids, groups)
            self.assertEqual(raw_shape, (len(groups), SEQUENCE_LENGTH, len(FEATURE_COLUMNS)))
            self.assertEqual(target_shape, (len(groups), SEQUENCE_LENGTH, 2))
            self.assertFalse(masks[:, :WARMUP].any())
            self.assertTrue(masks[:, WARMUP:].all())
        batches.clear()
        run_inference({"test": predictor}, self.valid, args, True, consume, "Test")
        np.testing.assert_array_equal(batches[0][1], [100, 101])
        steps = np.arange(SEQUENCE_LENGTH)
        expected = (steps >= WARMUP) & (steps % 3 == 0)
        for mask in batches[0][-1]:
            np.testing.assert_array_equal(mask, expected)

    def test_pooled_pearson_and_undefined_constant(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(100, 2))
        x[50:] += 10
        y = 2 * x + rng.normal(size=x.shape)
        correlation = Pearson()
        for a, b in zip(np.array_split(x, 7), np.array_split(y, 7)):
            correlation.add(a, b)
        for side, target in enumerate(TARGET_COLUMNS):
            self.assertAlmostEqual(correlation.result()[target], np.corrcoef(x[:, side], y[:, side])[0, 1])
        constant = Pearson()
        constant.add(np.ones((4, 2)), np.zeros((4, 2)))
        self.assertEqual(constant.result(), dict(t0=None, t1=None))

    def test_scoring_masks_and_global_not_average_sequence_wp(self):
        rng = np.random.default_rng(4)
        scores = Scores()
        labels, predictions = [], []
        for shift in (0.0, 2.0):
            y = rng.normal(size=(SEQUENCE_LENGTH, 2)).astype(np.float32) + shift
            p = 0.4 * y + rng.normal(size=y.shape).astype(np.float32)
            mask = (np.arange(SEQUENCE_LENGTH) >= WARMUP) & (np.arange(SEQUENCE_LENGTH) % 3 == 0)
            labels.append(y[mask].copy())
            predictions.append(p[mask].copy())
            y[~mask], p[~mask] = 10000, -10000
            scores.add(y, p, mask)
        y, p = np.concatenate(labels), np.concatenate(predictions)
        result = scores.result()
        self.assertEqual(result["rows"], len(y))
        for side, target in enumerate(TARGET_COLUMNS):
            self.assertAlmostEqual(result[f"{target}_wp"], weighted_pearson(y[:, side], p[:, side]))
            self.assertAlmostEqual(result[f"{target}_mse"], np.square(y[:, side].astype(float) - p[:, side]).mean())
            self.assertAlmostEqual(result[f"{target}_bias"], (y[:, side].astype(float) - p[:, side]).mean())

    def test_top_disagreements_are_global_target_specific_and_masked(self):
        rng = np.random.default_rng(7)
        tracker = Disagreements(3)
        expected = {"prediction": [[], []], "error": [[], []]}
        for group in range(3):
            y, a, b = [rng.normal(size=(20, 2)) for _ in range(3)]
            mask = np.arange(20) % 2 == 0
            a[~mask] = 1e9
            tracker.add(group, group + 100, y, a, b, mask)
            for side in range(2):
                for step in np.flatnonzero(mask):
                    expected["prediction"][side].append((abs(a[step, side] - b[step, side]), group, step))
                    expected["error"][side].append((abs((y[step, side] - a[step, side])**2 -
                                                         (y[step, side] - b[step, side])**2), group, step))
        for kind in expected:
            rows = tracker.rows(kind)
            self.assertEqual(len(rows), 6)
            for side, target in enumerate(TARGET_COLUMNS):
                actual = [(row["row_group"], row["step_in_seq"]) for row in rows if row["target"] == target]
                wanted = [(group, step) for _, group, step in sorted(expected[kind][side], reverse=True)[:3]]
                self.assertEqual(actual, wanted)

    def test_random_training_rows_reproducibility_no_duplicates_and_warmup(self):
        x, y, metadata = sample_rows(self.train, self.counts, 503, 19, False, False)
        repeat_x, repeat_y, repeat = sample_rows(self.train, self.counts, 503, 19, False, False)
        np.testing.assert_array_equal(x, repeat_x)
        np.testing.assert_array_equal(y, repeat_y)
        self.assertEqual(metadata, repeat)
        ids = x[:, FEATURE_COLUMNS.index("a7")].astype(np.int64)
        self.assertEqual(len(np.unique(ids)), 503)
        self.assertTrue(np.all(ids % SEQUENCE_LENGTH >= WARMUP))
        self.assertEqual(len(metadata["row_group_counts"]), 4)
        self.assertLess(np.abs(y).max(), 1000)
        other, _, _ = sample_rows(self.train, self.counts, 503, 20, False, False)
        self.assertFalse(np.array_equal(x, other))

    def test_lightgbm_cli_row_budget_and_legacy_alias(self):
        for option, value, expected in (("--train-rows", "321", 321),
                                        ("--train-sequences", "2", 2 * (SEQUENCE_LENGTH - WARMUP))):
            with mock.patch("sys.argv", ["train_lightgbm", option, value]), \
                    mock.patch.object(train_lightgbm, "fit") as fit:
                train_lightgbm.main()
                self.assertEqual(fit.call_args.args[0].train_rows, expected)
                self.assertEqual(fit.call_args.args[0].sequences_per_stage, 500)
        with mock.patch("sys.argv", ["train_lightgbm"]), \
                mock.patch.object(train_lightgbm, "fit") as fit:
            train_lightgbm.main()
            self.assertEqual(fit.call_args.args[0].train_rows, 2_000_000)
            self.assertEqual(fit.call_args.args[0].sequences_per_stage, 500)

    def test_sequence_subset_has_exact_default_budget_and_excludes_zero_counts(self):
        counts = np.full(10_607, SEQUENCE_LENGTH - WARMUP, dtype=np.int64)
        counts[:20] = 0
        selected = list(sample_row_indices(counts, 2_000_000, 42, sequence_limit=500))
        self.assertEqual(len(selected), 500)
        self.assertEqual(len(set(group for group, _ in selected)), 500)
        for group, indices in selected:
            self.assertGreaterEqual(group, 20)
            self.assertEqual(len(indices), 4000)
            self.assertTrue(np.all(np.diff(indices) > 0))
            self.assertGreaterEqual(indices[0], 0)
            self.assertLess(indices[-1], counts[group])

    def test_sequence_subset_reads_only_selected_groups_and_is_reproducible(self):
        with mock.patch.object(train_lightgbm, "read_sequence", wraps=train_lightgbm.read_sequence) as read:
            x, y, metadata = sample_rows(self.train, self.counts, 503, 19, False, False, sequence_limit=2)
        self.assertEqual(read.call_count, 2)
        self.assertEqual(len(metadata["row_group_counts"]), 2)
        self.assertEqual(sorted(count for _, count in metadata["row_group_counts"]), [251, 252])
        self.assertEqual([call.args[1] for call in read.call_args_list],
                         [group for group, _ in metadata["row_group_counts"]])
        repeat_x, repeat_y, repeat = sample_rows(self.train, self.counts, 503, 19, False, False, sequence_limit=2)
        np.testing.assert_array_equal(x, repeat_x)
        np.testing.assert_array_equal(y, repeat_y)
        self.assertEqual(metadata, repeat)
        ids = x[:, FEATURE_COLUMNS.index("a7")].astype(np.int64)
        self.assertEqual(len(np.unique(ids)), 503)
        self.assertTrue(np.all(ids % SEQUENCE_LENGTH >= WARMUP))
        selections = {tuple(group for group, _ in sample_row_indices(self.counts, 503, seed, sequence_limit=2))
                      for seed in range(6)}
        self.assertGreater(len(selections), 1)

    def test_sequence_subset_small_populations_and_row_budgets(self):
        selected = list(sample_row_indices(np.array([3, 0, 5]), 100, 2, sequence_limit=500))
        self.assertEqual([(group, len(rows)) for group, rows in selected], [(0, 3), (2, 5)])
        selected = list(sample_row_indices(np.full(10, 20), 3, 2, sequence_limit=500))
        self.assertEqual(len(selected), 3)
        self.assertTrue(all(len(rows) == 1 for _, rows in selected))

    def test_transform_gets_full_causal_context_before_sampling_and_excludes_holdout(self):
        fitting, holdout = residual_split(self.counts, 1, 6)
        self.assertFalse(set(fitting) & set(holdout))
        counts = self.counts.copy()
        counts[holdout] = 0
        visited = []

        def transform(raw, targets):
            self.assertEqual(len(raw), SEQUENCE_LENGTH)
            visited.append(int(raw[0, FEATURE_COLUMNS.index("a7")]) // SEQUENCE_LENGTH)
            hidden = np.cumsum(raw[:, 0], dtype=np.float64).astype(np.float32)
            return np.column_stack((raw, hidden)), targets - 5.0

        x, residual, metadata = sample_rows(
            self.train, counts, 311, 7, False, False,
            transform=transform, feature_columns=FEATURE_COLUMNS + ["hidden_0"])
        self.assertEqual(sorted(visited), fitting.tolist())
        self.assertFalse(set(group for group, _ in metadata["row_group_counts"]) & set(holdout))
        with pq.ParquetFile(self.train) as parquet:
            for group in fitting:
                table = parquet.read_row_group(int(group))
                ids = x[:, FEATURE_COLUMNS.index("a7")].astype(np.int64)
                selected = ids // SEQUENCE_LENGTH == group
                steps = ids[selected] % SEQUENCE_LENGTH
                expected = np.cumsum(table[FEATURE_COLUMNS[0]].to_numpy(), dtype=np.float64).astype(np.float32)
                np.testing.assert_array_equal(x[selected, -1], expected[steps])
                labels = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS])
                np.testing.assert_array_equal(residual[selected], labels[steps] - 5.0)
        with self.assertRaises(ValueError):
            residual_split(self.counts, len(self.counts), 7)

    def test_three_corrections_use_clipped_residuals_and_original_target_weights(self):
        predictors = {name: SequencePredictor(SyntheticRegressor("constant", bias=bias), "cpu", 1024)
                      for name, bias in (("tcn", 4.0), ("gru", 6.0))}
        output = self.root / "residual_fit"
        output.mkdir()
        args = SimpleNamespace(
            output=output, train=self.train, validation=self.valid,
            cache_dir=self.root / "fit_cache", inference_batch_size=3, chunk_size=1024,
            holdout_rows=100, train_rows=400, sequences_per_stage=2, seed=5, no_progress=True,
            learning_rate=0.1, num_leaves=3, min_data_in_leaf=5, threads=1,
            stages=2, rounds_per_stage=3, patience=100, min_delta=0.0,
        )
        valid_counts = eligible_counts(self.valid, True, False)
        evaluation, holdout = validation_split(valid_counts, args.seed)
        paths = {name: prepare_residual_cache(predictor, name, args, self.counts)
                 for name, predictor in predictors.items()}
        tuning_counts = np.zeros_like(valid_counts)
        tuning_counts[holdout] = valid_counts[holdout]
        manifests = []
        stage_manifests = {}
        for experiment in CORRECTION_EXPERIMENTS:
            scoring_cache = {}
            x, y, weights, manifest = sample_live_correction(
                predictors, experiment, args, tuning_counts, args.holdout_rows, args.seed, validation=True,
                scoring_cache=scoring_cache)
            np.testing.assert_array_equal(scoring_cache["ensemble"], np.full_like(y, 5))
            np.testing.assert_array_equal(np.abs(scoring_cache["targets"]), weights)
            np.testing.assert_allclose(scoring_cache["targets"] - scoring_cache["ensemble"], y, atol=5e-7)
            self.assertEqual(manifest["mask"], "need_prediction AND is_scored")
            self.assertFalse(set(group for group, _ in manifest["row_group_counts"]) & set(evaluation))
            self.assertEqual(x.shape[1], len(correction_feature_columns(predictors, experiment)))
            np.testing.assert_array_equal(x[:, :4], np.tile([4, 4, 6, 6], (len(x), 1)))
            np.testing.assert_allclose(weights, np.abs(y + 5), atol=3e-7)
            self.assertTrue(np.all(y < -2))  # Residuals themselves must not be clipped.
            if experiment != "predictions":
                clipped = np.clip(np.column_stack((x[:, 4] * 0.5, x[:, 5] * -0.5)), -2, 2)
                np.testing.assert_allclose(y, clipped - 5, atol=5e-7)
                np.testing.assert_array_equal(weights, np.abs(clipped))
            if experiment == "predictions_features_hidden":
                np.testing.assert_array_equal(x[:, -4:], np.tile(x[:, 4:6], (1, 2)))
            manifests.append(manifest)
            fitting_paths = {} if experiment == "predictions_features" else paths
            boosters, report = fit_residuals(predictors, experiment, args, self.counts, tuning_counts, fitting_paths)
            directory = output / f"residual_{experiment}"
            config = json.loads((directory / "config.json").read_text())
            self.assertEqual(config["no_cache"], not bool(fitting_paths))
            self.assertEqual(config["holdout_file"], str(self.valid.resolve()))
            self.assertEqual(config["fitting_row_groups"], list(range(len(self.counts))))
            with (directory / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            for side, (target, booster) in enumerate(zip(TARGET_COLUMNS, boosters)):
                rows = [row for row in history if row["target"] == target]
                self.assertAlmostEqual(report["targets"][target]["best_score"],
                                       max(float(row["validation_tuning_corrected_wp"]) for row in rows))
                self.assertEqual(rows[0]["iteration"], "0")
                self.assertEqual(rows[0]["training_weighted_mse"], "")
                self.assertAlmostEqual(float(rows[0]["validation_tuning_weighted_mse"]),
                                       np.average(y[:, side].astype(np.float64)**2, weights=weights[:, side]))
                for row in rows[1:]:
                    self.assertTrue(np.isfinite(float(row["training_weighted_mse"])))
                    self.assertTrue(np.isfinite(float(row["validation_tuning_weighted_mse"])))
                self.assertEqual(booster.current_iteration() if booster is not None else 0,
                                 report["targets"][target]["best_iteration"])
                predicted = booster.predict(x).astype(np.float32) if booster is not None else np.zeros(len(x), np.float32)
                expected = weighted_pearson(scoring_cache["targets"][:, side],
                                            scoring_cache["ensemble"][:, side] + predicted)
                self.assertAlmostEqual(report["targets"][target]["best_score"], expected, places=6)
                if booster is not None:
                    best_iteration = report["targets"][target]["best_iteration"]
                    best_row = next(row for row in rows if int(row["iteration"]) == best_iteration)
                    self.assertAlmostEqual(float(best_row["validation_tuning_weighted_mse"]),
                                           np.average((booster.predict(x) - y[:, side])**2,
                                                      weights=weights[:, side]), places=6)
                    best_stage = (best_iteration - 1) // args.rounds_per_stage + 1
                    train_x, train_y, train_w, _ = sample_correction(
                        predictors, fitting_paths, experiment, args, self.counts, args.train_rows,
                        args.seed + best_stage, sequence_limit=args.sequences_per_stage)
                    self.assertAlmostEqual(float(best_row["training_weighted_mse"]),
                                           np.average((booster.predict(train_x) - train_y[:, side])**2,
                                                      weights=train_w[:, side]), places=6)
                if experiment == "predictions":
                    # Constant predictions cannot improve WP; retain zero correction.
                    self.assertIsNone(booster)
                    self.assertIn(target, report["zero_correction_targets"])
                    self.assertFalse((directory / f"{target}.txt").exists())
            for stage in (1, 2):
                manifest = json.loads((directory / f"sample_stage_{stage:03d}.json").read_text())
                self.assertEqual(manifest["rows"], 400)
                self.assertEqual(len(manifest["row_group_counts"]), 2)
                self.assertTrue(all(count == 200 for _, count in manifest["row_group_counts"]))
                self.assertEqual(manifest["mask"], "need_prediction")
                if stage in stage_manifests:
                    self.assertEqual(manifest, stage_manifests[stage])
                else:
                    stage_manifests[stage] = manifest
        self.assertEqual(manifests[0], manifests[1])
        self.assertEqual(manifests[1], manifests[2])
        self.assertNotEqual(stage_manifests[1]["row_selection_sha256"],
                            stage_manifests[2]["row_selection_sha256"])

    def test_default_cli_runs_three_corrections_and_skip_does_not_read_training(self):
        cases = [(False, None), (False, "--no-cache"), (False, "--cache"),
                 (True, None), (True, "--cache")]
        for index, (skip, cache_option) in enumerate(cases):
            output = self.root / f"cli_{index}"
            arguments = ["error_analysis", "--output", str(output), "--train", str(self.train),
                         "--validation", str(self.valid), "--device", "cpu"]
            if skip:
                arguments.append("--skip-residuals")
            if cache_option:
                arguments.append(cache_option)
            with mock.patch("sys.argv", arguments), \
                    mock.patch.object(error_analysis, "load_predictor", return_value=(object(), {})), \
                    mock.patch.object(error_analysis, "eligible_counts", return_value=self.counts) as count, \
                    mock.patch.object(error_analysis, "prepare_residual_cache", return_value=self.root / "cache.parquet") as cache, \
                    mock.patch.object(error_analysis, "fit_residuals", return_value=([], {})) as fit, \
                    mock.patch.object(error_analysis, "compare_validation", return_value={}) as compare:
                error_analysis.main()
                self.assertEqual(count.call_count, 1 if skip else 2)
                self.assertEqual(count.call_args_list[0].args[:2], (self.valid, True))
                if not skip:
                    self.assertEqual(count.call_args_list[1].args[:2], (self.train, False))
                use_cache = not skip and cache_option == "--cache"
                self.assertEqual(cache.call_count, 2 if use_cache else 0)
                for call in fit.call_args_list:
                    self.assertEqual(bool(call.args[-1]), use_cache)
                config = json.loads((output / "config.json").read_text())
                self.assertEqual(config["no_cache"], cache_option != "--cache")
                split = config["validation_split"]
                self.assertFalse(set(split["tuning_row_groups"]) & set(split["evaluation_row_groups"]))
                self.assertEqual(compare.call_args.kwargs["evaluation_groups"], split["evaluation_row_groups"])
                self.assertIsNone(split["tuning_row_limit"])
                for call in fit.call_args_list:
                    self.assertEqual(np.flatnonzero(call.args[-2]).tolist(), split["tuning_row_groups"])
                self.assertEqual([call.args[1] for call in fit.call_args_list],
                                 [] if skip else list(CORRECTION_EXPERIMENTS))
                self.assertEqual(list(compare.call_args.args[1]),
                                 [] if skip else list(CORRECTION_EXPERIMENTS))

    def test_validation_split_is_disjoint_reproducible_and_by_sequence(self):
        counts = np.arange(1, 1874)
        evaluation, tuning = validation_split(counts, 42)
        self.assertEqual(len(tuning), 375)
        self.assertEqual(len(evaluation), 1498)
        self.assertFalse(set(evaluation) & set(tuning))
        self.assertEqual(sorted([*evaluation, *tuning]), list(range(len(counts))))
        again = validation_split(counts, 42)
        np.testing.assert_array_equal(tuning, again[1])
        self.assertFalse(np.array_equal(tuning, validation_split(counts, 43)[1]))
        with self.assertRaisesRegex(ValueError, "at least two"):
            validation_split(np.array([0, 1, 0]), 42)

    def test_tuning_reads_only_its_validation_partition_and_scored_rows(self):
        args = SimpleNamespace(train=self.root / "must_not_read_train.parquet", validation=self.valid,
                               no_progress=True, inference_batch_size=2, chunk_size=1024)
        predictors = {name: SequencePredictor(SyntheticRegressor(), "cpu", 1024) for name in ("tcn", "gru")}
        counts = eligible_counts(self.valid, True, False)
        evaluation, tuning = validation_split(counts, 42)
        counts[evaluation] = 0
        original_read = pq.ParquetFile.read_row_group
        visited = []

        def read_tuning(parquet, group, *read_args, **read_kwargs):
            self.assertIn(group, tuning)
            visited.append(group)
            return original_read(parquet, group, *read_args, **read_kwargs)

        with mock.patch.object(pq.ParquetFile, "read_row_group", autospec=True, side_effect=read_tuning):
            x, residuals, weights, manifest = sample_live_correction(
                predictors, "predictions_features", args, counts, int(counts.sum()), 42, validation=True)
        self.assertEqual(set(visited), set(tuning))
        steps = x[:, 4 + FEATURE_COLUMNS.index("a7")].astype(int) % SEQUENCE_LENGTH
        self.assertTrue(np.all(steps >= WARMUP))
        self.assertTrue(np.all(steps % 3 == 0))
        self.assertEqual(len(x), int(counts.sum()))
        np.testing.assert_array_equal(weights, np.abs(np.clip(x[:, :2], -2, 2)))
        np.testing.assert_array_equal(residuals, np.clip(x[:, :2], -2, 2) - x[:, :2])
        self.assertEqual(manifest["mask"], "need_prediction AND is_scored")

    def test_live_samples_match_caches_and_read_only_selected_sequences(self):
        args = SimpleNamespace(train=self.train, cache_dir=self.root / "live_reference_cache",
                               no_progress=True, inference_batch_size=2, chunk_size=1024)
        predictors = {name: SequencePredictor(SyntheticRegressor("cumulative", bias=bias), "cpu", 1024)
                      for name, bias in (("tcn", 0.0), ("gru", 1.0))}
        paths = {name: prepare_residual_cache(predictor, name, args, self.counts)
                 for name, predictor in predictors.items()}
        args.cache_dir = self.root / "must_not_create_cache"
        counts = self.counts.copy()
        counts[1] = 0  # Excluded holdout sequence must never be read.
        original_read = pq.ParquetFile.read_row_group
        for experiment in CORRECTION_EXPERIMENTS:
            for limit in (None, 2):
                expected = sample_correction(predictors, paths, experiment, args, counts, 101, 7,
                                             sequence_limit=limit)
                selected_groups = [group for group, _ in expected[-1]["row_group_counts"]]
                visited = []

                def read_selected(parquet, group, *read_args, **read_kwargs):
                    self.assertIn(group, selected_groups)
                    visited.append(group)
                    return original_read(parquet, group, *read_args, **read_kwargs)

                with mock.patch.object(pq.ParquetFile, "read_row_group", autospec=True, side_effect=read_selected), \
                        mock.patch.object(error_analysis, "prepare_residual_cache", side_effect=AssertionError("cache write")):
                    actual = sample_correction(predictors, {}, experiment, args, counts, 101, 7,
                                               sequence_limit=limit)
                self.assertEqual(set(visited), set(selected_groups))
                for actual_values, expected_values in zip(actual[:3], expected[:3]):
                    np.testing.assert_allclose(actual_values, expected_values, rtol=1e-6, atol=1e-6)
                self.assertEqual(actual[-1], expected[-1])
                self.assertFalse(args.cache_dir.exists())

    def test_parquet_cache_matches_direct_samples_and_avoids_repeat_inference(self):
        args = SimpleNamespace(train=self.train, cache_dir=self.root / "cache",
                               holdout_rows=83, train_rows=199, sequences_per_stage=2,
                               stages=3, seed=91, no_progress=True, inference_batch_size=3, chunk_size=1024)
        fitting, holdout = residual_split(self.counts, 1, args.seed)
        fitting_counts, holdout_counts = np.zeros_like(self.counts), np.zeros_like(self.counts)
        fitting_counts[fitting], holdout_counts[holdout] = self.counts[fitting], self.counts[holdout]
        predictor = SequencePredictor(SyntheticRegressor("cumulative"), "cpu", args.chunk_size)
        path = prepare_residual_cache(predictor, "test", args, self.counts)
        chunks = (SEQUENCE_LENGTH + args.chunk_size - 1) // args.chunk_size
        self.assertEqual(predictor.model.batch_sizes, [3] * chunks + [1] * chunks)
        with pq.ParquetFile(path) as parquet:
            self.assertEqual(parquet.metadata.num_rows, int(self.counts.sum()))
            self.assertIn("original_state", parquet.schema_arrow.names)
            self.assertIn("hidden_state", parquet.schema_arrow.names)
            for group in range(parquet.num_row_groups):
                table = parquet.read_row_group(group)
                self.assertEqual(table.num_rows, self.counts[group])
                self.assertTrue(np.all(table["step_in_seq"].to_numpy() >= WARMUP))
                with pq.ParquetFile(self.train) as source:
                    targets = source.read_row_group(group, columns=list(TARGET_COLUMNS))
                for target in TARGET_COLUMNS:
                    clipped = np.clip(targets[target].to_numpy()[WARMUP:], -2, 2)
                    np.testing.assert_array_equal(table[f"weight_{target}"].to_numpy(), np.abs(clipped))
                    np.testing.assert_array_equal(table[f"residual_{target}"].to_numpy(),
                                                  clipped - table[f"prediction_{target}"].to_numpy())
        samples = [(holdout_counts, args.holdout_rows, args.seed, None)]
        samples.extend((fitting_counts, args.train_rows, args.seed + stage, args.sequences_per_stage)
                       for stage in range(1, args.stages + 1))
        for counts, limit, seed, sequence_limit in samples:
            reference = SequencePredictor(SyntheticRegressor("cumulative"), "cpu", args.chunk_size)
            expected_x, expected_y, expected_manifest = sample_rows(
                self.train, counts, limit, seed, False, False,
                transform=reference.residual_features, feature_columns=predictor.feature_columns,
                sequence_limit=sequence_limit)
            # The training source is not needed to sample the complete cache.
            cache_only_args = SimpleNamespace(**{**vars(args), "train": self.root / "missing.parquet"})
            with mock.patch.object(train_lightgbm, "read_sequence", side_effect=AssertionError("source read")):
                actual_x, actual_y, actual_manifest = sample_cached_residuals(
                    path, predictor, cache_only_args, counts, limit, seed, sequence_limit=sequence_limit)
            np.testing.assert_array_equal(actual_x, expected_x)
            np.testing.assert_array_equal(actual_y, expected_y)
            self.assertEqual(actual_manifest, expected_manifest)
        with mock.patch.object(predictor.model, "forward", side_effect=AssertionError("cache miss")):
            self.assertEqual(prepare_residual_cache(predictor, "test", args, self.counts), path)
            sample_cached_residuals(path, predictor, args, fitting_counts, args.train_rows, args.seed + 1,
                                    sequence_limit=args.sequences_per_stage)
            changed_args = SimpleNamespace(**{**vars(args), "stages": 30, "train_rows": 503,
                                              "seed": 123, "sequences_per_stage": 1, "holdout_rows": 200,
                                              "inference_batch_size": 1})
            self.assertEqual(prepare_residual_cache(predictor, "test", changed_args, self.counts), path)
            # Previously unplanned rows, and different holdout sequences, are available.
            new_fitting, new_holdout = residual_split(self.counts, 2, changed_args.seed)
            for groups in (new_fitting, new_holdout):
                counts = np.zeros_like(self.counts)
                counts[groups] = self.counts[groups]
                x, _, manifest = sample_cached_residuals(
                    path, predictor, changed_args, counts, changed_args.train_rows,
                    changed_args.seed, sequence_limit=changed_args.sequences_per_stage)
                self.assertEqual(len(x), 503)
                self.assertTrue(all(group in groups for group, _ in manifest["row_group_counts"]))
        self.assertEqual(predictor.model.batch_sizes, [3] * chunks + [1] * chunks)
        with torch.no_grad():
            predictor.model.head.bias.add_(1)
        changed = prepare_residual_cache(predictor, "test", args, self.counts)
        self.assertNotEqual(changed, path)

    def test_interrupted_cache_is_not_published(self):
        predictor = SimpleNamespace(feature_columns=FEATURE_COLUMNS + ["hidden_0"],
                                    cache_identity=lambda: dict(model="broken"),
                                    residual_features=mock.Mock(side_effect=RuntimeError("interrupted")))
        args = SimpleNamespace(train=self.train, cache_dir=self.root / "broken_cache", no_progress=True,
                               inference_batch_size=3)
        with mock.patch("models.error_analysis.run_inference", side_effect=RuntimeError("interrupted")), \
                self.assertRaisesRegex(RuntimeError, "interrupted"):
            prepare_residual_cache(predictor, "broken", args, self.counts)
        self.assertEqual(list(args.cache_dir.iterdir()), [])

    def test_validation_report_corrected_metrics_and_position_counts(self):
        class Correction:
            def predict(self, features, num_threads):
                return np.full(len(features), -0.75)

        output = self.root / "comparison"
        output.mkdir()
        args = SimpleNamespace(output=output, validation=self.valid, position_bin_size=5000,
                               top_k=3, threads=1, no_progress=True, seed=8, bootstrap_replicates=20,
                               inference_batch_size=2, chunk_size=1024)
        predictors = {name: SequencePredictor(SyntheticRegressor(bias=bias), "cpu", args.chunk_size)
                      for name, bias in (("tcn", 0.5), ("gru", 1.0))}
        corrections = {name: [Correction(), Correction()] for name in CORRECTION_EXPERIMENTS}
        corrections["predictions"] = [None, Correction()]
        report = compare_validation(predictors, corrections, args, evaluation_groups=[1])
        chunks = (SEQUENCE_LENGTH + args.chunk_size - 1) // args.chunk_size
        self.assertTrue(all(predictor.model.batch_sizes == [1] * chunks for predictor in predictors.values()))
        self.assertAlmostEqual(report["metrics"]["tcn"]["mse"], 0.25, places=6)
        self.assertAlmostEqual(report["metrics"]["gru"]["mse"], 1.0, places=6)
        self.assertAlmostEqual(report["metrics"]["ensemble"]["mse"], 0.75**2, places=6)
        for name in CORRECTION_EXPERIMENTS:
            metrics = report["metrics"][f"{name}_corrected"]
            self.assertLess(metrics["t1_mse"], 1e-12)
            if name == "predictions":
                self.assertEqual(metrics["t0_mse"], report["metrics"]["ensemble"]["t0_mse"])
                self.assertEqual(metrics["t0_wp"], report["metrics"]["ensemble"]["t0_wp"])
            else:
                self.assertLess(metrics["mse"], 1e-12)
            self.assertEqual(report["residual_generalization"][name]["baseline"], "ensemble")
            self.assertAlmostEqual(report["residual_generalization"][name]["validation_wp_improvement"]["weighted_pearson"],
                                   report["metrics"][f"{name}_corrected"]["weighted_pearson"] -
                                   report["metrics"]["ensemble"]["weighted_pearson"])
        self.assertAlmostEqual(report["prediction_correlations"]["raw_predictions"]["t0"], 1.0)
        self.assertEqual(report["late_minus_early"]["tcn"]["t0"]["mse"]["sequences"], 1)
        with (output / "sequence_metrics.csv").open() as stream:
            sequences = list(csv.DictReader(stream))
        self.assertEqual([int(row["row_group"]) for row in sequences], [1])
        for filename in ("top_prediction_disagreements.csv", "top_error_disagreements.csv"):
            with (output / filename).open() as stream:
                self.assertTrue(all(int(row["row_group"]) == 1 for row in csv.DictReader(stream)))
        with (output / "position_metrics.csv").open() as stream:
            positions = list(csv.DictReader(stream))
        count = sum(int(row["rows"]) for row in positions if row["model"] == "tcn")
        self.assertEqual(count, report["metrics"]["tcn"]["rows"])
        self.assertTrue((output / "position_metrics.png").is_file())
        json.dumps(report, allow_nan=False)

    def test_paired_intervals_handle_empty_single_and_constant_differences(self):
        self.assertEqual(paired_interval([], 1, 20), dict(sequences=0, mean=None, ci95=None))
        self.assertIsNone(paired_interval([3.0], 1, 20)["ci95"])
        self.assertEqual(paired_interval([2.0] * 5, 1, 20)["ci95"], [2.0, 2.0])

    def test_corrected_wp_uses_cached_full_prediction_and_official_clipping(self):
        targets = np.array([-3, -1, 0.2, 0.7, 4], np.float32)
        ensemble = np.array([-4, 0.5, -0.3, 1, 3], np.float32)
        correction = np.array([2, -1, 0.6, -0.2, -0.5], np.float64)
        metric = corrected_wp_metric(targets, ensemble)
        with mock.patch.object(error_analysis, "run_inference", side_effect=AssertionError("repeated inference")):
            name, score, higher = metric(correction, None)
            baseline = metric(np.zeros_like(correction), None)[1]
        self.assertEqual(name, "corrected_wp")
        self.assertTrue(higher)
        self.assertEqual(score, weighted_pearson(targets, ensemble + correction.astype(np.float32)))
        self.assertEqual(baseline, weighted_pearson(targets, ensemble))
        self.assertNotAlmostEqual(score, weighted_pearson(targets - ensemble, correction))

    def test_zero_correction_and_improved_checkpoint_stop_across_stages(self):
        output = self.root / "baseline_stopping"
        output.mkdir()
        args = SimpleNamespace(output=output, stages=3, rounds_per_stage=2,
                               patience=3, min_delta=0.01, loss="raw_mse", no_progress=True)
        rng = np.random.default_rng(19)
        x = rng.normal(size=(40, 2)).astype(np.float32)
        y = rng.normal(size=(40, 2)).astype(np.float32)
        weights = np.abs(y)
        scores = [iter([0.4, 0.45, 0.3]), iter([0.4, 0.6, 0.65, 0.6, 0.6, 0.6])]

        def evaluator(values):
            return lambda _predictions, _data: ("test_wp", next(values), True)

        states, completed = train_lightgbm.train_stages(
            args, dict(objective="regression", metric="None", verbosity=-1,
                       num_threads=1, num_leaves=3, min_data_in_leaf=2),
            ["a", "b"], x, y, lambda stage: (x, y, weights, {"stage": stage}),
            valid_weights=weights, baseline_scores=[0.5, 0.5],
            target_fevals=[evaluator(values) for values in scores])
        self.assertEqual(completed, 3)
        self.assertEqual([state["best_iteration"] for state in states], [0, 3])
        self.assertEqual([state["best_score"] for state in states], [0.5, 0.65])
        self.assertTrue(all(state["stopped"] for state in states))
        self.assertFalse((output / "t0.txt").exists())
        saved = error_analysis.lgb.Booster(model_file=str(output / "t1.txt"))
        self.assertEqual(saved.current_iteration(), 3)


if __name__ == "__main__":
    unittest.main()
