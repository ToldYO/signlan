"""Tests for Week 6 cross-validation, statistics, ensembling, and ONNX verification."""
import os
import sys
import tempfile
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.evaluation import (
    bootstrap_ci, classification_metrics, ensemble_probabilities, mcnemar_exact,
    stratified_kfold_splits, summarize_runs,
)
from src.models import AdaptiveMotionSTGCNClassifier, TransformerClassifier


class TestWeek6Evaluation(unittest.TestCase):
    def test_kfold_splits_are_disjoint_stratified_and_cover_every_sample(self):
        labels = np.repeat(np.arange(30), 5)
        splits = stratified_kfold_splits(labels, n_folds=5, seed=3)
        tested = np.concatenate([split["test"] for split in splits])
        np.testing.assert_array_equal(np.sort(tested), np.arange(len(labels)))
        for split in splits:
            parts = [set(split[name]) for name in ("train", "val", "test")]
            self.assertFalse(parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
            self.assertEqual(sum(map(len, parts)), len(labels))
            np.testing.assert_array_equal(np.bincount(labels[split["test"]], minlength=30), np.ones(30))
            np.testing.assert_array_equal(np.bincount(labels[split["train"]], minlength=30), np.full(30, 3))

    def test_kfold_rejects_classes_smaller_than_fold_count(self):
        with self.assertRaises(ValueError):
            stratified_kfold_splits([0, 0, 1, 1, 1], n_folds=3)

    def test_metrics_summary_and_bootstrap(self):
        probabilities = np.eye(4)[[0, 1, 2, 0]]
        metrics = classification_metrics(probabilities, np.array([0, 1, 2, 3]))
        self.assertAlmostEqual(metrics["top_1_accuracy"], 0.75)
        summary = summarize_runs([{"acc": 0.5}, {"acc": 0.7}])
        self.assertAlmostEqual(summary["acc"]["mean"], 0.6)
        self.assertAlmostEqual(summary["acc"]["std"], np.std([0.5, 0.7], ddof=1))
        low, high = bootstrap_ci(np.array([1, 0] * 50), seed=1)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)

    def test_mcnemar_counts_discordant_pairs(self):
        a = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 1], dtype=bool)
        b = np.zeros(10, dtype=bool)
        result = mcnemar_exact(a, b)
        self.assertEqual((result["a_only_correct"], result["b_only_correct"]), (9, 0))
        self.assertLess(result["p_value"], 0.01)
        self.assertEqual(mcnemar_exact(a, a)["p_value"], 1.0)

    def test_ensemble_is_normalized_weighted_average(self):
        p = np.array([[0.8, 0.2]])
        q = np.array([[0.2, 0.8]])
        np.testing.assert_allclose(ensemble_probabilities([p, q]), [[0.5, 0.5]])
        np.testing.assert_allclose(ensemble_probabilities([p, q], weights=[3, 1]), [[0.65, 0.35]])
        with self.assertRaises(ValueError):
            ensemble_probabilities([p, q], weights=[1])


class TestWeek6OnnxExport(unittest.TestCase):
    def test_previously_unexportable_models_match_pytorch_in_onnx_runtime(self):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime is not installed")
        from src.export import ONNXRuntimeClassifier, compare_with_pytorch, export_onnx_model
        keypoints = np.random.default_rng(0).normal(size=(4, 30, 63)).astype(np.float32)
        with tempfile.TemporaryDirectory() as workdir:
            for model in (TransformerClassifier(63, 5, hidden_dim=32), AdaptiveMotionSTGCNClassifier(63, 5, hidden_dim=16)):
                path = export_onnx_model(model, os.path.join(workdir, f"{type(model).__name__}.onnx"), 63)
                comparison = compare_with_pytorch(model, ONNXRuntimeClassifier(path), keypoints)
                self.assertLess(comparison["max_abs_logit_diff"], 1e-4)
                self.assertEqual(comparison["top_1_agreement"], 1.0)

    def test_slicing_velocity_matches_torch_diff(self):
        position = torch.randn(2, 30, 21, 3)
        expected = torch.diff(position, dim=1, prepend=position[:, :1])
        actual = position - torch.cat((position[:, :1], position[:, :-1]), dim=1)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
