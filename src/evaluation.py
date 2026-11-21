"""
Statistical Evaluation Utilities for Small-Sample ASL Benchmarks.
Implements:
1. Repeated stratified K-fold splits with a dedicated validation fold per split.
2. Mean / standard deviation aggregation of per-fold metrics.
3. Percentile bootstrap confidence intervals over pooled predictions.
4. Exact McNemar test for paired classifier comparison.
5. Probability-averaging late-fusion ensembles.
"""

from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from src.baselines import compute_top_k_accuracy


def stratified_kfold_splits(
    labels: Sequence[int], n_folds: int = 5, seed: int = 0,
) -> List[Dict[str, np.ndarray]]:
    """
    Returns n_folds train/val/test index splits. Within each class the samples are
    shuffled and dealt into folds; fold k is the test fold and fold (k + 1) mod n is
    the validation fold, so every sample is tested exactly once per repetition.
    """
    if n_folds < 3:
        raise ValueError("n_folds must be at least 3 (train, val and test folds)")
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(labels), dtype=np.int64)
    for cls in np.unique(labels):
        members = np.flatnonzero(labels == cls)
        if len(members) < n_folds:
            raise ValueError(f"class {cls} has {len(members)} samples, fewer than n_folds={n_folds}")
        members = rng.permutation(members)
        # Random offset so leftover samples do not always land in the first folds.
        fold_of[members] = (np.arange(len(members)) + rng.integers(n_folds)) % n_folds

    splits = []
    for k in range(n_folds):
        val_fold = (k + 1) % n_folds
        splits.append({
            "train": np.flatnonzero((fold_of != k) & (fold_of != val_fold)),
            "val": np.flatnonzero(fold_of == val_fold),
            "test": np.flatnonzero(fold_of == k),
        })
    return splits


def classification_metrics(probabilities: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """Top-1, Top-5 and Macro F1 from an (N, C) probability matrix."""
    probabilities = np.asarray(probabilities)
    targets = np.asarray(targets)
    predictions = probabilities.argmax(axis=1)
    return {
        "top_1_accuracy": float(np.mean(predictions == targets)),
        "top_5_accuracy": compute_top_k_accuracy(targets, probabilities, k=min(5, probabilities.shape[1])),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
    }


def summarize_runs(runs: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregates a list of per-fold metric dicts into mean and sample standard deviation."""
    if not runs:
        raise ValueError("runs must not be empty")
    summary = {}
    for key in runs[0]:
        values = np.array([run[key] for run in runs], dtype=np.float64)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }
    return summary


def bootstrap_ci(
    correct: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of a 0/1 correctness vector."""
    correct = np.asarray(correct, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    means = correct[samples].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, float]:
    """
    Exact (binomial) McNemar test on paired correctness vectors.
    b = A right / B wrong, c = A wrong / B right; under H0, b ~ Binomial(b + c, 0.5).
    """
    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)
    if correct_a.shape != correct_b.shape:
        raise ValueError("paired correctness vectors must have the same shape")
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p_value = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {"a_only_correct": b, "b_only_correct": c, "p_value": p_value}


def ensemble_probabilities(probabilities: List[np.ndarray], weights: Sequence[float] = None) -> np.ndarray:
    """Weighted average of per-model (N, C) probability matrices."""
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in probabilities])
    weights = np.ones(len(stacked)) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(weights) != len(stacked) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("weights must be non-negative, non-zero and match the number of models")
    return np.tensordot(weights / weights.sum(), stacked, axes=1)
