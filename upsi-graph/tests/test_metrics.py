"""
test_metrics.py
Unit tests for the evaluation metrics module.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import compute_metrics, precision_at_k


class TestMetrics(unittest.TestCase):

    # ── perfect scores ────────────────────────────────────────────────────
    def test_perfect_scores(self) -> None:
        """All-correct predictions should yield precision=recall=f1=1.0."""
        y_true  = np.array([0, 0, 0, 1, 1])
        y_score = np.array([0.1, 0.1, 0.1, 0.9, 0.9])
        metrics = compute_metrics(y_true, y_score, threshold=0.5)

        self.assertAlmostEqual(metrics["precision"], 1.0, places=6)
        self.assertAlmostEqual(metrics["recall"],    1.0, places=6)
        self.assertAlmostEqual(metrics["f1"],        1.0, places=6)
        self.assertAlmostEqual(metrics["auroc"],     1.0, places=6)
        self.assertAlmostEqual(metrics["accuracy"],  1.0, places=6)

    # ── random scores → AUROC ~ 0.5 ──────────────────────────────────────
    def test_random_scores(self) -> None:
        """Random scores on balanced data should yield AUROC near 0.5."""
        rng    = np.random.default_rng(0)
        n      = 1000
        y_true = rng.integers(0, 2, size=n)
        y_score = rng.uniform(0, 1, size=n)
        metrics = compute_metrics(y_true, y_score)
        self.assertAlmostEqual(metrics["auroc"], 0.5, delta=0.07,
                               msg="Random AUROC should be close to 0.5")

    # ── precision at k ────────────────────────────────────────────────────
    def test_precision_at_k(self) -> None:
        """Construct known scores and verify precision@k."""
        # Scores: first 5 are high (all anomalous), next 5 are low (all normal)
        y_true  = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
        y_score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])

        # precision@5 should be 1.0 (all top-5 are anomalous)
        self.assertAlmostEqual(precision_at_k(y_true, y_score, k=5), 1.0, places=6)

        # precision@10 should be 0.5 (5 anomalous out of 10)
        self.assertAlmostEqual(precision_at_k(y_true, y_score, k=10), 0.5, places=6)

        # precision@3 should be 1.0
        self.assertAlmostEqual(precision_at_k(y_true, y_score, k=3), 1.0, places=6)

    # ── edge: k > len(y_score) ────────────────────────────────────────────
    def test_precision_at_k_clamped(self) -> None:
        """k larger than dataset size should be clamped."""
        y_true  = np.array([1, 0, 1])
        y_score = np.array([0.9, 0.5, 0.8])
        # top-3 (all): 2/3 anomalous
        p_at_100 = precision_at_k(y_true, y_score, k=100)
        p_at_3   = precision_at_k(y_true, y_score, k=3)
        self.assertAlmostEqual(p_at_100, p_at_3, places=6)

    # ── confusion matrix shape ────────────────────────────────────────────
    def test_confusion_matrix_shape(self) -> None:
        y_true  = np.array([0, 1, 0, 1])
        y_score = np.array([0.1, 0.9, 0.4, 0.6])
        metrics = compute_metrics(y_true, y_score)
        cm = metrics["confusion_matrix"]
        self.assertEqual(len(cm), 2)
        self.assertEqual(len(cm[0]), 2)


if __name__ == "__main__":
    unittest.main()
