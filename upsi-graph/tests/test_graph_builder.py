"""
test_graph_builder.py
Unit tests for the graph builder module.
"""

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.graph_builder import build_graph

EXPECTED_EDGE_TYPES = {
    ("insider",  "connected_to",        "insider"),
    ("insider",  "affiliated_with",     "company"),
    ("company",  "rev_affiliated_with", "insider"),
    ("company",  "has_stock",           "stock"),
    ("stock",    "rev_has_stock",       "company"),
    ("insider",  "trades",              "stock"),
    ("stock",    "rev_trades",          "insider"),
}


class TestGraphBuilder(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        """Build graph once and reuse across all tests."""
        cls.data = build_graph()

    # ── node counts ───────────────────────────────────────────────────────
    def test_node_counts(self) -> None:
        self.assertEqual(self.data["insider"].x.shape[0], 300,
                         "Expected 300 insider nodes")
        self.assertEqual(self.data["company"].x.shape[0], 50,
                         "Expected 50 company nodes")
        self.assertEqual(self.data["stock"].x.shape[0], 50,
                         "Expected 50 stock nodes")

    # ── feature dimensions ────────────────────────────────────────────────
    def test_feature_dims(self) -> None:
        self.assertEqual(self.data["insider"].x.shape[1], 10,
                         "Insider feature dim should be 10")
        self.assertEqual(self.data["company"].x.shape[1], 15,
                         "Company feature dim should be 15")
        self.assertEqual(self.data["stock"].x.shape[1], 14,
                         "Stock feature dim should be 14")

    # ── label balance ─────────────────────────────────────────────────────
    def test_label_balance(self) -> None:
        y = self.data["insider"].y
        n_anomalous = int(y.sum().item())
        n_normal    = int((y == 0).sum().item())
        self.assertEqual(n_anomalous, 20,
                         f"Expected 20 anomalous insiders, got {n_anomalous}")
        self.assertEqual(n_normal, 280,
                         f"Expected 280 normal insiders, got {n_normal}")

    # ── edge types ────────────────────────────────────────────────────────
    def test_edge_types(self) -> None:
        actual_edge_types = set(self.data.edge_types)
        for et in EXPECTED_EDGE_TYPES:
            self.assertIn(et, actual_edge_types,
                          f"Missing edge type: {et}")
        self.assertEqual(len(actual_edge_types), len(EXPECTED_EDGE_TYPES),
                         "Unexpected extra edge types present")

    # ── no NaN in features ────────────────────────────────────────────────
    def test_no_nan(self) -> None:
        for node_type in ["insider", "company", "stock"]:
            x = self.data[node_type].x
            self.assertFalse(
                torch.isnan(x).any().item(),
                f"NaN detected in {node_type}.x"
            )


if __name__ == "__main__":
    unittest.main()
