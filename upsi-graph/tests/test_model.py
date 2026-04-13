"""
test_model.py
Unit tests for the UPSIGraphModel forward pass and gradient flow.
"""

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.graph_builder import build_graph
from src.model.gnn import UPSIGraphModel

HIDDEN_DIM = 64


def _build_model_and_data():
    data = build_graph()
    in_channels_dict = {
        "insider": data["insider"].x.shape[1],
        "company": data["company"].x.shape[1],
        "stock":   data["stock"].x.shape[1],
    }
    model = UPSIGraphModel(
        in_channels_dict=in_channels_dict,
        metadata=data.metadata(),
        hidden_dim=HIDDEN_DIM,
        num_layers=2,
        dropout=0.0,  # deterministic for tests
    )
    return model, data


class TestModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.data = _build_model_and_data()
        cls.model.eval()

    # ── forward pass shape ────────────────────────────────────────────────
    def test_forward_shape(self) -> None:
        with torch.no_grad():
            logits, embs = self.model(
                self.data.x_dict, self.data.edge_index_dict
            )
        self.assertEqual(
            logits.shape, (300, 2),
            f"Expected logits shape (300, 2), got {logits.shape}"
        )

    # ── embeddings shape ──────────────────────────────────────────────────
    def test_embeddings_shape(self) -> None:
        with torch.no_grad():
            logits, embs = self.model(
                self.data.x_dict, self.data.edge_index_dict
            )
        self.assertEqual(
            embs.shape, (300, HIDDEN_DIM),
            f"Expected embeddings shape (300, {HIDDEN_DIM}), got {embs.shape}"
        )

    # ── gradient flow ─────────────────────────────────────────────────────
    def test_gradients_flow(self) -> None:
        # Use a fresh model in train mode so dropout/BN behave correctly
        model, data = _build_model_and_data()
        model.train()

        logits, _ = model(data.x_dict, data.edge_index_dict)
        labels     = data["insider"].y
        loss       = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()

        # check that at least one parameter received a gradient
        has_grad = any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for p in model.parameters()
        )
        self.assertTrue(has_grad, "No gradients were computed during backward pass")


if __name__ == "__main__":
    unittest.main()
