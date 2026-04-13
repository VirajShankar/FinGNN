"""
train.py
CLI entry point for training the UPSI-Graph model.

Usage
-----
    python scripts/train.py [--hidden_dim 64] [--num_layers 2]
                            [--lr 1e-3] [--epochs 200] [--dropout 0.3]
                            [--data_dir data/synthetic_large]
"""

import argparse
import json
import sys
from pathlib import Path

# ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from src.model import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the UPSI-Graph GNN model for insider anomaly detection."
    )
    parser.add_argument("--hidden_dim",  type=int,   default=64,    help="GNN hidden dimension")
    parser.add_argument("--num_layers",  type=int,   default=2,     help="Number of HeteroConv layers")
    parser.add_argument("--lr",          type=float, default=1e-3,  help="Adam learning rate")
    parser.add_argument("--epochs",      type=int,   default=200,   help="Max training epochs")
    parser.add_argument("--dropout",     type=float, default=0.3,   help="Dropout probability")
    parser.add_argument("--val_split",    type=float, default=0.2,   help="Validation fraction")
    parser.add_argument("--seed",         type=int,   default=42,    help="Random seed")
    parser.add_argument("--weight_decay", type=float, default=0.0,   help="Adam L2 weight decay")
    parser.add_argument("--patience",     type=int,   default=20,    help="Early-stopping patience")
    parser.add_argument("--data_dir",     type=str,   default=None,
                        help="Path to data directory (default: data/synthetic)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    extra = {}
    if args.data_dir is not None:
        extra["data_dir"] = Path(args.data_dir)

    trainer = Trainer(
        hidden_dim   = args.hidden_dim,
        num_layers   = args.num_layers,
        lr           = args.lr,
        weight_decay = args.weight_decay,
        epochs       = args.epochs,
        patience     = args.patience,
        dropout      = args.dropout,
        val_split    = args.val_split,
        seed         = args.seed,
        **extra,
    )

    print("Setting up model and graph...")
    trainer.setup()

    print(f"\nStarting training for up to {args.epochs} epochs...\n")
    history = trainer.fit()

    # ── print final validation metrics (with tuned threshold) ────────────
    if history["val_metrics"]:
        final_val = history["val_metrics"][-1]
        print("\n── Final Validation Metrics ──")
        for k, v in final_val.items():
            print(f"  {k:<12} {v:.4f}")
        print(f"\n  Tuned threshold : {trainer.threshold:.4f}  (maximises F1 on val set)")

    # ── save training history ─────────────────────────────────────────────
    history_path = RESULTS_DIR / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining history saved → {history_path}")


if __name__ == "__main__":
    main()
