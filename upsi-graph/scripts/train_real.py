"""
train_real.py
Train UPSIGraphModel on real NSE insider-trading disclosure data.

Usage
-----
    python -m scripts.train_real [--hidden_dim 64] [--epochs 200] [--contamination 0.05]

Pipeline
--------
1.  Build HeteroData graph from real NSE disclosures + stock prices.
2.  Generate pseudo-labels via IsolationForest (contamination=5% by default).
3.  Train the same GNN architecture used for synthetic data.
4.  Save checkpoint and ranked score CSV.

Output
------
    checkpoints/best_model_real.pt
    results/real/gnn_scores_real.csv    — insider_name, category, score, flag
    results/real/training_history.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, accuracy_score,
    precision_recall_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.real_graph_builder import build_real_graph
from src.model.gnn import UPSIGraphModel

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "real"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser(description="Train GNN on real NSE insider data")
    p.add_argument("--hidden_dim",    type=int,   default=64)
    p.add_argument("--num_layers",    type=int,   default=2)
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--epochs",        type=int,   default=200)
    p.add_argument("--dropout",       type=float, default=0.3)
    p.add_argument("--val_split",     type=float, default=0.2)
    p.add_argument("--contamination", type=float, default=0.05,
                   help="IsolationForest contamination fraction for pseudo-labels")
    p.add_argument("--seed",          type=int,   default=42)
    return p.parse_args()


def find_optimal_threshold(model, data, mask, device):
    model.eval()
    with torch.no_grad():
        logits, _ = model(data.x_dict, data.edge_index_dict)
    probs  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    y_true = data["insider"].y.cpu().numpy()[mask.cpu().numpy()]
    y_score = probs[mask.cpu().numpy()]
    prec, rec, thresholds = precision_recall_curve(y_true, y_score)
    denom = prec[:-1] + rec[:-1]
    f1s   = np.where(denom > 0, 2 * prec[:-1] * rec[:-1] / denom, 0.0)
    return float(thresholds[np.argmax(f1s)])


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ── 1. Build graph ────────────────────────────────────────────────────────
    print("Building real data graph...")
    graph, insider_df = build_real_graph(contamination=args.contamination, seed=args.seed)
    graph = graph.to(device)

    labels    = graph["insider"].y.cpu().numpy()
    n_insiders = len(labels)
    print(f"  Total insiders: {n_insiders}  |  pseudo-anomalous: {labels.sum()}")

    # ── 2. Train / val masks ──────────────────────────────────────────────────
    all_idx = np.arange(n_insiders)
    train_idx, val_idx = train_test_split(
        all_idx, test_size=args.val_split, stratify=labels, random_state=args.seed
    )
    train_mask = torch.zeros(n_insiders, dtype=torch.bool, device=device)
    val_mask   = torch.zeros(n_insiders, dtype=torch.bool, device=device)
    train_mask[train_idx] = True
    val_mask[val_idx]     = True

    # ── 3. Class weights ──────────────────────────────────────────────────────
    class_weights = compute_class_weight(
        "balanced", classes=np.array([0, 1]), y=labels[train_idx]
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )

    # ── 4. Model ──────────────────────────────────────────────────────────────
    in_channels_dict = {k: v.shape[1] for k, v in graph.x_dict.items()}
    model = UPSIGraphModel(
        in_channels_dict=in_channels_dict,
        metadata=graph.metadata(),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Device: {device}\n")

    # ── 5. Training loop ──────────────────────────────────────────────────────
    best_val_auprc = -1.0
    best_epoch     = 0
    patience       = 20
    no_improve     = 0
    history        = {"train_loss": [], "val_metrics": []}
    ckpt_path      = CHECKPOINT_DIR / "best_model_real.pt"

    for epoch in range(1, args.epochs + 1):
        # — train —
        model.train()
        optimizer.zero_grad()
        logits, _ = model(graph.x_dict, graph.edge_index_dict)
        loss = criterion(logits[train_mask], graph["insider"].y[train_mask])
        loss.backward()
        optimizer.step()
        train_loss = float(loss.item())

        # — eval —
        model.eval()
        with torch.no_grad():
            logits, _ = model(graph.x_dict, graph.edge_index_dict)
        probs_all  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        y_all      = graph["insider"].y.cpu().numpy()

        val_m = _metrics(
            y_all[val_mask.cpu().numpy()],
            probs_all[val_mask.cpu().numpy()],
            criterion, logits, val_mask, graph,
        )

        history["train_loss"].append(train_loss)
        history["val_metrics"].append(val_m)

        if val_m["auprc"] > best_val_auprc:
            best_val_auprc = val_m["auprc"]
            best_epoch     = epoch
            no_improve     = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_metrics": val_m,
                "threshold":   0.5,
                "config": {
                    "hidden_dim":         args.hidden_dim,
                    "num_layers":         args.num_layers,
                    "dropout":            args.dropout,
                    "in_channels_dict":   in_channels_dict,
                    "contamination":      args.contamination,
                },
            }, ckpt_path)
        else:
            no_improve += 1

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:>4}/{args.epochs} | "
                f"loss={train_loss:.4f} | "
                f"val_auprc={val_m['auprc']:.4f} | "
                f"val_auroc={val_m['auroc']:.4f} | "
                f"val_f1={val_m['f1']:.4f}"
            )

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    # ── 6. Tune threshold & final scoring ─────────────────────────────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state"])
    threshold = find_optimal_threshold(model, graph, val_mask, device)
    print(f"\nBest epoch: {best_epoch}  |  val_AUPRC: {best_val_auprc:.4f}")
    print(f"Optimal threshold (max-F1 on val): {threshold:.4f}")

    # Save threshold into checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt["threshold"] = threshold
    torch.save(ckpt, ckpt_path)

    # ── 7. Score all insiders ─────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        logits, embeddings = model(graph.x_dict, graph.edge_index_dict)
    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    scores_df = insider_df[["insider_name", "category", "is_anomalous"]].copy()
    scores_df["anomaly_score"] = probs
    scores_df["flagged"]       = (probs >= threshold).astype(int)
    scores_df = scores_df.sort_values("anomaly_score", ascending=False).reset_index(drop=True)
    scores_df["rank"] = scores_df.index + 1

    scores_path = RESULTS_DIR / "gnn_scores_real.csv"
    scores_df.to_csv(scores_path, index=False)
    print(f"\nScores saved → {scores_path}")

    print(f"\nTop-20 highest-risk insiders:")
    print(scores_df[["rank", "insider_name", "category", "anomaly_score", "flagged"]].head(20).to_string(index=False))

    # ── 8. Save history ───────────────────────────────────────────────────────
    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nCheckpoint  → {ckpt_path}")
    print(f"History     → {RESULTS_DIR / 'training_history.json'}")


def _metrics(y_true, probs, criterion, logits, mask, graph, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    try:
        auroc = float(roc_auc_score(y_true, probs))
    except ValueError:
        auroc = 0.5
    try:
        auprc = float(average_precision_score(y_true, probs))
    except ValueError:
        auprc = 0.0
    val_loss = float(criterion(logits[mask], graph["insider"].y[mask]).item())
    return {
        "loss":      val_loss,
        "accuracy":  float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall":    float(recall_score(y_true, preds, zero_division=0)),
        "f1":        float(f1_score(y_true, preds, zero_division=0)),
        "auroc":     auroc,
        "auprc":     auprc,
    }


if __name__ == "__main__":
    main()
