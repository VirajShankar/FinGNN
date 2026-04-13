"""
trainer.py
Trainer class for the UPSI-Graph model.
"""

from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, accuracy_score,
    precision_recall_curve,
)

from .graph_builder import build_graph, DATA_DIR
from .gnn import UPSIGraphModel

CHECKPOINT_DIR = Path(__file__).resolve().parents[3] / "checkpoints"


class Trainer:
    """
    End-to-end trainer for UPSIGraphModel.

    Parameters
    ----------
    data_dir       : path to synthetic CSVs
    hidden_dim     : GNN hidden dimension
    num_layers     : number of HeteroConv layers
    lr             : Adam learning rate
    weight_decay   : L2 regularisation coefficient for Adam
    epochs         : maximum training epochs
    patience       : early-stopping patience (epochs without AUPRC improvement)
    dropout        : dropout probability
    val_split      : fraction of insider nodes used for validation
    seed           : random seed for reproducibility
    checkpoint_dir : directory to save/load checkpoints
    """

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        hidden_dim: int = 64,
        num_layers: int = 2,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        epochs: int = 200,
        patience: int = 20,
        dropout: float = 0.3,
        val_split: float = 0.2,
        seed: int = 42,
        checkpoint_dir: Path = CHECKPOINT_DIR,
    ) -> None:
        self.data_dir       = Path(data_dir)
        self.hidden_dim     = hidden_dim
        self.num_layers     = num_layers
        self.lr             = lr
        self.weight_decay   = weight_decay
        self.epochs         = epochs
        self.patience       = patience
        self.dropout        = dropout
        self.val_split      = val_split
        self.seed           = seed
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # set after setup()
        self.data          = None
        self.model         = None
        self.optimizer     = None
        self.criterion     = None
        self.train_mask    = None
        self.val_mask      = None
        self.device        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold     = 0.5   # tuned via find_optimal_threshold() after training

    # ── public API ────────────────────────────────────────────────────────
    def setup(self) -> None:
        """Build graph, create masks, initialise model and loss."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # build graph
        self.data = build_graph(self.data_dir).to(self.device)

        labels = self.data["insider"].y.cpu().numpy()
        n_insiders = len(labels)
        all_idx = np.arange(n_insiders)

        # stratified split
        train_idx, val_idx = train_test_split(
            all_idx,
            test_size=self.val_split,
            stratify=labels,
            random_state=self.seed,
        )
        self.train_mask = torch.zeros(n_insiders, dtype=torch.bool, device=self.device)
        self.val_mask   = torch.zeros(n_insiders, dtype=torch.bool, device=self.device)
        self.train_mask[train_idx] = True
        self.val_mask[val_idx]     = True

        # class weights to handle imbalance (20 anomalous / 280 normal)
        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.array([0, 1]),
            y=labels[train_idx],
        )
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=self.device)
        self.criterion = nn.CrossEntropyLoss(weight=weight_tensor)

        # model
        in_channels_dict = {
            "insider": self.data["insider"].x.shape[1],
            "company": self.data["company"].x.shape[1],
            "stock":   self.data["stock"].x.shape[1],
        }
        self.model = UPSIGraphModel(
            in_channels_dict=in_channels_dict,
            metadata=self.data.metadata(),
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def train_epoch(self) -> float:
        """One gradient step over training nodes. Returns scalar loss."""
        self.model.train()
        self.optimizer.zero_grad()

        logits, _ = self.model(self.data.x_dict, self.data.edge_index_dict)
        labels     = self.data["insider"].y

        loss = self.criterion(logits[self.train_mask], labels[self.train_mask])
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    @torch.no_grad()
    def eval_epoch(self, mask: torch.Tensor) -> dict:
        """
        Evaluate the model on nodes selected by `mask`.

        Returns dict with keys:
            loss, accuracy, precision, recall, f1, auroc, auprc
        """
        self.model.eval()

        logits, _ = self.model(self.data.x_dict, self.data.edge_index_dict)
        labels     = self.data["insider"].y

        sub_logits = logits[mask]
        sub_labels = labels[mask]

        loss = float(self.criterion(sub_logits, sub_labels).item())

        probs  = torch.softmax(sub_logits, dim=1)[:, 1].cpu().numpy()
        preds  = (probs >= self.threshold).astype(int)
        y_true = sub_labels.cpu().numpy()

        # guard against single-class subsets (rare, but possible in tiny val sets)
        try:
            auroc = float(roc_auc_score(y_true, probs))
        except ValueError:
            auroc = 0.5

        try:
            auprc = float(average_precision_score(y_true, probs))
        except ValueError:
            auprc = 0.0

        return {
            "loss":      loss,
            "accuracy":  float(accuracy_score(y_true, preds)),
            "precision": float(precision_score(y_true, preds, zero_division=0)),
            "recall":    float(recall_score(y_true, preds, zero_division=0)),
            "f1":        float(f1_score(y_true, preds, zero_division=0)),
            "auroc":     auroc,
            "auprc":     auprc,
        }

    def fit(self) -> dict:
        """
        Full training loop with early stopping (patience=20).
        Saves best checkpoint.

        Returns
        -------
        history : dict  with keys 'train_loss', 'val_metrics' (list per epoch)
        """
        if self.model is None:
            self.setup()

        patience       = self.patience
        best_val_auprc = -1.0
        epochs_no_imp  = 0
        best_ckpt_path = self.checkpoint_dir / "best_model.pt"

        history: dict = {"train_loss": [], "val_metrics": []}

        for epoch in range(1, self.epochs + 1):
            train_loss  = self.train_epoch()
            val_metrics = self.eval_epoch(self.val_mask)

            history["train_loss"].append(train_loss)
            history["val_metrics"].append(val_metrics)

            # early-stopping criterion: validation AUPRC (better than AUROC for imbalanced data)
            if val_metrics["auprc"] > best_val_auprc:
                best_val_auprc = val_metrics["auprc"]
                epochs_no_imp  = 0
                torch.save(
                    {
                        "epoch":       epoch,
                        "model_state": self.model.state_dict(),
                        "val_metrics": val_metrics,
                        "threshold":   self.threshold,
                        "config": {
                            "hidden_dim":  self.hidden_dim,
                            "num_layers":  self.num_layers,
                            "dropout":     self.dropout,
                            "in_channels_dict": {
                                k: v.shape[1] for k, v in self.data.x_dict.items()
                            },
                        },
                    },
                    best_ckpt_path,
                )
            else:
                epochs_no_imp += 1

            if epoch % 20 == 0 or epoch == 1:
                print(
                    f"Epoch {epoch:>4d}/{self.epochs} | "
                    f"train_loss={train_loss:.4f} | "
                    f"val_auprc={val_metrics['auprc']:.4f} | "
                    f"val_auroc={val_metrics['auroc']:.4f} | "
                    f"val_f1={val_metrics['f1']:.4f}"
                )

            if epochs_no_imp >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience}).")
                break

        # Tune decision threshold on val set to maximise F1 (fixes low-recall issue)
        self.threshold = self.find_optimal_threshold(self.val_mask)
        # Re-save checkpoint with the tuned threshold
        ckpt = torch.load(best_ckpt_path, map_location=self.device, weights_only=False)
        ckpt["threshold"] = self.threshold
        torch.save(ckpt, best_ckpt_path)

        print(f"\nBest val AUPRC: {best_val_auprc:.4f} — checkpoint: {best_ckpt_path}")
        print(f"Optimal decision threshold (max-F1 on val): {self.threshold:.4f}")
        return history

    @torch.no_grad()
    def find_optimal_threshold(self, mask: torch.Tensor) -> float:
        """
        Find the decision threshold that maximises F1 on the masked nodes.
        Uses the precision-recall curve so every candidate threshold is evaluated exactly.
        """
        self.model.eval()
        logits, _ = self.model(self.data.x_dict, self.data.edge_index_dict)
        probs  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        mask_np = mask.cpu().numpy()
        y_true  = self.data["insider"].y.cpu().numpy()[mask_np]
        y_score = probs[mask_np]

        precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
        # precisions/recalls have one extra entry (for threshold=0 boundary)
        denom   = precisions[:-1] + recalls[:-1]
        f1s     = np.where(denom > 0, 2 * precisions[:-1] * recalls[:-1] / denom, 0.0)
        best_t  = float(thresholds[int(np.argmax(f1s))])
        return best_t

    def load_best(self) -> None:
        """Load the best checkpoint saved during training."""
        ckpt_path = self.checkpoint_dir / "best_model.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"No checkpoint found at {ckpt_path}")

        ckpt   = torch.load(ckpt_path, map_location=self.device)
        config = ckpt["config"]

        if self.data is None:
            self.data = build_graph(self.data_dir).to(self.device)

        if self.model is None:
            self.model = UPSIGraphModel(
                in_channels_dict=config["in_channels_dict"],
                metadata=self.data.metadata(),
                hidden_dim=config["hidden_dim"],
                num_layers=config["num_layers"],
                dropout=config["dropout"],
            ).to(self.device)

        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.threshold = float(ckpt.get("threshold", 0.5))
        print(f"Loaded checkpoint from epoch {ckpt['epoch']} — val_metrics: {ckpt['val_metrics']}")
        print(f"Decision threshold restored: {self.threshold:.4f}")

    @torch.no_grad()
    def predict_scores(self) -> np.ndarray:
        """
        Return softmax anomaly probability for all 300 insiders.

        Returns
        -------
        np.ndarray of shape (300,)  — probability of being anomalous
        """
        if self.model is None:
            raise RuntimeError("Model not initialised. Call setup() or load_best() first.")

        self.model.eval()
        logits, _ = self.model(self.data.x_dict, self.data.edge_index_dict)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        return probs
