"""
isolation_forest.py
Isolation Forest baseline for insider anomaly detection.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ..evaluation.metrics import compute_metrics

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic"


def _engineer_features(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load trades + affiliations and build per-insider feature matrix.

    Features
    --------
    num_trades, avg_value, std_value, avg_qty, buy_ratio,
    num_companies_traded, num_unique_stocks, trade_concentration

    Returns
    -------
    X         : np.ndarray  (300, 8)   feature matrix
    y_true    : np.ndarray  (300,)     ground truth labels
    insider_ids : np.ndarray (300,)
    """
    trades       = pd.read_csv(data_dir / "trades.csv")
    affiliations = pd.read_csv(data_dir / "affiliations.csv")
    ground_truth = pd.read_csv(data_dir / "ground_truth.csv").sort_values("insider_id")
    insiders_ids = ground_truth["insider_id"].values

    # per-insider aggregations
    agg = trades.groupby("insider_id").agg(
        num_trades        =("trade_id",  "count"),
        avg_value         =("value",     "mean"),
        std_value         =("value",     "std"),
        avg_qty           =("quantity",  "mean"),
        buy_ratio         =("is_buy",    "mean"),
        num_unique_stocks =("stock_id",  "nunique"),
    ).reindex(insiders_ids, fill_value=0.0)
    agg["std_value"] = agg["std_value"].fillna(0.0)

    # number of distinct companies an insider is affiliated with
    company_counts = (
        affiliations.groupby("insider_id")["company_id"]
        .nunique()
        .reindex(insiders_ids, fill_value=0)
    )
    agg["num_companies_traded"] = company_counts.values

    # trade concentration: fraction of trades in the top-1 stock
    def _top_stock_conc(group: pd.DataFrame) -> float:
        counts = group["stock_id"].value_counts(normalize=True)
        return float(counts.iloc[0]) if len(counts) > 0 else 0.0

    conc = trades.groupby("insider_id")[["stock_id"]].apply(
        lambda g: _top_stock_conc(g), include_groups=False
    )
    agg["trade_concentration"] = conc.reindex(insiders_ids, fill_value=0.0).values

    feature_cols = [
        "num_trades", "avg_value", "std_value", "avg_qty",
        "buy_ratio", "num_companies_traded", "num_unique_stocks",
        "trade_concentration",
    ]
    X = agg[feature_cols].values.astype(np.float32)
    y_true = ground_truth["is_anomalous"].values.astype(int)

    return X, y_true, insiders_ids


class IsolationForestBaseline:
    """Isolation Forest baseline for UPSI anomaly detection."""

    def fit_predict(self, data_dir: Path = DATA_DIR) -> dict:
        """
        Build features, fit Isolation Forest, return metrics dict.

        Returns
        -------
        dict with keys: y_true, y_score, insider_ids, metrics
        """
        data_dir = Path(data_dir)
        X, y_true, insider_ids = _engineer_features(data_dir)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        contamination = 20 / 300  # 20 known anomalous out of 300

        clf = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_scaled)

        # IsolationForest decision_function: lower = more anomalous
        # Negate and shift to [0, 1] range for a probability-like score
        raw_scores = clf.decision_function(X_scaled)
        # normalise: more negative → higher anomaly score
        y_score = 1.0 - (raw_scores - raw_scores.min()) / (
            raw_scores.max() - raw_scores.min() + 1e-9
        )

        metrics = compute_metrics(y_true, y_score)

        return {
            "y_true":      y_true,
            "y_score":     y_score,
            "insider_ids": insider_ids,
            "metrics":     metrics,
        }
