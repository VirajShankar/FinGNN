"""
statistical.py
Statistical baseline for insider anomaly detection.

Anomaly score = max z-score across three features:
  1. z-score of total trade value (absolute)
  2. z-score of volume spike (max single trade / mean trade value)
  3. z-score of buy concentration (fraction of buy trades per insider)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from ..evaluation.metrics import compute_metrics

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic"


class StatisticalBaseline:
    """Z-score statistical baseline for UPSI anomaly detection."""

    def fit_predict(self, data_dir: Path = DATA_DIR) -> dict:
        """
        Compute per-insider z-score features and derive an anomaly score.

        Features
        --------
        1. z-score of total trade value  (higher total value → suspicious)
        2. z-score of volume spike index (max_trade_value / mean_trade_value)
        3. z-score of buy concentration  (fraction of buy trades)

        Anomaly score = max z-score across the three features (clipped to ≥ 0).

        Returns
        -------
        dict with keys: y_true, y_score, insider_ids, metrics
        """
        data_dir = Path(data_dir)

        trades       = pd.read_csv(data_dir / "trades.csv")
        ground_truth = pd.read_csv(data_dir / "ground_truth.csv").sort_values("insider_id")
        insider_ids  = ground_truth["insider_id"].values

        # ── feature 1: total trade value ──────────────────────────────────
        total_value = (
            trades.groupby("insider_id")["value"]
            .sum()
            .reindex(insider_ids, fill_value=0.0)
        )

        # ── feature 2: volume spike  (max / mean trade value per insider) ─
        max_value  = trades.groupby("insider_id")["value"].max().reindex(insider_ids, fill_value=0.0)
        mean_value = trades.groupby("insider_id")["value"].mean().reindex(insider_ids, fill_value=1.0)
        mean_value = mean_value.replace(0.0, 1.0)  # avoid div-by-zero
        spike_idx  = max_value / mean_value

        # ── feature 3: buy concentration ──────────────────────────────────
        buy_concentration = (
            trades.groupby("insider_id")["is_buy"]
            .mean()
            .reindex(insider_ids, fill_value=0.5)
        )

        # ── z-score each feature ──────────────────────────────────────────
        def _zscore_arr(arr: np.ndarray) -> np.ndarray:
            std = arr.std()
            if std < 1e-9:
                return np.zeros_like(arr)
            return (arr - arr.mean()) / std

        z1 = _zscore_arr(total_value.values.astype(float))
        z2 = _zscore_arr(spike_idx.values.astype(float))
        z3 = _zscore_arr(buy_concentration.values.astype(float))

        # anomaly score = max absolute z across features, clipped ≥ 0
        z_stack   = np.stack([np.abs(z1), np.abs(z2), np.abs(z3)], axis=1)
        raw_score = z_stack.max(axis=1)

        # normalise to [0, 1]
        score_min = raw_score.min()
        score_max = raw_score.max()
        y_score   = (raw_score - score_min) / (score_max - score_min + 1e-9)

        y_true  = ground_truth["is_anomalous"].values.astype(int)
        metrics = compute_metrics(y_true, y_score)

        return {
            "y_true":      y_true,
            "y_score":     y_score,
            "insider_ids": insider_ids,
            "metrics":     metrics,
        }
