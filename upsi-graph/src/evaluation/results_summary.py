"""
results_summary.py
Aggregate Phase-3 outputs into paper/tables/real_results.tex and a console summary.

Run AFTER:
    sebi_alignment.py
    car_analysis.py
    categorize_results.py
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR  = PROJECT_ROOT / "results" / "real"
PAPER_TABLES = PROJECT_ROOT / "paper" / "tables"

SCORES_CSV        = RESULTS_DIR / "gnn_scores_real.csv"
SEBI_JSON         = RESULTS_DIR / "sebi_alignment.json"
CAR_JSON          = RESULTS_DIR / "car_analysis.json"
CATEGORIZED_CSV   = RESULTS_DIR / "categorized_flagged.csv"
HISTORY_JSON      = RESULTS_DIR / "training_history.json"


def _load_optional(path: Path) -> dict | None:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def main():
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)

    scores_df  = pd.read_csv(SCORES_CSV)
    sebi_data  = _load_optional(SEBI_JSON)
    car_data   = _load_optional(CAR_JSON)
    cat_df     = pd.read_csv(CATEGORIZED_CSV) if CATEGORIZED_CSV.exists() else None
    history    = _load_optional(HISTORY_JSON)

    # ── Training metrics (best epoch) ────────────────────────────────────────
    best_auroc = best_auprc = best_f1 = "—"
    if history:
        val_m = history.get("val_metrics", [])
        if val_m:
            best_auprc_val = max(m["auprc"] for m in val_m)
            best_epoch_idx = next(i for i, m in enumerate(val_m) if m["auprc"] == best_auprc_val)
            bm = val_m[best_epoch_idx]
            best_auroc = f"{bm['auroc']:.4f}"
            best_auprc = f"{bm['auprc']:.4f}"
            best_f1    = f"{bm['f1']:.4f}"

    # ── SEBI alignment ────────────────────────────────────────────────────────
    s = sebi_data["summary"] if sebi_data else {}
    sebi_match_rate   = f"{s.get('match_rate', 0)*100:.1f}\\%" if s else "—"
    sebi_flag_rate    = f"{s.get('flag_rate_among_found', 0)*100:.1f}\\%" if s else "—"
    sebi_mean_rank    = str(s.get("mean_gnn_rank", "—")) if s else "—"
    sebi_p50          = f"{s.get('precision@50', 0)*100:.1f}\\%" if s else "—"
    sebi_p100         = f"{s.get('precision@100', 0)*100:.1f}\\%" if s else "—"

    # ── CAR analysis ─────────────────────────────────────────────────────────
    car_rows = []
    if car_data:
        for k in [50, 100, 200]:
            cg = car_data["comparison"].get(f"top_{k}", {})
            for w in [5, 10, 20]:
                ck = cg.get(f"car_{w}", {})
                if "mean_flagged" in ck:
                    sig = "**" if ck["mannwhitney_p"] < 0.01 else \
                          "*"  if ck["mannwhitney_p"] < 0.05 else ""
                    car_rows.append((k, w,
                                     ck["mean_flagged"],
                                     ck["mean_unflagged"],
                                     ck["mean_diff"],
                                     sig,
                                     ck["mannwhitney_p"]))

    # ── Category breakdown ────────────────────────────────────────────────────
    cat_counts = cat_df["alert_category"].value_counts().to_dict() if cat_df is not None else {}
    n_flagged  = len(cat_df) if cat_df is not None else "—"

    # ─────────────────────────────────────────────────────────────────────────
    # LaTeX: main real-data results table
    # ─────────────────────────────────────────────────────────────────────────
    car_tex_rows = "\n".join(
        f"    Top-{k} & +{w}d & {fg:.4f} & {uf:.4f} & {diff:+.4f}{sig} & {p:.4f} \\\\"
        for k, w, fg, uf, diff, sig, p in car_rows
    ) if car_rows else "    — & — & — & — & — & — \\\\"

    cat_tex_rows = "\n".join(
        f"    {cat} & {cnt} & {cnt/n_flagged*100:.1f}\\% \\\\"
        for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1])
    ) if cat_counts else "    — & — & — \\\\"

    tex = rf"""\begin{{table*}}[!t]
\centering
\caption{{Real-Data Evaluation Results.
  The GNN is trained on NSE insider disclosures (Apr 2024 -- Apr 2026, $n={len(scores_df)}$ insiders)
  with IsolationForest pseudo-labels (5\% contamination).
  CAR = Cumulative Abnormal Return (market-adjusted, Nifty 50 benchmark).
  $^{{**}}p<0.01$, $^{{*}}p<0.05$ (Mann-Whitney U, one-sided).}}
\label{{tab:real_results}}
\begin{{subtable}}{{\columnwidth}}
\centering
\caption{{GNN Training Performance (best validation epoch)}}
\begin{{tabular}}{{lll}}
\toprule
\textbf{{AUROC}} & \textbf{{AUPRC}} & \textbf{{F1}} \\
\midrule
{best_auroc} & {best_auprc} & {best_f1} \\
\bottomrule
\end{{tabular}}
\end{{subtable}}

\vspace{{4pt}}

\begin{{subtable}}{{\columnwidth}}
\centering
\caption{{SEBI Enforcement Alignment}}
\begin{{tabular}}{{ll}}
\toprule
\textbf{{Metric}} & \textbf{{Value}} \\
\midrule
Match rate (fuzzy $\geq 0.72$) & {sebi_match_rate} \\
Flagged among matched           & {sebi_flag_rate} \\
Mean GNN rank of matched        & {sebi_mean_rank} \\
Precision@50                    & {sebi_p50} \\
Precision@100                   & {sebi_p100} \\
\bottomrule
\end{{tabular}}
\end{{subtable}}

\vspace{{4pt}}

\begin{{subtable}}{{\linewidth}}
\centering
\caption{{CAR Analysis: GNN-Flagged vs Unflagged Insiders}}
\begin{{tabular}}{{llrrrr}}
\toprule
\textbf{{Top-K}} & \textbf{{Window}} &
\textbf{{Mean|CAR| (F)}} & \textbf{{Mean|CAR| (U)}} &
\textbf{{Diff}} & \textbf{{MW $p$}} \\
\midrule
{car_tex_rows}
\bottomrule
\end{{tabular}}
\end{{subtable}}

\vspace{{4pt}}

\begin{{subtable}}{{\columnwidth}}
\centering
\caption{{Category Distribution of Top-{n_flagged} GNN-Flagged Insiders}}
\begin{{tabular}}{{lrr}}
\toprule
\textbf{{Category}} & \textbf{{Count}} & \textbf{{Fraction}} \\
\midrule
{cat_tex_rows}
\bottomrule
\end{{tabular}}
\end{{subtable}}
\end{{table*}}
"""

    out_path = PAPER_TABLES / "real_results.tex"
    out_path.write_text(tex, encoding="utf-8")
    print(f"LaTeX table → {out_path}")

    # ── Console summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("PHASE 3 COMPLETE — RESULTS SUMMARY")
    print("=" * 72)
    print(f"\nGNN Performance  : AUROC={best_auroc}  AUPRC={best_auprc}  F1={best_f1}")
    print(f"Insiders scored  : {len(scores_df)}")
    if s:
        print(f"\nSEBI Alignment   : {s['matched_in_scores']}/{s['total_sebi_cases']} matched "
              f"({s['match_rate']*100:.1f}%), {s['flagged_among_found']} flagged, "
              f"mean rank {s['mean_gnn_rank']}")
    if car_rows:
        first = car_rows[0]
        print(f"\nCAR (Top-{first[0]}, +{first[1]}d): "
              f"flagged={first[2]:.4f}  unflagged={first[3]:.4f}  p={first[6]:.4f}")
    if cat_counts:
        print(f"\nTop-{n_flagged} categories: " +
              ", ".join(f"{k}={v}" for k, v in sorted(cat_counts.items(), key=lambda x: -x[1])))
    print()


if __name__ == "__main__":
    main()
