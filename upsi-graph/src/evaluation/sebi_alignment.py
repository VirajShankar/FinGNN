"""
sebi_alignment.py
Fuzzy-match SEBI enforcement cases against GNN-scored insiders.

Outputs
-------
    results/real/sebi_alignment.json
    results/real/sebi_alignment_report.txt
    paper/tables/sebi_alignment.tex
"""

from __future__ import annotations
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.sebi_cases import SEBI_CASES

SCORES_CSV   = PROJECT_ROOT / "results" / "real" / "gnn_scores_real.csv"
RESULTS_DIR  = PROJECT_ROOT / "results" / "real"
PAPER_TABLES = PROJECT_ROOT / "paper" / "tables"

FUZZY_THRESHOLD = 0.72          # SequenceMatcher ratio cutoff
TOP_K_FLAGGED   = [50, 100, 200]  # rank windows for precision reporting


# ─────────────────────────────────────────────────────────────────────────────
def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def _best_match(query: str, candidates: list[str]) -> tuple[str, float]:
    best, best_score = "", 0.0
    for c in candidates:
        s = _similarity(query, c)
        if s > best_score:
            best, best_score = c, s
    return best, best_score


def run_alignment(fuzzy_threshold: float = FUZZY_THRESHOLD) -> dict:
    scores_df = pd.read_csv(SCORES_CSV)
    scored_names = scores_df["insider_name"].tolist()
    name_to_row  = {row["insider_name"]: row for _, row in scores_df.iterrows()}

    results = []
    for case in SEBI_CASES:
        query = case["insider_name"]
        best_name, sim = _best_match(query, scored_names)

        if sim < fuzzy_threshold:
            match_status = "NOT_FOUND"
            matched_row  = None
        else:
            matched_row  = name_to_row[best_name]
            match_status = "FOUND"

        entry = {
            "case_id":        case["case_id"],
            "year":           case["year"],
            "company":        case["company"],
            "symbol":         case.get("symbol", ""),
            "sebi_name":      query,
            "matched_name":   best_name if match_status == "FOUND" else None,
            "similarity":     round(sim, 4),
            "match_status":   match_status,
            "anomaly_score":  float(matched_row["anomaly_score"])  if matched_row is not None else None,
            "gnn_rank":       int(matched_row["rank"])             if matched_row is not None else None,
            "flagged":        int(matched_row["flagged"])          if matched_row is not None else None,
            "is_anomalous":   int(matched_row["is_anomalous"])     if matched_row is not None else None,
            "violation_type": case["violation_type"],
            "penalty_cr":     case["penalty_cr"],
            "notes":          case["notes"],
        }
        results.append(entry)

    # ── summary stats ────────────────────────────────────────────────────────
    found    = [r for r in results if r["match_status"] == "FOUND"]
    n_total  = len(results)
    n_found  = len(found)
    n_flagged_found = sum(1 for r in found if r["flagged"] == 1)

    top_k_precision = {}
    for k in TOP_K_FLAGGED:
        top_k_names = set(scores_df[scores_df["rank"] <= k]["insider_name"].tolist())
        hits = sum(1 for r in found if r["matched_name"] in top_k_names)
        top_k_precision[f"precision@{k}"] = round(hits / n_found, 4) if n_found else 0.0

    mean_rank  = sum(r["gnn_rank"]       for r in found) / n_found if found else None
    mean_score = sum(r["anomaly_score"]  for r in found) / n_found if found else None

    summary = {
        "total_sebi_cases":  n_total,
        "matched_in_scores": n_found,
        "match_rate":        round(n_found / n_total, 4),
        "flagged_among_found": n_flagged_found,
        "flag_rate_among_found": round(n_flagged_found / n_found, 4) if n_found else 0,
        "mean_gnn_rank":     round(mean_rank, 1)  if mean_rank  is not None else None,
        "mean_anomaly_score": round(mean_score, 4) if mean_score is not None else None,
        **top_k_precision,
    }

    return {"cases": results, "summary": summary}


# ─────────────────────────────────────────────────────────────────────────────
def _write_report(data: dict, path: Path) -> None:
    summary = data["summary"]
    cases   = data["cases"]

    lines = [
        "=" * 72,
        "SEBI ENFORCEMENT ALIGNMENT REPORT",
        "=" * 72,
        "",
        f"GNN scores file  : {SCORES_CSV}",
        f"Fuzzy threshold  : {FUZZY_THRESHOLD}",
        "",
        "── SUMMARY ──────────────────────────────────────────────────────────",
        f"  Total SEBI cases in reference list  : {summary['total_sebi_cases']}",
        f"  Matched in GNN-scored insiders       : {summary['matched_in_scores']} "
        f"({summary['match_rate']*100:.1f}%)",
        f"  Flagged by GNN among matched          : {summary['flagged_among_found']} "
        f"({summary['flag_rate_among_found']*100:.1f}%)",
        f"  Mean GNN rank of matched cases        : {summary['mean_gnn_rank']}",
        f"  Mean anomaly score of matched cases   : {summary['mean_anomaly_score']}",
        "",
    ]

    for k in [50, 100, 200]:
        key = f"precision@{k}"
        lines.append(f"  Precision@{k:3d} (fraction of matched in top-{k}): "
                     f"{summary[key]*100:.1f}%")

    lines += [
        "",
        "── CASE-LEVEL RESULTS ───────────────────────────────────────────────",
        "",
    ]

    # sort: FOUND first, then by gnn_rank
    found    = sorted([c for c in cases if c["match_status"] == "FOUND"],
                      key=lambda x: x["gnn_rank"])
    notfound = [c for c in cases if c["match_status"] != "FOUND"]

    for r in found + notfound:
        if r["match_status"] == "FOUND":
            status_tag = (f"[rank={r['gnn_rank']:4d}, score={r['anomaly_score']:.4f}, "
                          f"flagged={'Y' if r['flagged'] else 'N'}]")
        else:
            status_tag = "[NOT IN SCORED SET]"
        sim_str = f"sim={r['similarity']:.2f}" if r["match_status"] == "FOUND" else f"best_sim={r['similarity']:.2f}"
        lines += [
            f"  {r['case_id']}",
            f"    SEBI name   : {r['sebi_name']}",
            f"    Matched name: {r['matched_name'] or '—'} ({sim_str})",
            f"    Company     : {r['company']} ({r['symbol']})",
            f"    Violation   : {r['violation_type']}  |  Penalty: ₹{r['penalty_cr']}Cr",
            f"    GNN result  : {status_tag}",
            f"    Notes       : {r['notes']}",
            "",
        ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report → {path}")


# ─────────────────────────────────────────────────────────────────────────────
def _write_latex(data: dict, path: Path) -> None:
    cases   = data["cases"]
    summary = data["summary"]

    found = sorted([c for c in cases if c["match_status"] == "FOUND"],
                   key=lambda x: x["gnn_rank"])

    rows = []
    for r in found:
        name   = r["sebi_name"].replace("&", r"\&")
        co     = r["company"][:28].replace("&", r"\&")
        year   = r["year"]
        vtype  = r["violation_type"].replace("_", " ")
        score  = f"{r['anomaly_score']:.3f}"
        rank   = str(r["gnn_rank"])
        flag   = r"\checkmark" if r["flagged"] else "--"
        rows.append(
            f"    {name} & {co} & {year} & {vtype} & {score} & {rank} & {flag} \\\\"
        )

    # also list NOT FOUND cases
    notfound_list = ", ".join(
        f"{r['sebi_name']} ({r['company'][:20]})"
        for r in cases if r["match_status"] != "FOUND"
    )

    tex = r"""\begin{table}[!t]
\centering
\caption{GNN Anomaly Scores for SEBI-Enforced Insiders.
  ``Score'' is the model's fraud probability; ``Rank'' is out of
  """ + str(len(pd.read_csv(SCORES_CSV))) + r""" scored insiders;
  $\checkmark$ indicates GNN flagged at optimal threshold.}
\label{tab:sebi_alignment}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llcllcc}
\toprule
\textbf{Insider Name} & \textbf{Company} & \textbf{Year} &
\textbf{Violation} & \textbf{Score} & \textbf{Rank} & \textbf{Flagged} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\begin{tablenotes}
  \small
  \item Not matched (similarity $<$ """ + str(FUZZY_THRESHOLD) + r"""): """ + notfound_list + r"""
  \item Summary: """ + str(summary['matched_in_scores']) + r"""/""" + str(summary['total_sebi_cases']) + r""" matched; """ + \
        str(summary['flagged_among_found']) + r""" flagged; mean rank """ + str(summary['mean_gnn_rank']) + r"""
\end{tablenotes}
\end{table}
"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tex, encoding="utf-8")
    print(f"LaTeX  → {path}")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)

    print("Running SEBI alignment...")
    data = run_alignment()

    # JSON
    json_path = RESULTS_DIR / "sebi_alignment.json"
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"JSON   → {json_path}")

    # Report
    _write_report(data, RESULTS_DIR / "sebi_alignment_report.txt")

    # LaTeX
    _write_latex(data, PAPER_TABLES / "sebi_alignment.tex")

    # Print summary to stdout
    s = data["summary"]
    print("\n── Quick summary ───────────────────────────────────────────────────")
    print(f"  Matched  : {s['matched_in_scores']}/{s['total_sebi_cases']} "
          f"({s['match_rate']*100:.1f}%)")
    print(f"  Flagged  : {s['flagged_among_found']} "
          f"({s['flag_rate_among_found']*100:.1f}% of matched)")
    print(f"  Mean rank: {s['mean_gnn_rank']}")
    for k in [50, 100, 200]:
        print(f"  Precision@{k:3d}: {s[f'precision@{k}']*100:.1f}%")


if __name__ == "__main__":
    main()
