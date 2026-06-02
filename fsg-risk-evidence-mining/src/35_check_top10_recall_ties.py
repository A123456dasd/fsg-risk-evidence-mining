"""
35_check_top10_recall_ties_fixed.py

Audit Random Top-k + News and Risk-word-only Top-k + News Top-10% Recall.

Why this fixed version exists:
- The first version could mistakenly select metric tables such as
  validation_table_3a_mda_topk_hgb.csv as if they were prediction files.
- This version strictly requires prediction-level columns:
  strategy + label + score/probability.
- If no valid prediction file is found, it still writes diagnostics instead of crashing.
- You may manually specify the prediction file with:
    $env:TOPK_PREDICTION_PATH="path\\to\\your_prediction_file.csv"

Run from project root:
    python src/35_check_top10_recall_ties.py

Outputs:
    outputs/reports/top10_recall_audit/top10_recall_audit_report.md
    outputs/reports/top10_recall_audit/top10_recall_audit_summary.csv
    outputs/reports/top10_recall_audit/prediction_file_candidates.csv
    outputs/reports/top10_recall_audit/top10_watchlist_positive_rows.csv
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
OUT_DIR = REPORT_DIR / "top10_recall_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FINAL_TABLE_PATH = REPORT_DIR / "final_table_3a_mda_topk_hgb.csv"

OUT_REPORT = OUT_DIR / "top10_recall_audit_report.md"
OUT_SUMMARY = OUT_DIR / "top10_recall_audit_summary.csv"
OUT_WATCHLIST_POS = OUT_DIR / "top10_watchlist_positive_rows.csv"
OUT_CANDIDATES = OUT_DIR / "prediction_file_candidates.csv"

TARGETS = {
    "Random Top-k + News": ["random", "top", "news"],
    "Risk-word-only Top-k + News": ["risk", "top", "news"],
}

STRATEGY_COLS = [
    "Strategy", "strategy", "策略", "feature_group", "Feature group",
    "setting", "Setting", "group", "Group", "name", "Name",
]
LABEL_COLS = [
    "y_true", "true_label", "label", "target", "risk_label_next_year",
    "distress_label", "is_positive", "actual",
]
SCORE_COLS = [
    "y_score", "score", "pred_score", "prediction_score", "risk_score",
    "prob", "proba", "probability", "pred_prob", "positive_prob",
    "y_pred_proba", "test_score", "prediction", "pred",
]
YEAR_COLS = ["年份", "year", "Year", "fiscal_year"]
CODE_COLS = ["股票代码", "证券代码", "stock_code", "code", "Stkcd", "stkcd"]
TOP10_COLS = [
    "Top10%Recall", "Top10Recall", "Top-10% Recall", "Top-10%",
    "Top10%", "Top10", "Top10_Recall", "top10_recall", "Top10 Recall",
]

# Metric-summary tables are not prediction files and must be skipped.
METRIC_TABLE_HINTS = {
    "AUC", "PR_AUC", "PR-AUC", "Top5%Recall", "Top10%Recall",
    "feature_count", "status", "model", "config_id", "weight_mode",
}
PREDICTION_HINTS = {"y_true", "risk_label_next_year", "label", "y_score", "score", "prob", "pred"}


def read_csv_auto(path: Path, nrows: int | None = None) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "gbk", "cp936"]:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, nrows=nrows)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, low_memory=False, nrows=nrows)


def norm(x: Any) -> str:
    s = str(x).lower()
    s = s.replace("$", "").replace("\\", "").replace("_", " ").replace("-", " ")
    s = s.replace("%", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def find_col(cols: list[str], candidates: list[str], must_contain: list[str] | None = None) -> str | None:
    lower = {str(c).lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    if must_contain:
        for c in cols:
            cn = norm(c)
            if all(t in cn for t in must_contain):
                return c
    return None


def match_target(series: pd.Series, target: str) -> pd.Series:
    terms = TARGETS[target]

    def ok(v: Any) -> bool:
        nv = norm(v)
        if target.startswith("Random"):
            return all(t in nv for t in terms) and "risk word" not in nv and "riskword" not in nv
        return all(t in nv for t in terms)

    return series.apply(ok)


def is_metric_summary_table(cols: list[str]) -> bool:
    colset = set(map(str, cols))
    has_metric_cols = len(colset.intersection(METRIC_TABLE_HINTS)) >= 3
    has_prediction_cols = any(c in colset for c in ["y_true", "true_label", "risk_label_next_year", "y_score", "pred_prob", "probability"])
    return has_metric_cols and not has_prediction_cols


def final_table_check() -> pd.DataFrame:
    if not FINAL_TABLE_PATH.exists():
        return pd.DataFrame([{"source": "final_table", "status": "missing", "path": str(FINAL_TABLE_PATH)}])

    df = read_csv_auto(FINAL_TABLE_PATH)
    strategy_col = find_col(list(df.columns), STRATEGY_COLS, ["strategy"])
    top10_col = find_col(list(df.columns), TOP10_COLS, ["top10"])

    if strategy_col is None or top10_col is None:
        return pd.DataFrame([{
            "source": "final_table",
            "status": "cannot_infer_columns",
            "path": str(FINAL_TABLE_PATH),
            "columns": " | ".join(df.columns),
            "strategy_col": strategy_col,
            "top10_col": top10_col,
        }])

    rows = []
    for target in TARGETS:
        hit = df[match_target(df[strategy_col], target)].copy()
        if hit.empty:
            rows.append({"source": "final_table", "status": "strategy_not_found", "strategy": target})
        else:
            val = float(pd.to_numeric(hit.iloc[0][top10_col], errors="coerce"))
            rows.append({
                "source": "final_table",
                "status": "ok",
                "strategy": target,
                "path": str(FINAL_TABLE_PATH),
                "strategy_col": strategy_col,
                "top10_col": top10_col,
                "reported_top10_recall": val,
                "reported_top10_rounded4": round(val, 4),
                "reported_is_0_6418": round(val, 4) == 0.6418,
            })
    return pd.DataFrame(rows)


def find_prediction_candidates() -> list[Path]:
    manual = os.environ.get("TOPK_PREDICTION_PATH", "").strip()
    if manual:
        return [Path(manual)]

    patterns = [
        "*topk*pred*.csv", "*topk*score*.csv", "*mda*topk*pred*.csv",
        "*mda*topk*score*.csv", "*comparison*pred*.csv",
        "*test_predictions*.csv", "*predictions*.csv",
        "*prediction*.csv", "*score*.csv",
    ]
    roots = [REPORT_DIR, PROJECT_ROOT / "outputs", PROJECT_ROOT / "data" / "processed"]
    out, seen = [], set()

    for root in roots:
        if not root.exists():
            continue
        for pat in patterns:
            for p in root.rglob(pat):
                if p.suffix.lower() != ".csv":
                    continue
                s = str(p).lower()
                if "audit" in s:
                    continue
                # Hard skip obvious summary/final/validation metric tables.
                if any(x in p.name.lower() for x in ["final_table", "validation_table", "summary_table", "selected_config", "feature_manifest"]):
                    continue
                rp = p.resolve()
                if rp not in seen:
                    out.append(p)
                    seen.add(rp)
    return out


def infer_prediction_columns(df: pd.DataFrame) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    cols = list(df.columns)
    strategy_col = find_col(cols, STRATEGY_COLS)
    label_col = find_col(cols, LABEL_COLS, ["label"])
    score_col = find_col(cols, SCORE_COLS, ["score"])
    year_col = find_col(cols, YEAR_COLS)
    code_col = find_col(cols, CODE_COLS)
    return strategy_col, label_col, score_col, year_col, code_col


def score_candidate(path: Path) -> tuple[int, dict[str, Any]]:
    info = {"path": str(path), "score": 0, "status": "scanned"}
    try:
        df = read_csv_auto(path, nrows=50000)
    except Exception as e:
        info["status"] = f"read_failed: {repr(e)}"
        return 0, info

    cols = list(df.columns)
    strategy_col, label_col, score_col, year_col, code_col = infer_prediction_columns(df)

    metric_summary = is_metric_summary_table(cols)

    matched = 0
    if strategy_col:
        matched = sum(int(match_target(df[strategy_col], t).sum()) for t in TARGETS)

    info.update({
        "columns": " | ".join(cols),
        "strategy_col": strategy_col,
        "label_col": label_col,
        "score_col": score_col,
        "year_col": year_col,
        "code_col": code_col,
        "row_count_sample": len(df),
        "matched_strategy_count": matched,
        "is_metric_summary_table": metric_summary,
        "has_required_prediction_columns": bool(strategy_col and label_col and score_col),
    })

    # Strict: prediction file must have strategy, label and score columns.
    if metric_summary:
        info["status"] = "skipped_metric_summary_table"
        return 0, info
    if not (strategy_col and label_col and score_col):
        info["status"] = "skipped_missing_required_prediction_columns"
        return 0, info
    if matched == 0:
        info["status"] = "skipped_no_target_strategy_rows"
        return 0, info

    score = 30
    lname = path.name.lower()
    if "topk" in lname:
        score += 5
    if "mda" in lname:
        score += 3
    if "pred" in lname:
        score += 5
    if "score" in lname:
        score += 2

    info["score"] = score
    info["status"] = "usable_prediction_file"
    return score, info


def choose_prediction_file() -> tuple[Path | None, pd.DataFrame]:
    infos = []
    best_path, best_score = None, -1

    for p in find_prediction_candidates():
        score, info = score_candidate(p)
        infos.append(info)
        if score > best_score:
            best_path, best_score = p, score

    diag = pd.DataFrame(infos).sort_values("score", ascending=False) if infos else pd.DataFrame()
    if best_score <= 0:
        return None, diag
    return best_path, diag


def compute_from_predictions(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = read_csv_auto(path)
    strategy_col, label_col, score_col, year_col, code_col = infer_prediction_columns(df)

    if strategy_col is None or label_col is None or score_col is None:
        raise RuntimeError(f"Cannot infer required prediction columns from {path}. Columns={list(df.columns)}")

    if year_col:
        df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
        if df[year_col].notna().any() and df[year_col].min() < 2021:
            df = df[df[year_col].between(2021, 2023)].copy()

    df[label_col] = pd.to_numeric(df[label_col], errors="coerce")
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    df = df.dropna(subset=[label_col, score_col]).copy()
    df[label_col] = df[label_col].astype(int)

    rows, pos_rows = [], []

    for target in TARGETS:
        sub = df[match_target(df[strategy_col], target)].copy()
        if sub.empty:
            rows.append({"source": "predictions", "status": "strategy_not_found", "strategy": target, "path": str(path)})
            continue

        n = len(sub)
        total_pos = int(sub[label_col].sum())
        top_n = max(1, int(n * 0.10))
        watch = sub.sort_values(score_col, ascending=False).head(top_n).copy()
        watch_pos = int(watch[label_col].sum())
        recall = watch_pos / total_pos if total_pos else np.nan

        rows.append({
            "source": "predictions",
            "status": "ok",
            "strategy": target,
            "path": str(path),
            "strategy_col": strategy_col,
            "label_col": label_col,
            "score_col": score_col,
            "year_col": year_col,
            "n_test_rows": n,
            "total_positives": total_pos,
            "top10_watchlist_size": top_n,
            "top10_positive_count": watch_pos,
            "raw_top10_recall": recall,
            "rounded4_top10_recall": round(float(recall), 4),
            "is_0_6418": round(float(recall), 4) == 0.6418,
        })

        wp = watch[watch[label_col] == 1].copy()
        wp["_audit_strategy"] = target
        wp["_audit_rank_in_positive_watchlist"] = range(1, len(wp) + 1)
        keep = ["_audit_strategy", "_audit_rank_in_positive_watchlist"]
        for c in [code_col, year_col, strategy_col, label_col, score_col]:
            if c and c in wp.columns and c not in keep:
                keep.append(c)
        pos_rows.append(wp[keep].copy())

    return pd.DataFrame(rows), (pd.concat(pos_rows, ignore_index=True) if pos_rows else pd.DataFrame())


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)"
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def write_report(final_vals: pd.DataFrame, pred_vals: pd.DataFrame, diag: pd.DataFrame, pred_path: Path | None) -> None:
    lines = ["# Top-10% Recall Audit for MD&A Top-k + News", ""]
    lines += ["## 1. Final Table Check", "", md_table(final_vals), ""]
    lines += ["## 2. Prediction / Score File", ""]
    if pred_path:
        lines.append(f"Selected prediction / score file: `{pred_path}`")
    else:
        lines.append("No usable prediction / score file was automatically identified.")
        lines.append("")
        lines.append("If you know the prediction file, rerun with:")
        lines.append("")
        lines.append('```powershell')
        lines.append('$env:TOPK_PREDICTION_PATH="path\\to\\prediction_file.csv"')
        lines.append("python src/35_check_top10_recall_ties.py")
        lines.append("Remove-Item Env:TOPK_PREDICTION_PATH")
        lines.append("```")
    lines.append("")
    lines += ["## 3. Raw Prediction-based Check", "", md_table(pred_vals), ""]

    if not pred_vals.empty and (pred_vals["status"] == "ok").all():
        a = pred_vals[pred_vals["strategy"] == "Random Top-k + News"].iloc[0]
        b = pred_vals[pred_vals["strategy"] == "Risk-word-only Top-k + News"].iloc[0]
        raw_equal = float(a["raw_top10_recall"]) == float(b["raw_top10_recall"])
        rounded_equal = round(float(a["raw_top10_recall"]), 4) == round(float(b["raw_top10_recall"]), 4)
        same_pos = int(a["top10_positive_count"]) == int(b["top10_positive_count"])

        lines += ["## 4. Direct Answers", ""]
        lines.append(f"1. Random Top-k + News Top-10% Recall: raw `{float(a['raw_top10_recall']):.16f}`, rounded4 `{round(float(a['raw_top10_recall']), 4):.4f}`.")
        lines.append(f"2. Risk-word-only Top-k + News Top-10% Recall: raw `{float(b['raw_top10_recall']):.16f}`, rounded4 `{round(float(b['raw_top10_recall']), 4):.4f}`.")
        lines.append(f"3. Same top-10% positive count: `{same_pos}`.")
        lines.append(f"4. Raw values exactly equal: `{raw_equal}`; rounded-to-4 values equal: `{rounded_equal}`.")
        if raw_equal:
            lines.append(f"5. Top-10% watchlist positive count: `{int(a['top10_positive_count'])}`; total positives: `{int(a['total_positives'])}`; recall = `{int(a['top10_positive_count'])}/{int(a['total_positives'])}`.")
        lines.append("")

    lines += ["## 5. Candidate Prediction Files Diagnostic", ""]
    if diag.empty:
        lines.append("(no candidates)")
    else:
        cols = [c for c in [
            "score", "status", "path", "strategy_col", "label_col", "score_col", "year_col",
            "matched_strategy_count", "row_count_sample", "is_metric_summary_table",
            "has_required_prediction_columns",
        ] if c in diag.columns]
        lines.append(md_table(diag[cols].head(50)))
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8-sig")


def main() -> None:
    final_vals = final_table_check()
    pred_path, diag = choose_prediction_file()

    if pred_path:
        pred_vals, pos_df = compute_from_predictions(pred_path)
    else:
        pred_vals, pos_df = pd.DataFrame(), pd.DataFrame()

    pd.concat([final_vals, pred_vals], ignore_index=True, sort=False).to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    if not pos_df.empty:
        pos_df.to_csv(OUT_WATCHLIST_POS, index=False, encoding="utf-8-sig")
    if not diag.empty:
        diag.to_csv(OUT_CANDIDATES, index=False, encoding="utf-8-sig")

    write_report(final_vals, pred_vals, diag, pred_path)

    print("Audit completed.")
    print("Report:", OUT_REPORT)
    print("Summary CSV:", OUT_SUMMARY)
    print("Candidates CSV:", OUT_CANDIDATES)
    print("Watchlist positive rows:", OUT_WATCHLIST_POS)
    print("Selected prediction file:", pred_path if pred_path else "None")


if __name__ == "__main__":
    main()
