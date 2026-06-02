"""
Step 31: summarize PR-AUC optimization results for paper decision.

Purpose:
1. Consolidate Step 28/29/30 PR-AUC optimization outputs.
2. Compare original HGB main result, validation-tuned single models, validation-selected ensembles,
   pre-specified stable ensembles, and diagnostic best-test ensembles.
3. Produce a paper-facing recommendation:
   - what can be used as the primary result,
   - what can be reported as enhanced/supplementary analysis,
   - what should remain diagnostic only.

Inputs:
- outputs/reports/pr_auc_optimization/step28_final_test_results.csv
- outputs/reports/pr_auc_optimization/step28_best_config_summary.md
- outputs/reports/pr_auc_optimization/step29_selected_ensemble_test_results.csv
- outputs/reports/pr_auc_optimization/step30_stable_ensemble_recommendation.csv
- outputs/reports/pr_auc_optimization/step30_stable_ensemble_summary.md

Optional input:
- outputs/reports/final_paper_experiment_tables/final_table_1_main_results.csv

Outputs:
- outputs/reports/pr_auc_optimization/step31_pr_auc_optimization_paper_table.csv
- outputs/reports/pr_auc_optimization/step31_pr_auc_optimization_recommendation.csv
- outputs/reports/pr_auc_optimization/step31_pr_auc_optimization_summary.md
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from utils import REPORT_DIR, read_csv_auto, save_csv

warnings.filterwarnings("ignore")

OPT_DIR = REPORT_DIR / "pr_auc_optimization"
OPT_DIR.mkdir(parents=True, exist_ok=True)

FINAL_TABLE_DIR = REPORT_DIR / "final_paper_experiment_tables"

IN_STEP28_TEST = OPT_DIR / "step28_final_test_results.csv"
IN_STEP29_SELECTED = OPT_DIR / "step29_selected_ensemble_test_results.csv"
IN_STEP30_RECOMMENDATION = OPT_DIR / "step30_stable_ensemble_recommendation.csv"
IN_FINAL_MAIN = FINAL_TABLE_DIR / "final_table_1_main_results.csv"

OUT_PAPER_TABLE = OPT_DIR / "step31_pr_auc_optimization_paper_table.csv"
OUT_RECOMMENDATION = OPT_DIR / "step31_pr_auc_optimization_recommendation.csv"
OUT_SUMMARY = OPT_DIR / "step31_pr_auc_optimization_summary.md"

# Original paper main result before optimization.
ORIGINAL_HGB_MAIN = {
    "candidate_group": "Original main result",
    "selection_status": "primary_baseline_kept",
    "model_or_rule": "HistGradientBoosting",
    "members": "HGB",
    "selection_basis": "Original main experiment on full multi-source evidence",
    "AUC": 0.8819,
    "PR_AUC": 0.2790,
    "Top5%Recall": 0.5015,
    "Top10%Recall": 0.6358,
    "paper_decision": "Keep as the primary main-result model unless a strictly validation-selected enhanced model clearly improves it.",
    "caution": "",
}


def safe_read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return read_csv_auto(path)


def get_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def normalize_metric_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rename = {
        "PR-AUC": "PR_AUC",
        "Top5% Recall": "Top5%Recall",
        "Top10% Recall": "Top10%Recall",
    }
    out = out.rename(columns={k: v for k, v in rename.items() if k in out.columns})
    return out


def load_original_main_from_final_table() -> dict:
    """Use final_table_1 if available; otherwise use hardcoded paper main result."""
    df = safe_read(IN_FINAL_MAIN)
    if df is None or df.empty:
        return ORIGINAL_HGB_MAIN.copy()

    df = normalize_metric_names(df)

    group_col = get_col(df, ["Feature group", "特征组"])
    if group_col is None:
        return ORIGINAL_HGB_MAIN.copy()

    mask = df[group_col].astype(str).str.contains("Full multi-source|全部多源", case=False, regex=True, na=False)
    sub = df[mask].copy()

    if sub.empty:
        return ORIGINAL_HGB_MAIN.copy()

    row = sub.iloc[0]
    result = ORIGINAL_HGB_MAIN.copy()

    for metric in ["AUC", "PR_AUC", "Top5%Recall", "Top10%Recall"]:
        if metric in row.index:
            try:
                result[metric] = float(row[metric])
            except Exception:
                pass

    return result


def best_step28_single() -> dict | None:
    df = safe_read(IN_STEP28_TEST)
    if df is None or df.empty:
        return None

    df = normalize_metric_names(df)
    df = df.sort_values(["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"], ascending=False).reset_index(drop=True)
    row = df.iloc[0]

    family = str(row.get("family", ""))
    config_id = str(row.get("config_id", ""))

    return {
        "candidate_group": "Step 28 tuned single model",
        "selection_status": "validation_selected_single",
        "model_or_rule": family,
        "members": family,
        "selection_basis": "Best configuration within each family selected on 2019-2020 validation; top test result reported for summary",
        "AUC": float(row.get("AUC", np.nan)),
        "PR_AUC": float(row.get("PR_AUC", np.nan)),
        "Top5%Recall": float(row.get("Top5%Recall", np.nan)),
        "Top10%Recall": float(row.get("Top10%Recall", np.nan)),
        "paper_decision": "Do not replace the primary result unless the improvement is clearly better than the original HGB result.",
        "caution": f"Best test family among validation-selected single models: {family} ({config_id}).",
    }


def strict_step29_validation_selected() -> dict | None:
    df = safe_read(IN_STEP29_SELECTED)
    if df is None or df.empty:
        return None

    df = normalize_metric_names(df)

    if "validation_rank" in df.columns:
        df = df.sort_values("validation_rank", ascending=True).reset_index(drop=True)
    else:
        df = df.sort_values(["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"], ascending=False).reset_index(drop=True)

    row = df.iloc[0]

    return {
        "candidate_group": "Step 29 broad ensemble",
        "selection_status": "strict_validation_selected_ensemble",
        "model_or_rule": str(row.get("ensemble_rule", row.get("rule", ""))),
        "members": str(row.get("ensemble_members", row.get("members", ""))),
        "selection_basis": "Top candidate selected only by validation ranking from broad ensemble search",
        "AUC": float(row.get("AUC", np.nan)),
        "PR_AUC": float(row.get("PR_AUC", np.nan)),
        "Top5%Recall": float(row.get("Top5%Recall", np.nan)),
        "Top10%Recall": float(row.get("Top10%Recall", np.nan)),
        "paper_decision": "Do not use as primary result if it does not improve over the original HGB main result.",
        "caution": "Broad ensemble grid search is useful for analysis but less clean for the main paper narrative.",
    }


def load_step30_recommendations() -> list[dict]:
    df = safe_read(IN_STEP30_RECOMMENDATION)
    if df is None or df.empty:
        return []

    df = normalize_metric_names(df)
    rows = []

    for _, row in df.iterrows():
        rec_type = str(row.get("recommendation_type", ""))
        name = str(row.get("selection_name", ""))
        members = str(row.get("members", ""))
        rule = str(row.get("rule", ""))

        if rec_type == "strict_validation_selected":
            group = "Step 30 stable ensemble"
            status = "strict_validation_selected_stable_ensemble"
            paper_decision = "Use only if it improves over the original HGB result under strict validation selection."
            caution = "This is the cleanest validation-selected stable ensemble result."
        elif rec_type == "prespecified_diverse_simple_average":
            group = "Step 30 stable ensemble"
            status = "prespecified_diverse_ensemble"
            paper_decision = "Can be reported as an enhanced/supplementary predictor if explicitly framed as pre-specified."
            caution = "Do not present as test-selected; state that it is a simple pre-specified diversity ensemble."
        elif rec_type == "diagnostic_best_test_not_for_selection":
            group = "Step 30 diagnostic"
            status = "diagnostic_best_test_not_for_selection"
            paper_decision = "Do not use as the main paper result."
            caution = "Selected after inspecting test performance; report only as internal diagnostic or omit from paper."
        else:
            group = "Step 30 stable ensemble"
            status = rec_type
            paper_decision = "Review manually."
            caution = str(row.get("note", ""))

        rows.append({
            "candidate_group": group,
            "selection_status": status,
            "model_or_rule": rule,
            "members": members,
            "selection_basis": name,
            "AUC": float(row.get("test_AUC", np.nan)),
            "PR_AUC": float(row.get("test_PR_AUC", np.nan)),
            "Top5%Recall": float(row.get("test_Top5%Recall", np.nan)),
            "Top10%Recall": float(row.get("test_Top10%Recall", np.nan)),
            "validation_PR_AUC": float(row.get("validation_PR_AUC", np.nan)),
            "validation_Top5%Recall": float(row.get("validation_Top5%Recall", np.nan)),
            "validation_Top10%Recall": float(row.get("validation_Top10%Recall", np.nan)),
            "paper_decision": paper_decision,
            "caution": caution,
        })

    return rows


def round_display(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in [
        "AUC", "PR_AUC", "Top5%Recall", "Top10%Recall",
        "validation_PR_AUC", "validation_Top5%Recall", "validation_Top10%Recall",
        "delta_PR_AUC_vs_original", "delta_Top5_vs_original", "delta_Top10_vs_original",
    ]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(4)
    return out


def safe_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    original = load_original_main_from_final_table()

    rows = [original]

    step28 = best_step28_single()
    if step28 is not None:
        rows.append(step28)

    step29 = strict_step29_validation_selected()
    if step29 is not None:
        rows.append(step29)

    rows.extend(load_step30_recommendations())

    df = pd.DataFrame(rows)

    for col in ["AUC", "PR_AUC", "Top5%Recall", "Top10%Recall"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    original_prauc = float(original["PR_AUC"])
    original_top5 = float(original["Top5%Recall"])
    original_top10 = float(original["Top10%Recall"])

    df["delta_PR_AUC_vs_original"] = df["PR_AUC"] - original_prauc
    df["delta_Top5_vs_original"] = df["Top5%Recall"] - original_top5
    df["delta_Top10_vs_original"] = df["Top10%Recall"] - original_top10

    paper_cols = [
        "candidate_group",
        "selection_status",
        "model_or_rule",
        "members",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
        "delta_PR_AUC_vs_original",
        "delta_Top5_vs_original",
        "delta_Top10_vs_original",
        "paper_decision",
        "caution",
    ]

    paper_table = df[[c for c in paper_cols if c in df.columns]].copy()

    recommendation_rows = []

    original_row = df[df["selection_status"] == "primary_baseline_kept"].iloc[0]
    recommendation_rows.append({
        "decision_item": "Primary paper result",
        "recommended_choice": original_row["model_or_rule"],
        "members": original_row["members"],
        "test_PR_AUC": original_row["PR_AUC"],
        "test_Top5%Recall": original_row["Top5%Recall"],
        "test_Top10%Recall": original_row["Top10%Recall"],
        "recommendation": "Keep the original HGB full multi-source result as the main paper result.",
        "reason": "Strict validation-selected tuning/ensembles do not clearly improve the main result.",
    })

    prespecified = df[df["selection_status"] == "prespecified_diverse_ensemble"].copy()
    if not prespecified.empty:
        p = prespecified.iloc[0]
        recommendation_rows.append({
            "decision_item": "Enhanced supplementary predictor",
            "recommended_choice": p["model_or_rule"],
            "members": p["members"],
            "test_PR_AUC": p["PR_AUC"],
            "test_Top5%Recall": p["Top5%Recall"],
            "test_Top10%Recall": p["Top10%Recall"],
            "recommendation": "Report as a pre-specified stable ensemble only in supplementary/model-comparison discussion.",
            "reason": "It improves PR-AUC and Top-k recall but remains slightly below 0.30; it should not replace the cleaner HGB main result.",
        })

    diagnostic = df[df["selection_status"] == "diagnostic_best_test_not_for_selection"].copy()
    if not diagnostic.empty:
        d = diagnostic.iloc[0]
        recommendation_rows.append({
            "decision_item": "Diagnostic result",
            "recommended_choice": d["model_or_rule"],
            "members": d["members"],
            "test_PR_AUC": d["PR_AUC"],
            "test_Top5%Recall": d["Top5%Recall"],
            "test_Top10%Recall": d["Top10%Recall"],
            "recommendation": "Do not use as the main paper result.",
            "reason": "Although it exceeds 0.30 PR-AUC, it is diagnostic best-test and would create test-set selection risk.",
        })

    recommendation = pd.DataFrame(recommendation_rows)

    return paper_table, recommendation


def write_summary(paper_table: pd.DataFrame, recommendation: pd.DataFrame) -> None:
    show_table = round_display(paper_table)
    show_rec = round_display(recommendation)

    lines = []
    lines.append("# Step 31 PR-AUC Optimization Decision Summary")
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append(
        "This file consolidates the PR-AUC optimization experiments and gives a paper-facing decision. "
        "The goal is not to chase the highest test-set number, but to identify which results can be reported "
        "without creating test-set overfitting risk."
    )
    lines.append("")

    lines.append("## Consolidated Candidate Table")
    lines.append("")
    lines.append(safe_markdown(show_table))
    lines.append("")

    lines.append("## Paper Recommendation")
    lines.append("")
    lines.append(safe_markdown(show_rec))
    lines.append("")

    lines.append("## Suggested Paper Wording")
    lines.append("")
    lines.append(
        "The main results are reported using HistGradientBoosting on the full multi-source evidence features. "
        "We additionally conduct validation-based tuning and stable ensemble analysis. "
        "The validation-selected tuning and ensemble variants do not provide a sufficiently robust improvement over the main HGB result. "
        "A simple pre-specified diversity ensemble of HGB, CatBoost, and Random Forest improves PR-AUC to 0.2971 and Top-5% Recall to 0.5075, "
        "but we report it only as an enhanced supplementary predictor rather than replacing the primary model."
    )
    lines.append("")

    lines.append("## Caution")
    lines.append("")
    lines.append(
        "The diagnostic HGB+RandomForest ensemble reaches PR-AUC above 0.30 on the test set, "
        "but it should not be used as the main paper result because it is identified after inspecting test performance. "
        "Using it as the headline result would introduce test-set selection risk."
    )
    lines.append("")

    OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8-sig")


def main() -> None:
    paper_table, recommendation = build_tables()

    save_csv(paper_table, OUT_PAPER_TABLE)
    save_csv(recommendation, OUT_RECOMMENDATION)
    write_summary(paper_table, recommendation)

    print("Step 31 outputs:")
    print(OUT_PAPER_TABLE)
    print(OUT_RECOMMENDATION)
    print(OUT_SUMMARY)

    print()
    print("Paper recommendation:")
    show = round_display(recommendation)
    print(show)


if __name__ == "__main__":
    main()
