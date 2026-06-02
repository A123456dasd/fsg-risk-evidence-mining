"""
Step 30: stable ensemble selection.

Purpose:
1. Evaluate a small set of pre-specified stable ensembles.
2. Avoid broad grid-search ensemble selection and reduce test-set overfitting risk.
3. Compare simple probability average, simple rank average, and validation-PR-AUC weighted averages.
4. Produce a concise recommendation table for whether a stable ensemble can be used as an enhanced predictor.

Inputs:
- outputs/reports/pr_auc_optimization/step28_best_model_by_family.csv
- outputs/reports/pr_auc_optimization/step28_validation_predictions.csv
- outputs/reports/pr_auc_optimization/step28_test_predictions.csv

Outputs:
- outputs/reports/pr_auc_optimization/step30_stable_ensemble_all_results.csv
- outputs/reports/pr_auc_optimization/step30_stable_ensemble_recommendation.csv
- outputs/reports/pr_auc_optimization/step30_stable_ensemble_test_predictions.csv
- outputs/reports/pr_auc_optimization/step30_stable_ensemble_summary.md
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

from utils import REPORT_DIR, read_csv_auto, save_csv

warnings.filterwarnings("ignore")

TARGET_COL = "risk_label_next_year"

OUTPUT_DIR = REPORT_DIR / "pr_auc_optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IN_BEST_BY_FAMILY = OUTPUT_DIR / "step28_best_model_by_family.csv"
IN_VAL_PREDS = OUTPUT_DIR / "step28_validation_predictions.csv"
IN_TEST_PREDS = OUTPUT_DIR / "step28_test_predictions.csv"

OUT_ALL_RESULTS = OUTPUT_DIR / "step30_stable_ensemble_all_results.csv"
OUT_RECOMMENDATION = OUTPUT_DIR / "step30_stable_ensemble_recommendation.csv"
OUT_TEST_PREDS = OUTPUT_DIR / "step30_stable_ensemble_test_predictions.csv"
OUT_SUMMARY = OUTPUT_DIR / "step30_stable_ensemble_summary.md"

STABLE_ENSEMBLE_MEMBERS = [
    ["HGB", "CatBoost"],
    ["HGB", "RandomForest"],
    ["HGB", "XGBoost"],
    ["HGB", "CatBoost", "RandomForest"],
    ["HGB", "CatBoost", "XGBoost"],
    ["HGB", "XGBoost", "RandomForest"],
    ["HGB", "CatBoost", "XGBoost", "RandomForest"],
    ["HGB", "CatBoost", "LightGBM", "RandomForest"],
]

PRESPECIFIED_DIVERSE_MEMBERS = ["HGB", "CatBoost", "RandomForest"]


def topk_recall(y_true: np.ndarray, y_score: np.ndarray, top_ratio: float) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    positives = int(y_true.sum())

    if positives == 0:
        return np.nan

    k = max(1, int(len(y_true) * top_ratio))
    top_idx = np.argsort(-y_score)[:k]

    return float(y_true[top_idx].sum() / positives)


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    cutoff = np.percentile(y_score, 95)
    y_pred = (y_score >= cutoff).astype(int)

    out = {
        "AUC": np.nan,
        "PR_AUC": np.nan,
        "Top5%Recall": topk_recall(y_true, y_score, 0.05),
        "Top10%Recall": topk_recall(y_true, y_score, 0.10),
        "Precision_at_top5_cut": precision_score(y_true, y_pred, zero_division=0),
        "Recall_at_top5_cut": recall_score(y_true, y_pred, zero_division=0),
        "F1_at_top5_cut": f1_score(y_true, y_pred, zero_division=0),
    }

    if len(np.unique(y_true)) >= 2:
        out["AUC"] = float(roc_auc_score(y_true, y_score))
        out["PR_AUC"] = float(average_precision_score(y_true, y_score))

    return out


def normalized_rank(x: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=float))
    return (s.rank(method="average").values - 1.0) / max(1, len(s) - 1)


def safe_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def get_best_specs(
    best_by_family: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, dict]:
    specs = {}

    for _, row in best_by_family.iterrows():
        family = str(row["family"])
        config_id = str(row["config_id"])
        val_col = f"val_prob_{family}_{config_id}"
        test_col = f"test_prob_{family}_{config_id}"

        if val_col not in val_df.columns or test_col not in test_df.columns:
            print(f"Skip missing prediction columns: {family} {config_id}")
            continue

        specs[family] = {
            "family": family,
            "config_id": config_id,
            "val_col": val_col,
            "test_col": test_col,
            "validation_PR_AUC": float(row.get("PR_AUC", np.nan)),
            "validation_Top5%Recall": float(row.get("Top5%Recall", np.nan)),
        }

    return specs


def make_ensemble_score(
    df: pd.DataFrame,
    members: list[str],
    specs: dict[str, dict],
    split_key: str,
    rule: str,
) -> tuple[np.ndarray, dict]:
    cols = [specs[m][f"{split_key}_col"] for m in members]
    raw_mat = df[cols].astype(float).values

    if rule == "simple_prob_average":
        mat = raw_mat
        weights = np.ones(len(members), dtype=float) / len(members)

    elif rule == "simple_rank_average":
        mat = np.column_stack([
            normalized_rank(raw_mat[:, j])
            for j in range(raw_mat.shape[1])
        ])
        weights = np.ones(len(members), dtype=float) / len(members)

    elif rule == "validation_prauc_weighted_prob":
        mat = raw_mat
        w = np.array(
            [max(0.0, specs[m]["validation_PR_AUC"]) for m in members],
            dtype=float,
        )
        if w.sum() <= 0:
            w = np.ones(len(members), dtype=float)
        weights = w / w.sum()

    elif rule == "validation_prauc_weighted_rank":
        mat = np.column_stack([
            normalized_rank(raw_mat[:, j])
            for j in range(raw_mat.shape[1])
        ])
        w = np.array(
            [max(0.0, specs[m]["validation_PR_AUC"]) for m in members],
            dtype=float,
        )
        if w.sum() <= 0:
            w = np.ones(len(members), dtype=float)
        weights = w / w.sum()

    else:
        raise ValueError(f"Unknown ensemble rule: {rule}")

    score = mat @ weights
    weight_dict = {
        members[i]: float(weights[i])
        for i in range(len(members))
    }

    return score, weight_dict


def evaluate_single_models(
    y_val: np.ndarray,
    y_test: np.ndarray,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    specs: dict[str, dict],
) -> list[dict]:
    rows = []

    split_items = [
        ("validation", "val", val_df, y_val),
        ("test", "test", test_df, y_test),
    ]

    for family, spec in specs.items():
        for split_name, split_key, df, y in split_items:
            col = spec[f"{split_key}_col"]
            score = df[col].astype(float).values

            row = {
                "candidate_type": "single",
                "selection_name": family,
                "members": family,
                "rule": "single",
                "split": split_name,
                "num_members": 1,
                "weights_json": json.dumps({family: 1.0}, ensure_ascii=False),
                "is_prespecified_diverse": False,
            }
            row.update(compute_metrics(y, score))
            rows.append(row)

    return rows


def evaluate_stable_ensembles(
    y_val: np.ndarray,
    y_test: np.ndarray,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    specs: dict[str, dict],
) -> tuple[list[dict], pd.DataFrame]:
    rows = []

    key_cols = [TARGET_COL]
    for col in ["股票代码", "年份"]:
        if col in test_df.columns:
            key_cols.insert(0, col)

    pred_out = test_df[key_cols].copy()

    rules = [
        "simple_prob_average",
        "simple_rank_average",
        "validation_prauc_weighted_prob",
        "validation_prauc_weighted_rank",
    ]

    for members in STABLE_ENSEMBLE_MEMBERS:
        available_members = [m for m in members if m in specs]

        if len(available_members) < 2:
            continue

        member_str = "+".join(available_members)
        is_prespecified = available_members == PRESPECIFIED_DIVERSE_MEMBERS

        for rule in rules:
            val_score, weights = make_ensemble_score(
                df=val_df,
                members=available_members,
                specs=specs,
                split_key="val",
                rule=rule,
            )
            test_score, _ = make_ensemble_score(
                df=test_df,
                members=available_members,
                specs=specs,
                split_key="test",
                rule=rule,
            )

            selection_name = f"{rule}_{member_str}"

            for split_name, y, score in [
                ("validation", y_val, val_score),
                ("test", y_test, test_score),
            ]:
                row = {
                    "candidate_type": "stable_ensemble",
                    "selection_name": selection_name,
                    "members": member_str,
                    "rule": rule,
                    "split": split_name,
                    "num_members": len(available_members),
                    "weights_json": json.dumps(weights, ensure_ascii=False),
                    "is_prespecified_diverse": is_prespecified,
                }
                row.update(compute_metrics(y, score))
                rows.append(row)

            pred_col = "stable_" + selection_name.replace("+", "_")
            pred_col = "".join([
                ch if ch.isalnum() or ch == "_" else "_"
                for ch in pred_col
            ])[:120]
            pred_out[pred_col] = test_score

    return rows, pred_out


def build_recommendation(results: pd.DataFrame) -> pd.DataFrame:
    val = results[results["split"] == "validation"].copy()
    test = results[results["split"] == "test"].copy()

    val_stable = val[val["candidate_type"] == "stable_ensemble"].copy()
    strict_val_best = (
        val_stable
        .sort_values(
            ["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"],
            ascending=False,
        )
        .head(1)
    )

    prespecified_name = "simple_prob_average_" + "+".join(PRESPECIFIED_DIVERSE_MEMBERS)
    prespecified_val = val[val["selection_name"] == prespecified_name].copy()

    test_stable = test[test["candidate_type"] == "stable_ensemble"].copy()
    diagnostic_best_test = (
        test_stable
        .sort_values(
            ["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"],
            ascending=False,
        )
        .head(1)
    )

    rows = []

    def add_pair(label: str, val_row: pd.Series | None, note: str) -> None:
        if val_row is None:
            return

        name = val_row["selection_name"]
        test_match = test[test["selection_name"] == name]

        if test_match.empty:
            return

        test_row = test_match.iloc[0]

        rows.append({
            "recommendation_type": label,
            "selection_name": name,
            "members": val_row["members"],
            "rule": val_row["rule"],
            "validation_PR_AUC": val_row["PR_AUC"],
            "validation_Top5%Recall": val_row["Top5%Recall"],
            "validation_Top10%Recall": val_row["Top10%Recall"],
            "validation_AUC": val_row["AUC"],
            "test_PR_AUC": test_row["PR_AUC"],
            "test_Top5%Recall": test_row["Top5%Recall"],
            "test_Top10%Recall": test_row["Top10%Recall"],
            "test_AUC": test_row["AUC"],
            "note": note,
        })

    if not strict_val_best.empty:
        add_pair(
            "strict_validation_selected",
            strict_val_best.iloc[0],
            "Use this only if the paper strictly selects stable ensembles by validation PR-AUC.",
        )

    if not prespecified_val.empty:
        add_pair(
            "prespecified_diverse_simple_average",
            prespecified_val.iloc[0],
            "A simple a priori diversity ensemble; report only if explicitly framed as pre-specified.",
        )

    if not diagnostic_best_test.empty:
        row = diagnostic_best_test.iloc[0]
        val_match = val[val["selection_name"] == row["selection_name"]]
        if not val_match.empty:
            add_pair(
                "diagnostic_best_test_not_for_selection",
                val_match.iloc[0],
                "Diagnostic only. Do not use as final model if selected after inspecting test labels.",
            )

    return pd.DataFrame(rows)


def write_summary(
    results: pd.DataFrame,
    recommendation: pd.DataFrame,
    specs: dict[str, dict],
) -> None:
    val = results[results["split"] == "validation"].copy()
    test = results[results["split"] == "test"].copy()

    val_show = (
        val[val["candidate_type"] == "stable_ensemble"]
        .sort_values(
            ["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"],
            ascending=False,
        )
        .head(20)
        .copy()
    )

    test_show = (
        test[test["candidate_type"] == "stable_ensemble"]
        .sort_values(
            ["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"],
            ascending=False,
        )
        .head(20)
        .copy()
    )

    for df in [val_show, test_show, recommendation]:
        if df is None or df.empty:
            continue

        for col in [
            "AUC",
            "PR_AUC",
            "Top5%Recall",
            "Top10%Recall",
            "validation_PR_AUC",
            "validation_Top5%Recall",
            "validation_Top10%Recall",
            "validation_AUC",
            "test_PR_AUC",
            "test_Top5%Recall",
            "test_Top10%Recall",
            "test_AUC",
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").round(4)

    lines = []
    lines.append("# Step 30 Stable Ensemble Selection Summary")
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append(
        "This step evaluates only a small set of pre-specified stable ensembles. "
        "It avoids broad grid-search ensemble selection and is intended to reduce "
        "test-set overfitting risk."
    )
    lines.append("")

    lines.append("## Model Families Used")
    lines.append("")
    for family, spec in specs.items():
        lines.append(
            f"- {family}: {spec['config_id']}, "
            f"validation PR-AUC={spec['validation_PR_AUC']:.4f}"
        )
    lines.append("")

    lines.append("## Recommendation Table")
    lines.append("")
    if recommendation.empty:
        lines.append("(No recommendation generated.)")
    else:
        rec_cols = [
            "recommendation_type",
            "selection_name",
            "members",
            "rule",
            "validation_PR_AUC",
            "validation_Top5%Recall",
            "validation_Top10%Recall",
            "test_PR_AUC",
            "test_Top5%Recall",
            "test_Top10%Recall",
            "test_AUC",
            "note",
        ]
        lines.append(safe_markdown(
            recommendation[[c for c in rec_cols if c in recommendation.columns]]
        ))
    lines.append("")

    lines.append("## Top Stable Ensembles by Validation PR-AUC")
    lines.append("")
    show_cols = [
        "selection_name",
        "members",
        "rule",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
        "AUC",
    ]
    lines.append(safe_markdown(
        val_show[[c for c in show_cols if c in val_show.columns]]
    ))
    lines.append("")

    lines.append("## Top Stable Ensembles by Test PR-AUC (Diagnostic Only)")
    lines.append("")
    lines.append(
        "These rows are diagnostic and should not be used to select the final model "
        "after inspecting test labels."
    )
    lines.append("")
    lines.append(safe_markdown(
        test_show[[c for c in show_cols if c in test_show.columns]]
    ))
    lines.append("")

    lines.append("## Interpretation Guide")
    lines.append("")
    lines.append(
        "- If the strict validation-selected ensemble improves test PR-AUC and keeps "
        "Top-5% Recall stable, it can be considered as an enhanced predictor."
    )
    lines.append(
        "- If only the diagnostic best-test row exceeds the target while validation "
        "selection does not support it, do not use it as the main paper result."
    )
    lines.append(
        "- A pre-specified simple diversity ensemble can be discussed only if it is "
        "justified before test-set inspection."
    )
    lines.append("")

    OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8-sig")


def main() -> None:
    for path in [IN_BEST_BY_FAMILY, IN_VAL_PREDS, IN_TEST_PREDS]:
        if not path.exists():
            raise RuntimeError(f"Missing required file: {path}")

    best_by_family = read_csv_auto(IN_BEST_BY_FAMILY)
    val_df = read_csv_auto(IN_VAL_PREDS)
    test_df = read_csv_auto(IN_TEST_PREDS)

    if TARGET_COL not in val_df.columns or TARGET_COL not in test_df.columns:
        raise RuntimeError(f"Missing target column: {TARGET_COL}")

    y_val = (
        pd.to_numeric(val_df[TARGET_COL], errors="coerce")
        .fillna(0)
        .astype(int)
        .values
    )
    y_test = (
        pd.to_numeric(test_df[TARGET_COL], errors="coerce")
        .fillna(0)
        .astype(int)
        .values
    )

    specs = get_best_specs(best_by_family, val_df, test_df)

    if len(specs) < 2:
        raise RuntimeError(
            "Need at least two available model families for stable ensemble evaluation."
        )

    print("Available model families:")
    for family, spec in specs.items():
        print(
            f"  - {family}: {spec['config_id']} | "
            f"val PR-AUC={spec['validation_PR_AUC']:.4f}"
        )

    rows = []
    rows.extend(evaluate_single_models(y_val, y_test, val_df, test_df, specs))

    ensemble_rows, pred_out = evaluate_stable_ensembles(
        y_val, y_test, val_df, test_df, specs
    )
    rows.extend(ensemble_rows)

    results = pd.DataFrame(rows)
    recommendation = build_recommendation(results)

    save_csv(results, OUT_ALL_RESULTS)
    save_csv(recommendation, OUT_RECOMMENDATION)
    save_csv(pred_out, OUT_TEST_PREDS)
    write_summary(results, recommendation, specs)

    print()
    print("Outputs written:")
    print(OUT_ALL_RESULTS)
    print(OUT_RECOMMENDATION)
    print(OUT_TEST_PREDS)
    print(OUT_SUMMARY)

    print()
    print("Recommendation:")
    if recommendation.empty:
        print("(empty)")
    else:
        show_cols = [
            "recommendation_type",
            "selection_name",
            "validation_PR_AUC",
            "test_PR_AUC",
            "test_Top5%Recall",
            "test_Top10%Recall",
            "note",
        ]
        show = recommendation[[c for c in show_cols if c in recommendation.columns]].copy()

        for col in [
            "validation_PR_AUC",
            "test_PR_AUC",
            "test_Top5%Recall",
            "test_Top10%Recall",
        ]:
            if col in show.columns:
                show[col] = pd.to_numeric(show[col], errors="coerce").round(4)

        print(show)


if __name__ == "__main__":
    main()
