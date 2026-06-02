"""
Step 29: validation-selected rank/probability ensemble.

Purpose:
1. Use Step 28 best-by-family validation-selected models.
2. Build probability-average and rank-average ensembles.
3. Select ensemble rules only on 2019-2020 validation PR-AUC.
4. Evaluate selected ensembles on 2021-2023 test without using test labels for selection.

Inputs:
- outputs/reports/pr_auc_optimization/step28_best_model_by_family.csv
- outputs/reports/pr_auc_optimization/step28_validation_predictions.csv
- outputs/reports/pr_auc_optimization/step28_test_predictions.csv

Outputs:
- outputs/reports/pr_auc_optimization/step29_ensemble_all_results.csv
- outputs/reports/pr_auc_optimization/step29_best_validation_ensembles.csv
- outputs/reports/pr_auc_optimization/step29_selected_ensemble_test_results.csv
- outputs/reports/pr_auc_optimization/step29_test_ensemble_predictions.csv
- outputs/reports/pr_auc_optimization/step29_ensemble_summary.md
"""

from __future__ import annotations

import itertools
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score

from utils import REPORT_DIR, read_csv_auto, save_csv

warnings.filterwarnings("ignore")

TARGET_COL = "risk_label_next_year"

OUTPUT_DIR = REPORT_DIR / "pr_auc_optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IN_BEST_BY_FAMILY = OUTPUT_DIR / "step28_best_model_by_family.csv"
IN_VAL_PREDS = OUTPUT_DIR / "step28_validation_predictions.csv"
IN_TEST_PREDS = OUTPUT_DIR / "step28_test_predictions.csv"

OUT_ALL_RESULTS = OUTPUT_DIR / "step29_ensemble_all_results.csv"
OUT_BEST_VALIDATION = OUTPUT_DIR / "step29_best_validation_ensembles.csv"
OUT_SELECTED_TEST = OUTPUT_DIR / "step29_selected_ensemble_test_results.csv"
OUT_TEST_PREDS = OUTPUT_DIR / "step29_test_ensemble_predictions.csv"
OUT_SUMMARY = OUTPUT_DIR / "step29_ensemble_summary.md"

RANDOM_SEED = 42
TOP_N_SELECT = 20
GRID_UNITS = 10  # weight step = 0.1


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
    y_pred = (y_score >= np.percentile(y_score, 95)).astype(int)

    out = {
        "AUC": np.nan,
        "PR_AUC": np.nan,
        "Precision_at_top5_cut": precision_score(y_true, y_pred, zero_division=0),
        "Recall_at_top5_cut": recall_score(y_true, y_pred, zero_division=0),
        "F1_at_top5_cut": f1_score(y_true, y_pred, zero_division=0),
        "Top5%Recall": topk_recall(y_true, y_score, 0.05),
        "Top10%Recall": topk_recall(y_true, y_score, 0.10),
    }
    if len(np.unique(y_true)) >= 2:
        out["AUC"] = float(roc_auc_score(y_true, y_score))
        out["PR_AUC"] = float(average_precision_score(y_true, y_score))
    return out


def normalized_rank(x: np.ndarray) -> np.ndarray:
    """Convert scores to ascending percentile ranks; higher score means higher risk."""
    s = pd.Series(np.asarray(x, dtype=float))
    return (s.rank(method="average").values - 1.0) / max(1, len(s) - 1)


def minmax_scale(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def weighted_sum(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return matrix @ weights


def integer_weight_vectors(k: int, total: int = GRID_UNITS):
    """Yield positive integer weights summing to total."""
    if k == 1:
        yield (total,)
        return

    def rec(remaining_k: int, remaining_total: int, prefix: tuple[int, ...]):
        if remaining_k == 1:
            if remaining_total > 0:
                yield prefix + (remaining_total,)
            return
        for w in range(1, remaining_total - remaining_k + 2):
            yield from rec(remaining_k - 1, remaining_total - w, prefix + (w,))

    yield from rec(k, total, tuple())


def safe_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def build_model_columns(best_by_family: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> list[dict]:
    specs = []
    for _, row in best_by_family.iterrows():
        family = str(row["family"])
        config_id = str(row["config_id"])
        val_col = f"val_prob_{family}_{config_id}"
        test_col = f"test_prob_{family}_{config_id}"

        if val_col not in val_df.columns:
            print(f"Warning: missing validation prediction column: {val_col}")
            continue
        if test_col not in test_df.columns:
            print(f"Warning: missing test prediction column: {test_col}")
            continue

        specs.append({
            "family": family,
            "config_id": config_id,
            "val_col": val_col,
            "test_col": test_col,
            "validation_PR_AUC": float(row.get("PR_AUC", np.nan)),
            "validation_Top5%Recall": float(row.get("Top5%Recall", np.nan)),
        })
    return specs


def get_score_matrix(df: pd.DataFrame, specs: list[dict], split: str, mode: str) -> np.ndarray:
    cols = [s[f"{split}_col"] for s in specs]
    mat = df[cols].astype(float).values
    if mode == "prob":
        return mat
    if mode == "rank":
        return np.column_stack([normalized_rank(mat[:, j]) for j in range(mat.shape[1])])
    if mode == "minmax":
        return np.column_stack([minmax_scale(mat[:, j]) for j in range(mat.shape[1])])
    raise ValueError(f"Unknown mode: {mode}")


def evaluate_single_models(y_val, y_test, val_df, test_df, specs):
    rows = []
    test_pred_out = test_df[["股票代码", "年份", TARGET_COL]].copy()

    for spec in specs:
        name = spec["family"]
        val_score = val_df[spec["val_col"]].astype(float).values
        test_score = test_df[spec["test_col"]].astype(float).values

        for split, y, score in [
            ("validation", y_val, val_score),
            ("test", y_test, test_score),
        ]:
            row = {
                "candidate_type": "single",
                "selection_name": name,
                "score_mode": "prob",
                "ensemble_members": name,
                "weights_json": json.dumps({name: 1.0}, ensure_ascii=False),
                "split": split,
                "num_members": 1,
                "selected_by_validation": False,
            }
            row.update(compute_metrics(y, score))
            rows.append(row)

        test_pred_out[f"single_{name}"] = test_score

    return rows, test_pred_out


def evaluate_ensembles(y_val, y_test, val_df, test_df, specs):
    rows = []
    candidates_for_test = {}

    model_names = [s["family"] for s in specs]
    n_models = len(specs)

    # single-model validation PR-AUC weights, only used in prauc_weighted rules
    val_prauc = np.array([
        max(0.0, float(s.get("validation_PR_AUC", 0.0)))
        for s in specs
    ])
    if val_prauc.sum() <= 0:
        val_prauc = np.ones(n_models)

    for k in range(2, n_models + 1):
        for idx_tuple in itertools.combinations(range(n_models), k):
            sub_specs = [specs[i] for i in idx_tuple]
            sub_names = [s["family"] for s in sub_specs]
            member_name = "+".join(sub_names)

            for score_mode in ["prob", "rank", "minmax"]:
                val_mat = get_score_matrix(val_df, sub_specs, "val", score_mode)
                test_mat = get_score_matrix(test_df, sub_specs, "test", score_mode)

                # 1. simple average
                weights = np.ones(k) / k
                for rule_name, w in [
                    ("simple_average", weights),
                    ("validation_prauc_weighted", val_prauc[list(idx_tuple)] / val_prauc[list(idx_tuple)].sum()),
                ]:
                    val_score = weighted_sum(val_mat, w)
                    test_score = weighted_sum(test_mat, w)

                    weights_dict = {
                        sub_names[i]: float(w[i])
                        for i in range(k)
                    }

                    for split, y, score in [
                        ("validation", y_val, val_score),
                        ("test", y_test, test_score),
                    ]:
                        row = {
                            "candidate_type": "ensemble",
                            "selection_name": f"{rule_name}_{score_mode}_{member_name}",
                            "score_mode": score_mode,
                            "ensemble_rule": rule_name,
                            "ensemble_members": member_name,
                            "weights_json": json.dumps(weights_dict, ensure_ascii=False),
                            "split": split,
                            "num_members": k,
                            "selected_by_validation": False,
                        }
                        row.update(compute_metrics(y, score))
                        rows.append(row)

                    candidates_for_test[f"{rule_name}_{score_mode}_{member_name}"] = {
                        "test_score": test_score,
                        "weights_json": json.dumps(weights_dict, ensure_ascii=False),
                        "score_mode": score_mode,
                        "ensemble_rule": rule_name,
                        "ensemble_members": member_name,
                    }

                # 2. validation grid search weights
                # Limit grid search to k <= 5 to avoid excessive candidates; for k=6 it is still OK but less interpretable.
                if k <= 5:
                    best_grid = None
                    for int_w in integer_weight_vectors(k, GRID_UNITS):
                        w = np.asarray(int_w, dtype=float) / GRID_UNITS
                        val_score = weighted_sum(val_mat, w)
                        metrics = compute_metrics(y_val, val_score)
                        key = (
                            metrics["PR_AUC"],
                            metrics["Top5%Recall"],
                            metrics["Top10%Recall"],
                            metrics["AUC"],
                        )
                        if best_grid is None or key > best_grid["key"]:
                            best_grid = {
                                "weights": w,
                                "metrics": metrics,
                                "val_score": val_score,
                                "key": key,
                            }

                    if best_grid is not None:
                        w = best_grid["weights"]
                        test_score = weighted_sum(test_mat, w)
                        weights_dict = {
                            sub_names[i]: float(w[i])
                            for i in range(k)
                        }
                        rule_name = "validation_grid_weighted"
                        selection_name = f"{rule_name}_{score_mode}_{member_name}"

                        for split, y, score in [
                            ("validation", y_val, best_grid["val_score"]),
                            ("test", y_test, test_score),
                        ]:
                            row = {
                                "candidate_type": "ensemble",
                                "selection_name": selection_name,
                                "score_mode": score_mode,
                                "ensemble_rule": rule_name,
                                "ensemble_members": member_name,
                                "weights_json": json.dumps(weights_dict, ensure_ascii=False),
                                "split": split,
                                "num_members": k,
                                "selected_by_validation": False,
                            }
                            row.update(compute_metrics(y, score))
                            rows.append(row)

                        candidates_for_test[selection_name] = {
                            "test_score": test_score,
                            "weights_json": json.dumps(weights_dict, ensure_ascii=False),
                            "score_mode": score_mode,
                            "ensemble_rule": rule_name,
                            "ensemble_members": member_name,
                        }

    return rows, candidates_for_test


def select_best_validation_candidates(results: pd.DataFrame, top_n: int = TOP_N_SELECT) -> pd.DataFrame:
    val = results[results["split"] == "validation"].copy()
    val = val.sort_values(
        ["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"],
        ascending=False,
    ).reset_index(drop=True)

    # Avoid many near-duplicate grid rules by keeping top N distinct names.
    best = val.head(top_n).copy()
    best["validation_rank"] = np.arange(1, len(best) + 1)
    return best


def build_selected_test_results(results: pd.DataFrame, best_val: pd.DataFrame) -> pd.DataFrame:
    test = results[results["split"] == "test"].copy()
    selected_names = list(best_val["selection_name"])
    out = test[test["selection_name"].isin(selected_names)].copy()
    rank_map = dict(zip(best_val["selection_name"], best_val["validation_rank"]))
    out["validation_rank"] = out["selection_name"].map(rank_map)
    out = out.sort_values("validation_rank").reset_index(drop=True)
    return out


def write_summary(best_val: pd.DataFrame, selected_test: pd.DataFrame, specs: list[dict]):
    cols = [
        "validation_rank",
        "candidate_type",
        "selection_name",
        "score_mode",
        "ensemble_rule",
        "ensemble_members",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
        "AUC",
    ]

    show_val = best_val[[c for c in cols if c in best_val.columns]].copy()
    show_test = selected_test[[c for c in cols if c in selected_test.columns]].copy()

    for df in [show_val, show_test]:
        for col in ["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").round(4)

    best_test_by_validation = selected_test.sort_values("validation_rank").head(1)

    lines = []
    lines.append("# Step 29 Validation-selected Ensemble Summary")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- Best-by-family models from Step 28: {len(specs)}")
    lines.append("- Ensemble candidates are selected only on 2019-2020 validation results.")
    lines.append("- Test results are reported on 2021-2023 without using test labels for selection.")
    lines.append("")
    lines.append("## Model Families Used")
    lines.append("")
    for s in specs:
        lines.append(f"- {s['family']}: {s['config_id']}, validation PR-AUC={s['validation_PR_AUC']:.4f}")
    lines.append("")

    lines.append("## Top Validation Candidates")
    lines.append("")
    lines.append(safe_markdown(show_val))
    lines.append("")

    lines.append("## Corresponding Test Results for Top Validation Candidates")
    lines.append("")
    lines.append(safe_markdown(show_test))
    lines.append("")

    if not best_test_by_validation.empty:
        row = best_test_by_validation.iloc[0]
        lines.append("## Validation-selected Final Candidate")
        lines.append("")
        lines.append(f"- Selection name: {row['selection_name']}")
        lines.append(f"- Members: {row.get('ensemble_members', '')}")
        lines.append(f"- Rule: {row.get('ensemble_rule', 'single')}")
        lines.append(f"- Score mode: {row.get('score_mode', '')}")
        lines.append(f"- Test AUC: {row['AUC']:.4f}")
        lines.append(f"- Test PR-AUC: {row['PR_AUC']:.4f}")
        lines.append(f"- Test Top-5% Recall: {row['Top5%Recall']:.4f}")
        lines.append(f"- Test Top-10% Recall: {row['Top10%Recall']:.4f}")
        lines.append("")

    OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8-sig")


def main():
    for path in [IN_BEST_BY_FAMILY, IN_VAL_PREDS, IN_TEST_PREDS]:
        if not path.exists():
            raise RuntimeError(f"Missing required input: {path}")

    best_by_family = read_csv_auto(IN_BEST_BY_FAMILY)
    val_df = read_csv_auto(IN_VAL_PREDS)
    test_df = read_csv_auto(IN_TEST_PREDS)

    if TARGET_COL not in val_df.columns or TARGET_COL not in test_df.columns:
        raise RuntimeError(f"Missing target column {TARGET_COL} in prediction files.")

    y_val = pd.to_numeric(val_df[TARGET_COL], errors="coerce").fillna(0).astype(int).values
    y_test = pd.to_numeric(test_df[TARGET_COL], errors="coerce").fillna(0).astype(int).values

    specs = build_model_columns(best_by_family, val_df, test_df)
    if len(specs) < 2:
        raise RuntimeError("Need at least two best-by-family models with prediction columns for ensemble.")

    print("Best-by-family models available for ensemble:")
    for s in specs:
        print(f"  - {s['family']} | {s['config_id']} | val PR-AUC={s['validation_PR_AUC']:.4f}")

    rows_single, test_pred_out = evaluate_single_models(y_val, y_test, val_df, test_df, specs)
    rows_ens, ensemble_test_scores = evaluate_ensembles(y_val, y_test, val_df, test_df, specs)

    results = pd.DataFrame(rows_single + rows_ens)
    best_val = select_best_validation_candidates(results, TOP_N_SELECT)
    selected_test = build_selected_test_results(results, best_val)

    # Save top validation candidate test predictions for convenient inspection
    for _, row in best_val.head(10).iterrows():
        name = row["selection_name"]
        if name in ensemble_test_scores:
            safe_col = "ens_" + "".join([ch if ch.isalnum() else "_" for ch in name])[:120]
            test_pred_out[safe_col] = ensemble_test_scores[name]["test_score"]

    save_csv(results, OUT_ALL_RESULTS)
    save_csv(best_val, OUT_BEST_VALIDATION)
    save_csv(selected_test, OUT_SELECTED_TEST)
    save_csv(test_pred_out, OUT_TEST_PREDS)
    write_summary(best_val, selected_test, specs)

    print("\nOutputs written to:")
    print(OUT_ALL_RESULTS)
    print(OUT_BEST_VALIDATION)
    print(OUT_SELECTED_TEST)
    print(OUT_TEST_PREDS)
    print(OUT_SUMMARY)

    print("\nTop validation-selected candidates and corresponding test performance:")
    display_cols = [
        "validation_rank", "selection_name", "PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"
    ]
    print(selected_test[display_cols].head(10))


if __name__ == "__main__":
    main()
