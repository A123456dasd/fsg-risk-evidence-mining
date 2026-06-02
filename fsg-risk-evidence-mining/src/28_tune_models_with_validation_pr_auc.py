"""
Step 28: validation-based PR-AUC tuning for full multi-source evidence.

Split:
- train: 2010-2018
- validation: 2019-2020
- final train: 2010-2020
- test: 2021-2023

Input:
- data/processed/firm_year_dataset_v3.csv

Outputs:
- outputs/reports/pr_auc_optimization/step28_*.csv/.md
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline

from utils import PROCESSED_DIR, REPORT_DIR, read_csv_auto, save_csv, normalize_code_column

warnings.filterwarnings("ignore")

TARGET_COL = "risk_label_next_year"
DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v3.csv"
OUTPUT_DIR = REPORT_DIR / "pr_auc_optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_ALL_RESULTS = OUTPUT_DIR / "step28_validation_tuning_all_results.csv"
OUT_BEST_BY_FAMILY = OUTPUT_DIR / "step28_best_model_by_family.csv"
OUT_FINAL_TEST = OUTPUT_DIR / "step28_final_test_results.csv"
OUT_VAL_PREDS = OUTPUT_DIR / "step28_validation_predictions.csv"
OUT_TEST_PREDS = OUTPUT_DIR / "step28_test_predictions.csv"
OUT_SUMMARY_MD = OUTPUT_DIR / "step28_best_config_summary.md"

TRAIN_START, TRAIN_END = 2010, 2018
VAL_START, VAL_END = 2019, 2020
FINAL_TRAIN_START, FINAL_TRAIN_END = 2010, 2020
TEST_START, TEST_END = 2021, 2023
RANDOM_SEED = 42

HAS_XGB = HAS_LGBM = HAS_CAT = False
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:
    LGBMClassifier = None
try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except Exception:
    CatBoostClassifier = None


def make_unique_columns(columns: list[str]) -> list[str]:
    seen, out = {}, []
    for col in columns:
        if col not in seen:
            seen[col] = 0
            out.append(col)
        else:
            seen[col] += 1
            out.append(f"{col}_{seen[col]}")
    return out


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def is_numeric_usable(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and safe_numeric(df[col]).notna().sum() > 0


def deduplicate_keep_order(cols: list[str]) -> list[str]:
    seen, out = set(), []
    for col in cols:
        if col not in seen:
            out.append(col)
            seen.add(col)
    return out


def to_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df[cols].copy()
    for col in out.columns:
        out[col] = safe_numeric(out[col])
    return out


def topk_recall(y_true: np.ndarray, y_prob: np.ndarray, top_ratio: float) -> float:
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    positives = int(y_true.sum())
    if positives == 0:
        return np.nan
    k = max(1, int(len(y_true) * top_ratio))
    top_idx = np.argsort(-y_prob)[:k]
    return float(y_true[top_idx].sum() / positives)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    out = {
        "AUC": np.nan,
        "PR_AUC": np.nan,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Top5%Recall": topk_recall(y_true, y_prob, 0.05),
        "Top10%Recall": topk_recall(y_true, y_prob, 0.10),
    }
    if len(np.unique(y_true)) >= 2:
        out["AUC"] = float(roc_auc_score(y_true, y_prob))
        out["PR_AUC"] = float(average_precision_score(y_true, y_prob))
    return out


def make_sample_weight(y: np.ndarray, mode: str) -> np.ndarray | None:
    y = np.asarray(y)
    if mode == "none":
        return None
    n_pos = max(1, int((y == 1).sum()))
    n_neg = max(1, int((y == 0).sum()))
    ratio = n_neg / n_pos
    mapping = {
        "pos_3": 3.0,
        "pos_5": 5.0,
        "pos_10": 10.0,
        "pos_20": 20.0,
        "balanced_sqrt": math.sqrt(ratio),
        "balanced_full": min(ratio, 50.0),
    }
    if mode not in mapping:
        raise ValueError(f"Unknown weight mode: {mode}")
    w = np.ones_like(y, dtype=float)
    w[y == 1] = mapping[mode]
    return w


def fit_pipeline(model: Pipeline, x_train: pd.DataFrame, y_train: np.ndarray, weight_mode: str) -> Pipeline:
    weights = make_sample_weight(y_train, weight_mode)
    if weights is None:
        model.fit(x_train, y_train)
    else:
        model.fit(x_train, y_train, clf__sample_weight=weights)
    return model


@dataclass
class ModelConfig:
    family: str
    config_id: str
    params: dict[str, Any]
    weight_mode: str = "none"


def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise RuntimeError(f"Dataset not found: {DATASET_PATH}")
    df = read_csv_auto(DATASET_PATH)
    df.columns = make_unique_columns(list(df.columns))
    df = normalize_code_column(df)
    if "年份" not in df.columns:
        raise ValueError("Missing column: 年份")
    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COL}")
    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=["股票代码", "年份", TARGET_COL]).copy()
    df["年份"] = df["年份"].astype(int)
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df[df["年份"].between(2010, 2023)].copy()


def get_full_multisource_feature_cols(df: pd.DataFrame) -> list[str]:
    exclude_cols = {
        TARGET_COL, "股票代码", "证券代码", "年份", "统计截止日期", "会计年度",
        "执行日期", "变动公布日期", "事件年份",
    }
    exclude_keywords = [
        "简称", "名称", "中文全称", "主营业务", "统一社会信用代码", "路径", "文本",
        "公告内容", "变动原因", "行业代码C", "行业名称C", "行业代码D", "行业名称D",
    ]
    cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        if any(k in col for k in exclude_keywords):
            continue
        if is_numeric_usable(df, col):
            cols.append(col)
    return deduplicate_keep_order(cols)


def split_by_year(df: pd.DataFrame):
    train_df = df[df["年份"].between(TRAIN_START, TRAIN_END)].copy()
    val_df = df[df["年份"].between(VAL_START, VAL_END)].copy()
    final_train_df = df[df["年份"].between(FINAL_TRAIN_START, FINAL_TRAIN_END)].copy()
    test_df = df[df["年份"].between(TEST_START, TEST_END)].copy()
    return train_df, val_df, final_train_df, test_df


def prepare_xy(train_df: pd.DataFrame, other_df: pd.DataFrame, feature_cols: list[str]):
    x_train = to_numeric_frame(train_df, feature_cols)
    y_train = train_df[TARGET_COL].values.astype(int)
    x_other = to_numeric_frame(other_df, feature_cols)
    y_other = other_df[TARGET_COL].values.astype(int)
    valid_cols = [col for col in x_train.columns if x_train[col].notna().sum() > 0]
    return x_train[valid_cols], y_train, x_other[valid_cols], y_other, valid_cols


def build_pipeline(config: ModelConfig) -> Pipeline:
    p = dict(config.params)
    if config.family == "HGB":
        clf = HistGradientBoostingClassifier(random_state=RANDOM_SEED, **p)
    elif config.family == "RandomForest":
        clf = RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1, **p)
    elif config.family == "LogisticRegression":
        clf = LogisticRegression(random_state=RANDOM_SEED, max_iter=2000, n_jobs=-1, **p)
    elif config.family == "XGBoost":
        clf = XGBClassifier(random_state=RANDOM_SEED, n_jobs=-1, eval_metric="aucpr", tree_method="hist", **p)
    elif config.family == "LightGBM":
        clf = LGBMClassifier(random_state=RANDOM_SEED, n_jobs=-1, verbose=-1, **p)
    elif config.family == "CatBoost":
        clf = CatBoostClassifier(random_seed=RANDOM_SEED, verbose=False, allow_writing_files=False, **p)
    else:
        raise ValueError(f"Unknown family: {config.family}")
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", clf)])


def get_model_configs(y_train: np.ndarray) -> list[ModelConfig]:
    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = max(1, int((y_train == 0).sum()))
    ratio = n_neg / n_pos
    configs = []

    hgb_params = [
        {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 0.0},
        {"max_iter": 500, "learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 0.0},
        {"max_iter": 500, "learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 50, "l2_regularization": 0.1},
        {"max_iter": 600, "learning_rate": 0.02, "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 0.1},
        {"max_iter": 300, "learning_rate": 0.08, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2_regularization": 0.01},
        {"max_iter": 600, "learning_rate": 0.03, "max_leaf_nodes": 63, "min_samples_leaf": 50, "l2_regularization": 0.1},
        {"max_iter": 800, "learning_rate": 0.02, "max_leaf_nodes": 31, "min_samples_leaf": 100, "l2_regularization": 1.0},
        {"max_iter": 500, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 100, "l2_regularization": 0.1},
    ]
    for idx, p in enumerate(hgb_params, start=1):
        for w in ["none", "pos_3", "pos_5", "pos_10", "balanced_sqrt"]:
            configs.append(ModelConfig("HGB", f"hgb_{idx}_{w}", p, w))

    rf_params = [
        {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None},
        {"n_estimators": 700, "max_depth": 8, "min_samples_leaf": 5, "max_features": "sqrt", "class_weight": "balanced_subsample"},
        {"n_estimators": 700, "max_depth": 12, "min_samples_leaf": 3, "max_features": 0.5, "class_weight": "balanced_subsample"},
        {"n_estimators": 1000, "max_depth": None, "min_samples_leaf": 5, "max_features": 0.4, "class_weight": "balanced_subsample"},
    ]
    for idx, p in enumerate(rf_params, start=1):
        configs.append(ModelConfig("RandomForest", f"rf_{idx}", p, "none"))

    lr_params = [
        {"C": 0.1, "solver": "lbfgs", "class_weight": None},
        {"C": 1.0, "solver": "lbfgs", "class_weight": None},
        {"C": 0.1, "solver": "lbfgs", "class_weight": "balanced"},
        {"C": 1.0, "solver": "lbfgs", "class_weight": "balanced"},
    ]
    for idx, p in enumerate(lr_params, start=1):
        configs.append(ModelConfig("LogisticRegression", f"lr_{idx}", p, "none"))

    if HAS_XGB:
        spw_values = [1.0, 5.0, 10.0, min(20.0, ratio), min(50.0, ratio)]
        xgb_base = [
            {"n_estimators": 500, "max_depth": 2, "learning_rate": 0.03, "min_child_weight": 5, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 5.0},
            {"n_estimators": 800, "max_depth": 3, "learning_rate": 0.02, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10.0},
            {"n_estimators": 500, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 10, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 5.0},
            {"n_estimators": 1000, "max_depth": 2, "learning_rate": 0.01, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10.0},
        ]
        c = 0
        for p in xgb_base:
            for spw in spw_values:
                c += 1
                pp = dict(p)
                pp["scale_pos_weight"] = spw
                configs.append(ModelConfig("XGBoost", f"xgb_{c}", pp, "none"))

    if HAS_LGBM:
        spw_values = [1.0, 5.0, 10.0, min(20.0, ratio), min(50.0, ratio)]
        lgb_base = [
            {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 50, "feature_fraction": 0.9, "bagging_fraction": 0.9, "bagging_freq": 1, "lambda_l2": 5.0},
            {"n_estimators": 800, "learning_rate": 0.02, "num_leaves": 31, "min_child_samples": 80, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0},
            {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0},
            {"n_estimators": 1000, "learning_rate": 0.01, "num_leaves": 31, "min_child_samples": 100, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 20.0},
        ]
        c = 0
        for p in lgb_base:
            for spw in spw_values:
                c += 1
                pp = dict(p)
                pp["scale_pos_weight"] = spw
                configs.append(ModelConfig("LightGBM", f"lgb_{c}", pp, "none"))

    if HAS_CAT:
        class_weight_options = [None, [1.0, 5.0], [1.0, 10.0], [1.0, min(20.0, ratio)], [1.0, min(50.0, ratio)]]
        cat_base = [
            {"iterations": 500, "depth": 3, "learning_rate": 0.03, "l2_leaf_reg": 10.0, "eval_metric": "PRAUC"},
            {"iterations": 800, "depth": 4, "learning_rate": 0.02, "l2_leaf_reg": 10.0, "eval_metric": "PRAUC"},
            {"iterations": 600, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 30.0, "eval_metric": "PRAUC"},
            {"iterations": 1000, "depth": 3, "learning_rate": 0.015, "l2_leaf_reg": 30.0, "eval_metric": "PRAUC"},
        ]
        c = 0
        for p in cat_base:
            for cw in class_weight_options:
                c += 1
                pp = dict(p)
                if cw is not None:
                    pp["class_weights"] = cw
                configs.append(ModelConfig("CatBoost", f"cat_{c}", pp, "none"))

    return configs


def train_and_score_config(config: ModelConfig, x_train, y_train, x_eval, y_eval):
    model = build_pipeline(config)
    try:
        model = fit_pipeline(model, x_train, y_train, config.weight_mode)
        y_prob = model.predict_proba(x_eval)[:, 1]
        row = {
            "family": config.family,
            "config_id": config.config_id,
            "weight_mode": config.weight_mode,
            "params_json": json.dumps(config.params, ensure_ascii=False),
            "status": "ok",
        }
        row.update(compute_metrics(y_eval, y_prob))
        return row, y_prob
    except Exception as e:
        row = {
            "family": config.family,
            "config_id": config.config_id,
            "weight_mode": config.weight_mode,
            "params_json": json.dumps(config.params, ensure_ascii=False),
            "status": f"failed: {repr(e)}",
            "AUC": np.nan,
            "PR_AUC": np.nan,
            "Precision": np.nan,
            "Recall": np.nan,
            "F1": np.nan,
            "Top5%Recall": np.nan,
            "Top10%Recall": np.nan,
        }
        return row, np.full(len(y_eval), np.nan)


def select_best_by_family(results: pd.DataFrame) -> pd.DataFrame:
    ok = results[results["status"] == "ok"].copy()
    if ok.empty:
        raise RuntimeError("No successful model configurations.")
    ok = ok.sort_values(
        ["family", "PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"],
        ascending=[True, False, False, False, False],
    )
    best = ok.groupby("family", as_index=False).head(1).copy()
    best = best.sort_values(["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"], ascending=False).reset_index(drop=True)
    return best


def config_from_row(row: pd.Series) -> ModelConfig:
    return ModelConfig(str(row["family"]), str(row["config_id"]), json.loads(row["params_json"]), str(row["weight_mode"]))


def write_summary(df, train_df, val_df, test_df, feature_cols, best_by_family, final_test):
    lines = []
    lines.append("# Step 28 Validation-based PR-AUC Tuning Summary")
    lines.append("")
    lines.append("## Split")
    lines.append("")
    lines.append(f"- Train: {TRAIN_START}-{TRAIN_END}, samples={len(train_df)}, positives={int(train_df[TARGET_COL].sum())}")
    lines.append(f"- Validation: {VAL_START}-{VAL_END}, samples={len(val_df)}, positives={int(val_df[TARGET_COL].sum())}")
    lines.append(f"- Final train: {FINAL_TRAIN_START}-{FINAL_TRAIN_END}, samples={len(df[df['年份'].between(FINAL_TRAIN_START, FINAL_TRAIN_END)])}")
    lines.append(f"- Test: {TEST_START}-{TEST_END}, samples={len(test_df)}, positives={int(test_df[TARGET_COL].sum())}")
    lines.append(f"- Feature count: {len(feature_cols)}")
    lines.append("")
    lines.append("## Optional Libraries")
    lines.append(f"- XGBoost: {HAS_XGB}")
    lines.append(f"- LightGBM: {HAS_LGBM}")
    lines.append(f"- CatBoost: {HAS_CAT}")
    lines.append("")
    cols = ["family", "config_id", "weight_mode", "AUC", "PR_AUC", "Top5%Recall", "Top10%Recall"]
    lines.append("## Best Validation Configuration by Family")
    lines.append("")
    lines.append(best_by_family[cols].to_markdown(index=False))
    lines.append("")
    lines.append("## Final Test Results after Retraining on 2010-2020")
    lines.append("")
    lines.append(final_test[cols].to_markdown(index=False))
    OUT_SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8-sig")


def main():
    df = load_dataset()
    train_df, val_df, final_train_df, test_df = split_by_year(df)
    feature_cols = get_full_multisource_feature_cols(df)

    print(f"Dataset shape: {df.shape}")
    print(f"Candidate full multi-source features: {len(feature_cols)}")
    print(f"Train: {train_df.shape}, positives={int(train_df[TARGET_COL].sum())}")
    print(f"Val: {val_df.shape}, positives={int(val_df[TARGET_COL].sum())}")
    print(f"Final train: {final_train_df.shape}, positives={int(final_train_df[TARGET_COL].sum())}")
    print(f"Test: {test_df.shape}, positives={int(test_df[TARGET_COL].sum())}")
    print(f"Optional libs: XGB={HAS_XGB}, LGBM={HAS_LGBM}, CAT={HAS_CAT}")

    x_train, y_train, x_val, y_val, valid_cols = prepare_xy(train_df, val_df, feature_cols)
    configs = get_model_configs(y_train)
    print(f"Valid feature count: {len(valid_cols)}")
    print(f"Total configs: {len(configs)}")

    val_pred_df = val_df[["股票代码", "年份", TARGET_COL]].copy()
    rows = []
    for i, cfg in enumerate(configs, start=1):
        print(f"[{i}/{len(configs)}] {cfg.family} | {cfg.config_id} | weight={cfg.weight_mode}")
        row, y_prob = train_and_score_config(cfg, x_train, y_train, x_val, y_val)
        row["split"] = "validation"
        row["feature_group"] = "full_multi_source"
        row["feature_count"] = len(valid_cols)
        rows.append(row)
        if row["status"] == "ok":
            val_pred_df[f"val_prob_{cfg.family}_{cfg.config_id}"] = y_prob
            print(f"    PR_AUC={row['PR_AUC']:.4f}, Top5={row['Top5%Recall']:.4f}, Top10={row['Top10%Recall']:.4f}")
        else:
            print("   ", row["status"])

    results = pd.DataFrame(rows)
    save_csv(results, OUT_ALL_RESULTS)
    save_csv(val_pred_df, OUT_VAL_PREDS)
    best_by_family = select_best_by_family(results)
    save_csv(best_by_family, OUT_BEST_BY_FAMILY)

    x_final_train, y_final_train, x_test, y_test, final_valid_cols = prepare_xy(final_train_df, test_df, feature_cols)
    final_valid_cols = [c for c in valid_cols if c in x_final_train.columns]
    x_final_train = x_final_train[final_valid_cols]
    x_test = x_test[final_valid_cols]

    test_pred_df = test_df[["股票代码", "年份", TARGET_COL]].copy()
    final_rows = []
    print("\nRetraining best-by-family configs on 2010-2020 and evaluating 2021-2023...")
    for rank, (_, best_row) in enumerate(best_by_family.iterrows(), start=1):
        cfg = config_from_row(best_row)
        print(f"Final test: {cfg.family} | {cfg.config_id} | validation_rank={rank}")
        row, y_prob = train_and_score_config(cfg, x_final_train, y_final_train, x_test, y_test)
        row["split"] = "test"
        row["feature_group"] = "full_multi_source"
        row["feature_count"] = len(final_valid_cols)
        row["selected_by_validation_PR_AUC_rank"] = rank
        final_rows.append(row)
        if row["status"] == "ok":
            test_pred_df[f"test_prob_{cfg.family}_{cfg.config_id}"] = y_prob
            print(f"    TEST PR_AUC={row['PR_AUC']:.4f}, Top5={row['Top5%Recall']:.4f}, Top10={row['Top10%Recall']:.4f}")
        else:
            print("   ", row["status"])

    final_test = pd.DataFrame(final_rows).sort_values(["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"], ascending=False).reset_index(drop=True)
    save_csv(final_test, OUT_FINAL_TEST)
    save_csv(test_pred_df, OUT_TEST_PREDS)
    write_summary(df, train_df, val_df, test_df, valid_cols, best_by_family, final_test)

    print("\nOutputs written to:")
    print(OUTPUT_DIR)
    print(OUT_SUMMARY_MD)


if __name__ == "__main__":
    main()
