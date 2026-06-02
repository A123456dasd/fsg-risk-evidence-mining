"""
Step 32: validation protocol main experiment replication.

Purpose:
- Test whether the paper's main experiments can be fully switched to a more explicit
  temporal validation protocol.

Protocol:
- Development train: 2010-2018
- Validation: 2019-2020
- Final refit train: 2010-2020
- Final test: 2021-2023

Important principles:
1. Validation is used only to select one fixed HGB main configuration on full multi-source features.
2. All main feature groups use the same selected HGB configuration.
3. No model/config/feature group is selected using 2021-2023 test performance.
4. No ensemble is used as the main model in this step.
5. All outputs are written to a new directory and original final tables are not modified.

Outputs:
- outputs/reports/validation_protocol_main_experiments/validation_protocol_selected_hgb_config.json
- outputs/reports/validation_protocol_main_experiments/validation_table_1_main_results.csv
- outputs/reports/validation_protocol_main_experiments/validation_table_2_ablation_results.csv
- outputs/reports/validation_protocol_main_experiments/validation_table_3a_mda_topk_hgb.csv
- outputs/reports/validation_protocol_main_experiments/validation_table_3b_mda_topk_delta.csv
- outputs/reports/validation_protocol_main_experiments/validation_table_4_model_comparison.csv
- outputs/reports/validation_protocol_main_experiments/validation_feature_group_manifest.csv
- outputs/reports/validation_protocol_main_experiments/validation_protocol_decision_summary.md
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from utils import PROCESSED_DIR, REPORT_DIR, read_csv_auto, save_csv, normalize_code_column

warnings.filterwarnings("ignore")

# ============================================================
# Config
# ============================================================

TARGET_COL = "risk_label_next_year"
DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v3.csv"

OUTPUT_DIR = REPORT_DIR / "validation_protocol_main_experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_SELECTED_HGB_JSON = OUTPUT_DIR / "validation_protocol_selected_hgb_config.json"
OUT_TABLE1 = OUTPUT_DIR / "validation_table_1_main_results.csv"
OUT_TABLE2 = OUTPUT_DIR / "validation_table_2_ablation_results.csv"
OUT_TABLE3A = OUTPUT_DIR / "validation_table_3a_mda_topk_hgb.csv"
OUT_TABLE3B = OUTPUT_DIR / "validation_table_3b_mda_topk_delta.csv"
OUT_TABLE4 = OUTPUT_DIR / "validation_table_4_model_comparison.csv"
OUT_MANIFEST = OUTPUT_DIR / "validation_feature_group_manifest.csv"
OUT_SUMMARY = OUTPUT_DIR / "validation_protocol_decision_summary.md"

TRAIN_START, TRAIN_END = 2010, 2018
VAL_START, VAL_END = 2019, 2020
FINAL_TRAIN_START, FINAL_TRAIN_END = 2010, 2020
TEST_START, TEST_END = 2021, 2023
RANDOM_SEED = 42

ORIGINAL_FULL_RESULT = {
    "AUC": 0.8819,
    "PR_AUC": 0.2790,
    "Top5%Recall": 0.5015,
    "Top10%Recall": 0.6358,
}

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


# ============================================================
# Utilities
# ============================================================

@dataclass
class ModelConfig:
    family: str
    config_id: str
    params: dict[str, Any]
    weight_mode: str = "none"


def safe_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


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


def round4_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce").round(4)
    return out


def split_summary(df: pd.DataFrame, name: str, start: int, end: int) -> dict[str, Any]:
    sub = df[df["年份"].between(start, end)].copy()
    n = len(sub)
    pos = int(sub[TARGET_COL].sum()) if n else 0
    return {
        "split": name,
        "years": f"{start}-{end}",
        "samples": n,
        "positives": pos,
        "positive_ratio": pos / n if n else np.nan,
    }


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

    out = {
        "AUC": np.nan,
        "PR_AUC": np.nan,
        "Top5%Recall": topk_recall(y_true, y_score, 0.05),
        "Top10%Recall": topk_recall(y_true, y_score, 0.10),
    }

    if len(np.unique(y_true)) >= 2:
        out["AUC"] = float(roc_auc_score(y_true, y_score))
        out["PR_AUC"] = float(average_precision_score(y_true, y_score))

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


# ============================================================
# Data loading and feature discovery
# ============================================================

def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise RuntimeError(f"Dataset not found: {DATASET_PATH}")

    df = read_csv_auto(DATASET_PATH)
    df.columns = make_unique_columns(list(df.columns))
    df = normalize_code_column(df)

    if "年份" not in df.columns:
        raise RuntimeError("Missing required column: 年份")
    if TARGET_COL not in df.columns:
        raise RuntimeError(f"Missing target column: {TARGET_COL}")

    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=["股票代码", "年份", TARGET_COL]).copy()
    df["年份"] = df["年份"].astype(int)
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    return df[df["年份"].between(2010, 2023)].copy()


def is_meta_or_leakage_col(col: str) -> bool:
    exact_exclude = {
        TARGET_COL,
        "股票代码", "证券代码", "年份", "统计截止日期", "会计年度",
        "执行日期", "变动公布日期", "事件年份", "label", "target",
    }

    if col in exact_exclude:
        return True

    lower = col.lower()

    leakage_keywords = [
        "next_year", "未来", "下一年", "label", "target", "st_label",
        "是否st", "是否风险", "风险标签", "特殊处理标签",
    ]

    text_keywords = [
        "简称", "名称", "中文全称", "主营业务", "统一社会信用代码",
        "路径", "文本", "公告内容", "变动原因", "行业代码c", "行业名称c",
        "行业代码d", "行业名称d",
    ]

    if any(k in lower for k in leakage_keywords):
        return True
    if any(k in lower for k in text_keywords):
        return True

    return False


def get_all_numeric_feature_cols(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        if is_meta_or_leakage_col(col):
            continue
        if is_numeric_usable(df, col):
            cols.append(col)
    return deduplicate_keep_order(cols)


def contains_any(col: str, patterns: list[str]) -> bool:
    lower = col.lower()
    return any(p.lower() in lower for p in patterns)


def discover_components(df: pd.DataFrame, all_cols: list[str]) -> dict[str, list[str]]:
    """Discover feature components using conservative keyword rules.

    This is designed to avoid modifying existing feature construction. It uses the current
    processed dataset and records discovered columns in a manifest so the user can inspect
    whether groups match the original main experiment definitions.
    """

    mda_patterns = [
        "mda", "md&a", "mdna", "management_discussion",
        "管理层讨论", "管理层讨论与分析",
    ]
    topk_patterns = [
        "topk", "top_k", "paragraph", "para", "段落", "evidence", "证据",
    ]

    guided_patterns = [
        "guided", "financial_state", "fin_state", "state_guided", "fsg",
        "weakness_aligned", "align", "aligned", "财务引导", "状态引导", "弱项",
    ]
    random_patterns = [
        "random", "随机",
    ]
    riskword_patterns = [
        "risk_word", "riskword", "risk-only", "risk_only",
        "keyword", "关键词", "风险词", "词典", "dictionary",
    ]

    news_patterns = [
        "news", "新闻", "报刊", "网络财经", "媒体", "舆情", "media",
    ]

    tone_patterns = [
        "tone", "语气", "sentiment", "情绪", "artd",
    ]

    original_mda, guided_mda, random_topk, riskword_topk, news, tone = [], [], [], [], [], []

    for col in all_cols:
        is_mda = contains_any(col, mda_patterns)
        is_topkish = contains_any(col, topk_patterns)

        is_guided = contains_any(col, guided_patterns) and (is_mda or is_topkish or contains_any(col, ["mda"]))
        is_random = contains_any(col, random_patterns) and (is_mda or is_topkish)
        is_riskword = contains_any(col, riskword_patterns) and (is_mda or is_topkish or contains_any(col, ["risk"]))

        is_news = contains_any(col, news_patterns)
        is_tone = contains_any(col, tone_patterns)

        if is_guided:
            guided_mda.append(col)
        elif is_random:
            random_topk.append(col)
        elif is_riskword:
            riskword_topk.append(col)
        elif is_mda:
            original_mda.append(col)

        if is_news:
            news.append(col)
        if is_tone:
            tone.append(col)

    component_union = set(original_mda + guided_mda + random_topk + riskword_topk + news + tone)
    financial = [c for c in all_cols if c not in component_union]

    return {
        "financial": deduplicate_keep_order(financial),
        "original_mda": deduplicate_keep_order(original_mda),
        "guided_mda": deduplicate_keep_order(guided_mda),
        "random_topk": deduplicate_keep_order(random_topk),
        "riskword_topk": deduplicate_keep_order(riskword_topk),
        "news": deduplicate_keep_order(news),
        "tone": deduplicate_keep_order(tone),
        "full": deduplicate_keep_order(all_cols),
    }


def union_cols(*groups: list[str]) -> list[str]:
    out = []
    for group in groups:
        out.extend(group)
    return deduplicate_keep_order(out)


def subtract_cols(base: list[str], remove: list[str]) -> list[str]:
    remove_set = set(remove)
    return [c for c in base if c not in remove_set]


def build_feature_groups(components: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]], list[str]]:
    missing_notes = []

    fin = components["financial"]
    original_mda = components["original_mda"]
    guided = components["guided_mda"]
    random_topk = components["random_topk"]
    riskword = components["riskword_topk"]
    news = components["news"]
    tone = components["tone"]
    full = components["full"]

    for name, cols in components.items():
        if name != "full" and len(cols) == 0:
            missing_notes.append(f"Component '{name}' has zero discovered columns.")

    main_groups = {
        "Financial only": fin,
        "Fin. + original MD&A": union_cols(fin, original_mda),
        "Fin. + guided MD&A": union_cols(fin, guided),
        "Fin. + news": union_cols(fin, news),
        "Fin. + guided MD&A + news": union_cols(fin, guided, news),
        "Full multi-source": full,
    }

    ablation_groups = {
        "Full multi-source": full,
        "Financial only": fin,
        "Full w/o original MD&A": subtract_cols(full, original_mda),
        "Full w/o guided MD&A": subtract_cols(full, guided),
        "Full w/o annual report tone": subtract_cols(full, tone),
        "Full w/o news": subtract_cols(full, news),
        "Financial + guided MD&A + news": union_cols(fin, guided, news),
    }

    topk_groups = {
        "Random Top-k": union_cols(fin, random_topk),
        "Risk-word-only Top-k": union_cols(fin, riskword),
        "Financial-state-guided Top-k": union_cols(fin, guided),
        "Random Top-k + News": union_cols(fin, random_topk, news),
        "Risk-word-only Top-k + News": union_cols(fin, riskword, news),
        "Financial-state-guided Top-k + News": union_cols(fin, guided, news),
    }

    return main_groups, ablation_groups, topk_groups, missing_notes


def write_feature_manifest(components: dict[str, list[str]], groups: dict[str, list[str]]) -> None:
    rows = []

    for component, cols in components.items():
        rows.append({
            "type": "component",
            "name": component,
            "feature_count": len(cols),
            "first_20_features": " | ".join(cols[:20]),
        })

    for group, cols in groups.items():
        rows.append({
            "type": "feature_group",
            "name": group,
            "feature_count": len(cols),
            "first_20_features": " | ".join(cols[:20]),
        })

    save_csv(pd.DataFrame(rows), OUT_MANIFEST)


# ============================================================
# Model configs
# ============================================================

def build_pipeline(config: ModelConfig) -> Pipeline:
    p = dict(config.params)

    if config.family == "HGB":
        clf = HistGradientBoostingClassifier(random_state=RANDOM_SEED, **p)
    elif config.family == "RandomForest":
        clf = RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1, **p)
    elif config.family == "LogisticRegression":
        clf = LogisticRegression(random_state=RANDOM_SEED, max_iter=2000, n_jobs=-1, **p)
    elif config.family == "XGBoost":
        clf = XGBClassifier(
            random_state=RANDOM_SEED,
            n_jobs=-1,
            eval_metric="aucpr",
            tree_method="hist",
            **p,
        )
    elif config.family == "LightGBM":
        clf = LGBMClassifier(random_state=RANDOM_SEED, n_jobs=-1, verbose=-1, **p)
    elif config.family == "CatBoost":
        clf = CatBoostClassifier(
            random_seed=RANDOM_SEED,
            verbose=False,
            allow_writing_files=False,
            **p,
        )
    else:
        raise ValueError(f"Unknown family: {config.family}")

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", clf),
    ])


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
        class_weight_options = [
            None,
            [1.0, 5.0],
            [1.0, 10.0],
            [1.0, min(20.0, ratio)],
            [1.0, min(50.0, ratio)],
        ]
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


def hgb_configs_only(y_train: np.ndarray) -> list[ModelConfig]:
    return [cfg for cfg in get_model_configs(y_train) if cfg.family == "HGB"]


# ============================================================
# Training/evaluation
# ============================================================

def split_by_year(df: pd.DataFrame):
    dev_train_df = df[df["年份"].between(TRAIN_START, TRAIN_END)].copy()
    val_df = df[df["年份"].between(VAL_START, VAL_END)].copy()
    final_train_df = df[df["年份"].between(FINAL_TRAIN_START, FINAL_TRAIN_END)].copy()
    test_df = df[df["年份"].between(TEST_START, TEST_END)].copy()
    return dev_train_df, val_df, final_train_df, test_df


def prepare_xy(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, list[str]]:
    x_train = to_numeric_frame(train_df, feature_cols)
    y_train = train_df[TARGET_COL].values.astype(int)
    x_eval = to_numeric_frame(eval_df, feature_cols)
    y_eval = eval_df[TARGET_COL].values.astype(int)

    valid_cols = [col for col in x_train.columns if x_train[col].notna().sum() > 0]
    valid_cols = [col for col in valid_cols if col in x_eval.columns]

    return x_train[valid_cols], y_train, x_eval[valid_cols], y_eval, valid_cols


def train_and_score(
    config: ModelConfig,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[dict[str, Any], np.ndarray | None, int]:
    x_train, y_train, x_eval, y_eval, valid_cols = prepare_xy(train_df, eval_df, feature_cols)

    row = {
        "family": config.family,
        "config_id": config.config_id,
        "weight_mode": config.weight_mode,
        "params_json": json.dumps(config.params, ensure_ascii=False),
        "feature_count": len(valid_cols),
        "status": "ok",
    }

    if len(valid_cols) == 0:
        row["status"] = "failed: zero valid features"
        row.update({"AUC": np.nan, "PR_AUC": np.nan, "Top5%Recall": np.nan, "Top10%Recall": np.nan})
        return row, None, 0

    try:
        model = build_pipeline(config)
        model = fit_pipeline(model, x_train, y_train, config.weight_mode)
        y_score = model.predict_proba(x_eval)[:, 1]
        row.update(compute_metrics(y_eval, y_score))
        return row, y_score, len(valid_cols)
    except Exception as e:
        row["status"] = f"failed: {repr(e)}"
        row.update({"AUC": np.nan, "PR_AUC": np.nan, "Top5%Recall": np.nan, "Top10%Recall": np.nan})
        return row, None, len(valid_cols)


def select_hgb_config(
    dev_train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    full_features: list[str],
) -> tuple[ModelConfig, pd.DataFrame]:
    x_train, y_train, _, _, _ = prepare_xy(dev_train_df, val_df, full_features)
    configs = hgb_configs_only(y_train)

    rows = []
    print(f"\nSelecting HGB config on validation: {len(configs)} candidates")
    for idx, cfg in enumerate(configs, start=1):
        print(f"[HGB {idx}/{len(configs)}] {cfg.config_id}, weight={cfg.weight_mode}")
        row, _, _ = train_and_score(cfg, dev_train_df, val_df, full_features)
        rows.append(row)
        if row["status"] == "ok":
            print(f"    val PR_AUC={row['PR_AUC']:.4f}, Top5={row['Top5%Recall']:.4f}, Top10={row['Top10%Recall']:.4f}")
        else:
            print(f"    {row['status']}")

    result = pd.DataFrame(rows)
    ok = result[result["status"] == "ok"].copy()
    if ok.empty:
        raise RuntimeError("No HGB candidate succeeded on validation.")

    ok = ok.sort_values(
        ["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"],
        ascending=False,
    ).reset_index(drop=True)

    best = ok.iloc[0]
    selected = ModelConfig(
        family="HGB",
        config_id=str(best["config_id"]),
        params=json.loads(str(best["params_json"])),
        weight_mode=str(best["weight_mode"]),
    )

    return selected, result


def evaluate_feature_groups(
    selected_hgb: ModelConfig,
    final_train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    groups: dict[str, list[str]],
    table_name: str,
) -> pd.DataFrame:
    rows = []

    print(f"\nEvaluating feature groups for {table_name} using fixed HGB config: {selected_hgb.config_id}")

    for group_name, cols in groups.items():
        print(f"  - {group_name}: raw feature count={len(cols)}")

        if len(cols) == 0:
            rows.append({
                "table": table_name,
                "feature_group": group_name,
                "model": "HGB",
                "config_id": selected_hgb.config_id,
                "weight_mode": selected_hgb.weight_mode,
                "feature_count": 0,
                "status": "failed: zero candidate features",
                "AUC": np.nan,
                "PR_AUC": np.nan,
                "Top5%Recall": np.nan,
                "Top10%Recall": np.nan,
            })
            continue

        row, _, valid_count = train_and_score(selected_hgb, final_train_df, test_df, cols)

        out = {
            "table": table_name,
            "feature_group": group_name,
            "model": "HGB",
            "config_id": selected_hgb.config_id,
            "weight_mode": selected_hgb.weight_mode,
            "feature_count": valid_count,
            "status": row["status"],
            "AUC": row["AUC"],
            "PR_AUC": row["PR_AUC"],
            "Top5%Recall": row["Top5%Recall"],
            "Top10%Recall": row["Top10%Recall"],
        }
        rows.append(out)

        if row["status"] == "ok":
            print(f"      PR_AUC={row['PR_AUC']:.4f}, Top5={row['Top5%Recall']:.4f}, Top10={row['Top10%Recall']:.4f}")
        else:
            print(f"      {row['status']}")

    return pd.DataFrame(rows)


def make_topk_delta(topk_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    baseline_map = {
        "Random Top-k": [
            "Risk-word-only Top-k",
            "Financial-state-guided Top-k",
        ],
        "Random Top-k + News": [
            "Risk-word-only Top-k + News",
            "Financial-state-guided Top-k + News",
        ],
    }

    for baseline_name, compare_names in baseline_map.items():
        base = topk_df[topk_df["feature_group"] == baseline_name]
        if base.empty:
            continue
        base_row = base.iloc[0]

        for compare_name in compare_names:
            comp = topk_df[topk_df["feature_group"] == compare_name]
            if comp.empty:
                continue
            comp_row = comp.iloc[0]

            row = {
                "baseline": baseline_name,
                "comparison": compare_name,
                "baseline_PR_AUC": base_row["PR_AUC"],
                "comparison_PR_AUC": comp_row["PR_AUC"],
                "delta_PR_AUC": comp_row["PR_AUC"] - base_row["PR_AUC"],
                "baseline_Top5%Recall": base_row["Top5%Recall"],
                "comparison_Top5%Recall": comp_row["Top5%Recall"],
                "delta_Top5%Recall": comp_row["Top5%Recall"] - base_row["Top5%Recall"],
                "baseline_Top10%Recall": base_row["Top10%Recall"],
                "comparison_Top10%Recall": comp_row["Top10%Recall"],
                "delta_Top10%Recall": comp_row["Top10%Recall"] - base_row["Top10%Recall"],
            }
            rows.append(row)

    return pd.DataFrame(rows)


def run_model_comparison(
    dev_train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    final_train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    x_train, y_train, _, _, _ = prepare_xy(dev_train_df, val_df, full_features)
    configs = get_model_configs(y_train)

    validation_rows = []
    print(f"\nModel comparison validation selection: {len(configs)} candidates")

    for idx, cfg in enumerate(configs, start=1):
        print(f"[Model {idx}/{len(configs)}] {cfg.family} | {cfg.config_id}")
        row, _, _ = train_and_score(cfg, dev_train_df, val_df, full_features)
        row["split"] = "validation"
        validation_rows.append(row)

    validation_df = pd.DataFrame(validation_rows)
    ok = validation_df[validation_df["status"] == "ok"].copy()

    if ok.empty:
        return validation_df, pd.DataFrame()

    ok = ok.sort_values(
        ["family", "PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"],
        ascending=[True, False, False, False, False],
    )
    best_by_family = ok.groupby("family", as_index=False).head(1).copy()
    best_by_family = best_by_family.sort_values(
        ["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"],
        ascending=False,
    ).reset_index(drop=True)

    test_rows = []
    print("\nRefitting best-by-family model configs on 2010-2020 and testing 2021-2023")
    for _, best in best_by_family.iterrows():
        cfg = ModelConfig(
            family=str(best["family"]),
            config_id=str(best["config_id"]),
            params=json.loads(str(best["params_json"])),
            weight_mode=str(best["weight_mode"]),
        )
        row, _, valid_count = train_and_score(cfg, final_train_df, test_df, full_features)
        test_rows.append({
            "family": cfg.family,
            "config_id": cfg.config_id,
            "weight_mode": cfg.weight_mode,
            "params_json": json.dumps(cfg.params, ensure_ascii=False),
            "validation_PR_AUC": best["PR_AUC"],
            "validation_Top5%Recall": best["Top5%Recall"],
            "validation_Top10%Recall": best["Top10%Recall"],
            "feature_count": valid_count,
            "status": row["status"],
            "AUC": row["AUC"],
            "PR_AUC": row["PR_AUC"],
            "Top5%Recall": row["Top5%Recall"],
            "Top10%Recall": row["Top10%Recall"],
        })

    test_df_out = pd.DataFrame(test_rows).sort_values(
        ["PR_AUC", "Top5%Recall", "Top10%Recall", "AUC"],
        ascending=False,
    ).reset_index(drop=True)

    return validation_df, test_df_out


# ============================================================
# Decision logic and summary
# ============================================================

def get_row(df: pd.DataFrame, feature_group: str) -> pd.Series | None:
    sub = df[df["feature_group"] == feature_group]
    if sub.empty:
        return None
    return sub.iloc[0]


def compare_metric(df: pd.DataFrame, better: str, baseline: str, metric: str) -> float | None:
    b = get_row(df, better)
    a = get_row(df, baseline)
    if b is None or a is None:
        return None
    try:
        return float(b[metric]) - float(a[metric])
    except Exception:
        return None


def pass_warning_fail(deltas: list[float | None], allow_warning: bool = True) -> tuple[str, str]:
    if any(d is None or np.isnan(d) for d in deltas):
        return "WARNING", "Missing one or more compared rows or metrics."

    positives = sum(d > 0 for d in deltas)
    nonnegative = sum(d >= 0 for d in deltas)

    if positives == len(deltas):
        return "PASS", "All checked metrics improve."
    if allow_warning and nonnegative == len(deltas) and positives > 0:
        return "WARNING", "No metric decreases, but not all metrics improve."
    if allow_warning and positives > 0:
        return "WARNING", "Some metrics improve, but at least one metric decreases."
    return "FAIL", "No checked metric improves."


def build_core_checks(table1: pd.DataFrame, topk: pd.DataFrame) -> pd.DataFrame:
    rows = []

    checks = [
        {
            "check_id": "A",
            "description": "Full multi-source vs Financial only",
            "source": table1,
            "better": "Full multi-source",
            "baseline": "Financial only",
            "metrics": ["PR_AUC", "Top5%Recall", "Top10%Recall"],
        },
        {
            "check_id": "B",
            "description": "Fin. + guided MD&A + news vs Fin. + news",
            "source": table1,
            "better": "Fin. + guided MD&A + news",
            "baseline": "Fin. + news",
            "metrics": ["PR_AUC", "Top5%Recall"],
        },
        {
            "check_id": "C",
            "description": "Financial-state-guided Top-k vs Random Top-k",
            "source": topk,
            "better": "Financial-state-guided Top-k",
            "baseline": "Random Top-k",
            "metrics": ["PR_AUC", "Top5%Recall"],
        },
        {
            "check_id": "D",
            "description": "Financial-state-guided Top-k vs Risk-word-only Top-k",
            "source": topk,
            "better": "Financial-state-guided Top-k",
            "baseline": "Risk-word-only Top-k",
            "metrics": ["PR_AUC", "Top5%Recall"],
        },
    ]

    for item in checks:
        deltas = [
            compare_metric(item["source"], item["better"], item["baseline"], metric)
            for metric in item["metrics"]
        ]
        status, note = pass_warning_fail(deltas)

        row = {
            "check_id": item["check_id"],
            "description": item["description"],
            "status": status,
            "metrics_checked": ", ".join(item["metrics"]),
            "note": note,
        }

        for metric, delta in zip(item["metrics"], deltas):
            row[f"delta_{metric}"] = delta

        rows.append(row)

    full = get_row(table1, "Full multi-source")
    if full is None:
        e_status, e_note = "WARNING", "Full multi-source row missing."
        e_deltas = {m: np.nan for m in ["PR_AUC", "Top5%Recall", "Top10%Recall"]}
    else:
        e_deltas = {
            "PR_AUC": float(full["PR_AUC"]) - ORIGINAL_FULL_RESULT["PR_AUC"],
            "Top5%Recall": float(full["Top5%Recall"]) - ORIGINAL_FULL_RESULT["Top5%Recall"],
            "Top10%Recall": float(full["Top10%Recall"]) - ORIGINAL_FULL_RESULT["Top10%Recall"],
        }
        pr_ok = float(full["PR_AUC"]) >= ORIGINAL_FULL_RESULT["PR_AUC"]
        top5_ok = float(full["Top5%Recall"]) >= ORIGINAL_FULL_RESULT["Top5%Recall"]
        top10_ok = float(full["Top10%Recall"]) >= ORIGINAL_FULL_RESULT["Top10%Recall"]

        if pr_ok and top5_ok and top10_ok:
            e_status, e_note = "PASS", "New full multi-source result is not weaker than the original on all checked metrics."
        elif pr_ok and (float(full["Top5%Recall"]) >= ORIGINAL_FULL_RESULT["Top5%Recall"] - 0.01):
            e_status, e_note = "WARNING", "PR-AUC is not weaker, but one Top-k metric decreases slightly."
        else:
            e_status, e_note = "FAIL", "New full multi-source result is weaker than the original main result."

    row_e = {
        "check_id": "E",
        "description": "Full multi-source new protocol vs original main result",
        "status": e_status,
        "metrics_checked": "PR_AUC, Top5%Recall, Top10%Recall",
        "note": e_note,
        "delta_PR_AUC": e_deltas["PR_AUC"],
        "delta_Top5%Recall": e_deltas["Top5%Recall"],
        "delta_Top10%Recall": e_deltas["Top10%Recall"],
    }
    rows.append(row_e)

    return pd.DataFrame(rows)


def make_paper_recommendation(checks: pd.DataFrame) -> str:
    status_map = dict(zip(checks["check_id"], checks["status"]))

    core_good = (
        status_map.get("A") == "PASS"
        and status_map.get("B") in {"PASS", "WARNING"}
        and status_map.get("C") == "PASS"
        and status_map.get("D") == "PASS"
    )
    full_not_weak = status_map.get("E") in {"PASS", "WARNING"}

    if core_good and full_not_weak:
        return (
            "可以考虑将正文主实验切换为 validation protocol。"
            "核心增益仍然成立，且新口径下 full multi-source 结果不弱于或基本不弱于原主实验。"
        )

    return (
        "不建议替换正文主实验；建议作为 validation-based robustness。"
        "原因是至少一个核心结论检查未稳定通过，或者新口径 full multi-source 结果弱于原主实验。"
    )


def write_selected_hgb_json(
    selected_hgb: ModelConfig,
    hgb_validation_results: pd.DataFrame,
    df: pd.DataFrame,
) -> None:
    best = hgb_validation_results[hgb_validation_results["config_id"] == selected_hgb.config_id].copy()
    best = best[best["weight_mode"] == selected_hgb.weight_mode]

    best_row = best.iloc[0].to_dict() if not best.empty else {}

    payload = {
        "protocol": {
            "development_train": f"{TRAIN_START}-{TRAIN_END}",
            "validation": f"{VAL_START}-{VAL_END}",
            "final_refit_train": f"{FINAL_TRAIN_START}-{FINAL_TRAIN_END}",
            "final_test": f"{TEST_START}-{TEST_END}",
            "selection_metric": "validation PR_AUC",
            "tie_breakers": ["validation Top5%Recall", "validation Top10%Recall", "validation AUC"],
            "main_tables_use_same_hgb_config": True,
        },
        "selected_hgb": {
            "family": selected_hgb.family,
            "config_id": selected_hgb.config_id,
            "weight_mode": selected_hgb.weight_mode,
            "params": selected_hgb.params,
            "validation_metrics": {
                "AUC": best_row.get("AUC"),
                "PR_AUC": best_row.get("PR_AUC"),
                "Top5%Recall": best_row.get("Top5%Recall"),
                "Top10%Recall": best_row.get("Top10%Recall"),
            },
            "feature_count": best_row.get("feature_count"),
        },
        "split_summary": [
            split_summary(df, "development_train", TRAIN_START, TRAIN_END),
            split_summary(df, "validation", VAL_START, VAL_END),
            split_summary(df, "final_refit_train", FINAL_TRAIN_START, FINAL_TRAIN_END),
            split_summary(df, "final_test", TEST_START, TEST_END),
        ],
    }

    OUT_SELECTED_HGB_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8-sig",
    )


def write_decision_summary(
    df: pd.DataFrame,
    selected_hgb: ModelConfig,
    hgb_validation_results: pd.DataFrame,
    table1: pd.DataFrame,
    table2: pd.DataFrame,
    table3a: pd.DataFrame,
    table3b: pd.DataFrame,
    table4: pd.DataFrame,
    checks: pd.DataFrame,
    missing_notes: list[str],
    model_validation_results: pd.DataFrame,
) -> None:
    split_df = pd.DataFrame([
        split_summary(df, "Development train", TRAIN_START, TRAIN_END),
        split_summary(df, "Validation", VAL_START, VAL_END),
        split_summary(df, "Final refit train", FINAL_TRAIN_START, FINAL_TRAIN_END),
        split_summary(df, "Final test", TEST_START, TEST_END),
    ])
    split_df["positive_ratio"] = split_df["positive_ratio"].round(4)

    hgb_best = hgb_validation_results[
        (hgb_validation_results["config_id"] == selected_hgb.config_id)
        & (hgb_validation_results["weight_mode"] == selected_hgb.weight_mode)
    ].copy()
    hgb_best = round4_df(hgb_best)

    table1_show = round4_df(table1)
    table2_show = round4_df(table2)
    table3a_show = round4_df(table3a)
    table3b_show = round4_df(table3b)
    table4_show = round4_df(table4)
    checks_show = round4_df(checks)

    full_row = get_row(table1, "Full multi-source")
    if full_row is not None:
        comparison = pd.DataFrame([{
            "result": "New validation protocol - original main result",
            "AUC_delta": float(full_row["AUC"]) - ORIGINAL_FULL_RESULT["AUC"],
            "PR_AUC_delta": float(full_row["PR_AUC"]) - ORIGINAL_FULL_RESULT["PR_AUC"],
            "Top5%Recall_delta": float(full_row["Top5%Recall"]) - ORIGINAL_FULL_RESULT["Top5%Recall"],
            "Top10%Recall_delta": float(full_row["Top10%Recall"]) - ORIGINAL_FULL_RESULT["Top10%Recall"],
        }])
    else:
        comparison = pd.DataFrame([{
            "result": "Full multi-source row missing",
            "AUC_delta": np.nan,
            "PR_AUC_delta": np.nan,
            "Top5%Recall_delta": np.nan,
            "Top10%Recall_delta": np.nan,
        }])
    comparison = round4_df(comparison)

    recommendation = make_paper_recommendation(checks)

    lines = []
    lines.append("# Validation Protocol Main Experiment Decision Summary")
    lines.append("")
    lines.append("## 1. Split Summary")
    lines.append("")
    lines.append(safe_markdown(split_df))
    lines.append("")

    lines.append("## 2. Selected HGB Configuration")
    lines.append("")
    lines.append(f"- Selected config: `{selected_hgb.config_id}`")
    lines.append(f"- Weight mode: `{selected_hgb.weight_mode}`")
    lines.append(f"- Parameters: `{json.dumps(selected_hgb.params, ensure_ascii=False)}`")
    lines.append("- Selection basis: validation PR-AUC, with Top-5% Recall, Top-10% Recall, and AUC as tie-breakers.")
    lines.append("- All main feature-group tables below use this same fixed HGB configuration.")
    lines.append("")
    if not hgb_best.empty:
        show_cols = ["family", "config_id", "weight_mode", "feature_count", "AUC", "PR_AUC", "Top5%Recall", "Top10%Recall"]
        lines.append(safe_markdown(hgb_best[[c for c in show_cols if c in hgb_best.columns]]))
        lines.append("")

    lines.append("## 3. Main Result Comparison")
    lines.append("")
    lines.append("Original full multi-source HGB result: AUC=0.8819, PR-AUC=0.2790, Top-5% Recall=0.5015, Top-10% Recall=0.6358.")
    lines.append("")
    lines.append(safe_markdown(comparison))
    lines.append("")

    lines.append("## 4. New Table 1: Main Results")
    lines.append("")
    lines.append(safe_markdown(table1_show))
    lines.append("")

    lines.append("## 5. New Table 2: Ablation Results")
    lines.append("")
    lines.append(safe_markdown(table2_show))
    lines.append("")

    lines.append("## 6. New Table 3A: MD&A Top-k Comparison")
    lines.append("")
    lines.append(safe_markdown(table3a_show))
    lines.append("")

    lines.append("## 7. New Table 3B: Top-k Delta over Random")
    lines.append("")
    lines.append(safe_markdown(table3b_show))
    lines.append("")

    lines.append("## 8. New Table 4: Model Comparison")
    lines.append("")
    lines.append(safe_markdown(table4_show))
    lines.append("")

    lines.append("## 9. Core Conclusion Checks")
    lines.append("")
    lines.append(safe_markdown(checks_show))
    lines.append("")

    lines.append("## 10. Paper Recommendation")
    lines.append("")
    lines.append(recommendation)
    lines.append("")

    if missing_notes:
        lines.append("## 11. Feature Discovery Notes")
        lines.append("")
        for note in missing_notes:
            lines.append(f"- {note}")
        lines.append("")
        lines.append("Please inspect `validation_feature_group_manifest.csv` to verify whether discovered feature components match the original main experiment definitions.")
        lines.append("")

    lines.append("## 12. Important Caveat")
    lines.append("")
    lines.append(
        "This script discovers feature groups from the processed dataset using conservative keyword rules. "
        "If the original project contains explicit feature-group definitions elsewhere, those definitions should be preferred. "
        "The generated feature manifest is provided to support manual verification."
    )
    lines.append("")

    OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8-sig")


# ============================================================
# Main
# ============================================================

def main() -> None:
    print("Loading dataset...")
    df = load_dataset()
    dev_train_df, val_df, final_train_df, test_df = split_by_year(df)

    print(f"Dataset shape: {df.shape}")
    print(f"Development train: {dev_train_df.shape}, positives={int(dev_train_df[TARGET_COL].sum())}")
    print(f"Validation: {val_df.shape}, positives={int(val_df[TARGET_COL].sum())}")
    print(f"Final refit train: {final_train_df.shape}, positives={int(final_train_df[TARGET_COL].sum())}")
    print(f"Test: {test_df.shape}, positives={int(test_df[TARGET_COL].sum())}")
    print(f"Optional libraries: XGB={HAS_XGB}, LGBM={HAS_LGBM}, CAT={HAS_CAT}")

    all_cols = get_all_numeric_feature_cols(df)
    print(f"All candidate full multi-source features: {len(all_cols)}")

    components = discover_components(df, all_cols)
    main_groups, ablation_groups, topk_groups, missing_notes = build_feature_groups(components)
    all_groups_for_manifest = {
        **{f"main::{k}": v for k, v in main_groups.items()},
        **{f"ablation::{k}": v for k, v in ablation_groups.items()},
        **{f"topk::{k}": v for k, v in topk_groups.items()},
    }
    write_feature_manifest(components, all_groups_for_manifest)

    print("\nDiscovered component feature counts:")
    for name, cols in components.items():
        print(f"  - {name}: {len(cols)}")

    selected_hgb, hgb_validation_results = select_hgb_config(
        dev_train_df=dev_train_df,
        val_df=val_df,
        full_features=components["full"],
    )
    save_csv(hgb_validation_results, OUTPUT_DIR / "validation_hgb_config_selection_all_results.csv")
    write_selected_hgb_json(selected_hgb, hgb_validation_results, df)

    print(f"\nSelected fixed HGB config: {selected_hgb.config_id}, weight={selected_hgb.weight_mode}")
    print(f"Params: {selected_hgb.params}")

    table1 = evaluate_feature_groups(selected_hgb, final_train_df, test_df, main_groups, "main_results")
    table2 = evaluate_feature_groups(selected_hgb, final_train_df, test_df, ablation_groups, "ablation_results")
    table3a = evaluate_feature_groups(selected_hgb, final_train_df, test_df, topk_groups, "mda_topk_hgb")
    table3b = make_topk_delta(table3a)

    save_csv(round4_df(table1), OUT_TABLE1)
    save_csv(round4_df(table2), OUT_TABLE2)
    save_csv(round4_df(table3a), OUT_TABLE3A)
    save_csv(round4_df(table3b), OUT_TABLE3B)

    model_validation_results, table4 = run_model_comparison(
        dev_train_df=dev_train_df,
        val_df=val_df,
        final_train_df=final_train_df,
        test_df=test_df,
        full_features=components["full"],
    )
    save_csv(round4_df(model_validation_results), OUTPUT_DIR / "validation_table_4_model_comparison_validation_all_results.csv")
    save_csv(round4_df(table4), OUT_TABLE4)

    checks = build_core_checks(table1, table3a)
    save_csv(round4_df(checks), OUTPUT_DIR / "validation_core_conclusion_checks.csv")

    write_decision_summary(
        df=df,
        selected_hgb=selected_hgb,
        hgb_validation_results=hgb_validation_results,
        table1=table1,
        table2=table2,
        table3a=table3a,
        table3b=table3b,
        table4=table4,
        checks=checks,
        missing_notes=missing_notes,
        model_validation_results=model_validation_results,
    )

    print("\nValidation protocol main experiment replication completed.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Decision summary: {OUT_SUMMARY}")
    print("\nImportant: inspect validation_feature_group_manifest.csv to confirm feature group discovery.")


if __name__ == "__main__":
    main()
