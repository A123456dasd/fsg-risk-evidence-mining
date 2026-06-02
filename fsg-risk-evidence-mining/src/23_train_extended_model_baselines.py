"""
补充 CatBoost 和 XGBoost 的模型对比实验。

目的：
在当前最终主数据 firm_year_dataset_v3.csv 上，补充更强的表格模型 baseline：
1. LogisticRegression
2. RandomForest
3. HistGradientBoosting
4. LightGBM
5. XGBoost
6. CatBoost

输入：
data/processed/firm_year_dataset_v3.csv

输出：
outputs/reports/extended_model_baseline_results.csv
outputs/reports/paper_table_model_comparison_extended.csv
outputs/reports/extended_model_baseline_summary.md
"""

import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

from utils import (
    PROCESSED_DIR,
    REPORT_DIR,
    read_csv_auto,
    save_csv,
    normalize_code_column,
)

warnings.filterwarnings("ignore")


TARGET_COL = "risk_label_next_year"

DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v3.csv"

OUT_RESULT_PATH = REPORT_DIR / "extended_model_baseline_results.csv"
OUT_MODEL_TABLE_PATH = REPORT_DIR / "paper_table_model_comparison_extended.csv"
OUT_MARKDOWN_PATH = REPORT_DIR / "extended_model_baseline_summary.md"

TRAIN_START = 2010
TRAIN_END = 2020
TEST_START = 2021
TEST_END = 2023


# ============================================================
# 基础工具函数
# ============================================================

def make_unique_columns(columns: list[str]) -> list[str]:
    """防止重复列名。"""
    seen = {}
    new_cols = []

    for col in columns:
        if col not in seen:
            seen[col] = 0
            new_cols.append(col)
        else:
            seen[col] += 1
            new_cols.append(f"{col}_{seen[col]}")

    return new_cols


def safe_numeric(series: pd.Series) -> pd.Series:
    """安全转数值。"""
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def to_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """将指定列转成数值型。"""
    out = df[cols].copy()

    for col in out.columns:
        out[col] = safe_numeric(out[col])

    return out


def is_numeric_usable(df: pd.DataFrame, col: str) -> bool:
    """判断字段是否可以作为数值特征。"""
    if col not in df.columns:
        return False

    return safe_numeric(df[col]).notna().sum() > 0


def deduplicate_keep_order(cols: list[str]) -> list[str]:
    """保留顺序去重。"""
    seen = set()
    result = []

    for col in cols:
        if col not in seen:
            result.append(col)
            seen.add(col)

    return result


def topk_recall(y_true: np.ndarray, y_prob: np.ndarray, top_ratio: float) -> float:
    """计算 Top-k Recall。"""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    positives = y_true.sum()

    if positives == 0:
        return np.nan

    k = max(1, int(len(y_true) * top_ratio))
    top_idx = np.argsort(-y_prob)[:k]

    return y_true[top_idx].sum() / positives


def evaluate_model(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """计算评估指标。"""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    y_pred = (y_prob >= 0.5).astype(int)

    result = {}

    if len(np.unique(y_true)) >= 2:
        result["AUC"] = roc_auc_score(y_true, y_prob)
        result["PR_AUC"] = average_precision_score(y_true, y_prob)
    else:
        result["AUC"] = np.nan
        result["PR_AUC"] = np.nan

    result["Precision"] = precision_score(y_true, y_pred, zero_division=0)
    result["Recall"] = recall_score(y_true, y_pred, zero_division=0)
    result["F1"] = f1_score(y_true, y_pred, zero_division=0)
    result["Top5%Recall"] = topk_recall(y_true, y_prob, top_ratio=0.05)
    result["Top10%Recall"] = topk_recall(y_true, y_prob, top_ratio=0.10)

    return result


# ============================================================
# 特征分组
# ============================================================

def get_candidate_numeric_cols(df: pd.DataFrame) -> list[str]:
    """获取所有可用数值特征列。"""
    exclude_cols = {
        TARGET_COL,
        "股票代码",
        "证券代码",
        "年份",
        "统计截止日期",
        "会计年度",
        "执行日期",
        "变动公布日期",
        "事件年份",
    }

    exclude_keywords = [
        "简称",
        "名称",
        "中文全称",
        "主营业务",
        "统一社会信用代码",
        "路径",
        "文本",
        "公告内容",
        "变动原因",
        "行业代码C",
        "行业名称C",
        "行业代码D",
        "行业名称D",
    ]

    candidate_cols = []

    for col in df.columns:
        if col in exclude_cols:
            continue

        if any(keyword in col for keyword in exclude_keywords):
            continue

        if is_numeric_usable(df, col):
            candidate_cols.append(col)

    return candidate_cols


def split_feature_groups(df: pd.DataFrame) -> dict:
    """
    拆分用于扩展模型 baseline 的特征组。

    为了控制运行时间，这里重点跑三组：
    1. 财务 only
    2. 财务 + 财务引导 MD&A 证据 + 新闻舆情
    3. 全部多源特征
    """
    candidate_cols = get_candidate_numeric_cols(df)

    tone_keywords = [
        "年报",
        "LM",
        "台大",
        "TONE",
        "Tone",
        "tone",
        "annual_tone",
    ]

    guided_mda_keywords = [
        "fg_mda",
        "_fg_mda",
        "财务引导",
    ]

    original_mda_keywords = [
        "MD&A",
        "MDA",
        "mda",
        "正面词汇",
        "负面词汇",
        "文字数量",
        "词汇数量",
        "句子数量",
        "经营分析",
    ]

    news_keywords = [
        "新闻",
        "网络",
        "报刊",
        "情感",
        "原创",
        "标题提及",
        "正文提及",
        "媒体",
        "no_news",
    ]

    guided_mda_cols = [
        col for col in candidate_cols
        if any(keyword in col for keyword in guided_mda_keywords)
    ]

    tone_cols = [
        col for col in candidate_cols
        if any(keyword in col for keyword in tone_keywords)
        and col not in guided_mda_cols
    ]

    news_cols = [
        col for col in candidate_cols
        if any(keyword in col for keyword in news_keywords)
        and col not in guided_mda_cols
    ]

    original_mda_cols = [
        col for col in candidate_cols
        if any(keyword in col for keyword in original_mda_keywords)
        and col not in guided_mda_cols
        and col not in tone_cols
        and col not in news_cols
    ]

    used_cols = set(tone_cols + original_mda_cols + guided_mda_cols + news_cols)

    financial_cols = [
        col for col in candidate_cols
        if col not in used_cols
    ]

    groups = {
        "财务 only": financial_cols,
        "财务 + 财务引导MD&A证据 + 新闻舆情": (
            financial_cols + guided_mda_cols + news_cols
        ),
        "全部多源特征": (
            financial_cols
            + tone_cols
            + original_mda_cols
            + guided_mda_cols
            + news_cols
        ),
    }

    groups = {
        name: deduplicate_keep_order(cols)
        for name, cols in groups.items()
        if len(cols) > 0
    }

    print("\n特征组数量：")
    for name, cols in groups.items():
        print(f"{name}: {len(cols)}")

    return groups


# ============================================================
# 模型定义
# ============================================================

def try_import_lightgbm():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier
    except Exception:
        return None


def try_import_xgboost():
    try:
        from xgboost import XGBClassifier
        return XGBClassifier
    except Exception:
        return None


def try_import_catboost():
    try:
        from catboost import CatBoostClassifier
        return CatBoostClassifier
    except Exception:
        return None


def get_models(y_train: np.ndarray) -> dict:
    """
    构造扩展 baseline 模型。

    注意：
    - CatBoost / XGBoost 如果没有安装，会自动跳过；
    - XGBoost 使用 scale_pos_weight 处理类别不平衡；
    - CatBoost 使用 auto_class_weights="Balanced"。
    """
    pos = int(np.sum(y_train == 1))
    neg = int(np.sum(y_train == 0))

    scale_pos_weight = neg / pos if pos > 0 else 1.0

    models = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )),
        ]),

        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]),

        "HistGradientBoosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                random_state=42,
            )),
        ]),
    }

    LGBMClassifier = try_import_lightgbm()
    if LGBMClassifier is not None:
        models["LightGBM"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", LGBMClassifier(
                n_estimators=500,
                learning_rate=0.03,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )),
        ])
    else:
        print("提示：未检测到 lightgbm，跳过 LightGBM。")

    XGBClassifier = try_import_xgboost()
    if XGBClassifier is not None:
        models["XGBoost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=500,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="binary:logistic",
                eval_metric="aucpr",
                tree_method="hist",
                scale_pos_weight=scale_pos_weight,
                random_state=42,
                n_jobs=-1,
            )),
        ])
    else:
        print("提示：未检测到 xgboost，跳过 XGBoost。请运行：pip install xgboost")

    CatBoostClassifier = try_import_catboost()
    if CatBoostClassifier is not None:
        models["CatBoost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", CatBoostClassifier(
                iterations=500,
                learning_rate=0.03,
                depth=6,
                loss_function="Logloss",
                eval_metric="PRAUC",
                auto_class_weights="Balanced",
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
            )),
        ])
    else:
        print("提示：未检测到 catboost，跳过 CatBoost。请运行：pip install catboost")

    return models


# ============================================================
# 输出整理
# ============================================================

def build_model_comparison_table(results: pd.DataFrame) -> pd.DataFrame:
    """整理全部多源特征下的模型对比表。"""
    df = results[results["特征组"] == "全部多源特征"].copy()

    cols = [
        "特征组",
        "模型",
        "特征数",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]

    df = df[cols].copy()

    for col in ["AUC", "PR_AUC", "Top5%Recall", "Top10%Recall"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").round(4)

    df = df.rename(columns={
        "PR_AUC": "PR-AUC",
        "Top5%Recall": "Top5% Recall",
        "Top10%Recall": "Top10% Recall",
    })

    df = df.sort_values("PR-AUC", ascending=False)

    return df


def df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "（无数据）"

    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def write_markdown_report(results: pd.DataFrame, model_table: pd.DataFrame) -> None:
    """写出 Markdown 汇总。"""
    lines = []

    lines.append("# Extended Model Baseline Results")
    lines.append("")

    lines.append("## Model Comparison on All Multi-source Features")
    lines.append("")
    lines.append(df_to_markdown(model_table))
    lines.append("")

    lines.append("## Full Results")
    lines.append("")

    display_cols = [
        "特征组",
        "模型",
        "特征数",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]

    full = results[display_cols].copy()

    for col in ["AUC", "PR_AUC", "Top5%Recall", "Top10%Recall"]:
        full[col] = pd.to_numeric(full[col], errors="coerce").round(4)

    full = full.sort_values(["特征组", "PR_AUC"], ascending=[True, False])

    lines.append(df_to_markdown(full))

    OUT_MARKDOWN_PATH.write_text("\n".join(lines), encoding="utf-8-sig")


# ============================================================
# 主函数
# ============================================================

def main() -> None:
    if not DATASET_PATH.exists():
        raise RuntimeError(
            f"没有找到 {DATASET_PATH}，请先生成 firm_year_dataset_v3.csv"
        )

    df = read_csv_auto(DATASET_PATH)
    df.columns = make_unique_columns(df.columns)
    df = normalize_code_column(df)

    if "年份" not in df.columns:
        raise ValueError("数据集中没有找到“年份”字段。")

    if TARGET_COL not in df.columns:
        raise ValueError(f"数据集中没有找到标签字段：{TARGET_COL}")

    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    df = df.dropna(subset=["股票代码", "年份", TARGET_COL]).copy()
    df["年份"] = df["年份"].astype(int)
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    df = df[df["年份"].between(2010, 2023)].copy()

    train_df = df[df["年份"].between(TRAIN_START, TRAIN_END)].copy()
    test_df = df[df["年份"].between(TEST_START, TEST_END)].copy()

    print("数据集规模:", df.shape)
    print("训练集:", train_df.shape, f"年份: {TRAIN_START}-{TRAIN_END}")
    print("测试集:", test_df.shape, f"年份: {TEST_START}-{TEST_END}")
    print("训练集标签分布:")
    print(train_df[TARGET_COL].value_counts())
    print("测试集标签分布:")
    print(test_df[TARGET_COL].value_counts())

    feature_groups = split_feature_groups(df)

    rows = []

    for group_name, cols in feature_groups.items():
        cols = [col for col in cols if col in df.columns]

        x_train = to_numeric_frame(train_df, cols)
        y_train = train_df[TARGET_COL].values

        x_test = to_numeric_frame(test_df, cols)
        y_test = test_df[TARGET_COL].values

        valid_cols = [
            col for col in x_train.columns
            if x_train[col].notna().sum() > 0
        ]

        x_train = x_train[valid_cols]
        x_test = x_test[valid_cols]

        if not valid_cols:
            continue

        models = get_models(y_train)

        for model_name, model in models.items():
            print(
                f"\n训练模型: {group_name} | {model_name} | 特征数: {len(valid_cols)}"
            )

            model.fit(x_train, y_train)
            y_prob = model.predict_proba(x_test)[:, 1]

            metrics = evaluate_model(y_test, y_prob)

            row = {
                "特征组": group_name,
                "模型": model_name,
                "特征数": len(valid_cols),
                "训练样本数": len(train_df),
                "测试样本数": len(test_df),
                "训练正样本数": int(y_train.sum()),
                "测试正样本数": int(y_test.sum()),
                "测试正样本比例": float(np.mean(y_test)),
                "随机PR_AUC基准": float(np.mean(y_test)),
            }

            row.update(metrics)
            rows.append(row)

    results = pd.DataFrame(rows)
    save_csv(results, OUT_RESULT_PATH)

    model_table = build_model_comparison_table(results)
    save_csv(model_table, OUT_MODEL_TABLE_PATH)

    write_markdown_report(results, model_table)

    print()
    print("已输出:")
    print(OUT_RESULT_PATH)
    print(OUT_MODEL_TABLE_PATH)
    print(OUT_MARKDOWN_PATH)

    print()
    print("全部多源特征模型对比：")
    print(model_table)


if __name__ == "__main__":
    main()