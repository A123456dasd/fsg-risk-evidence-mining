"""
比较三种 MD&A Top-k 段落选择策略。

目的：
验证“财务状态引导 MD&A Top-k 证据”是否优于非财务引导策略。

比较对象：
1. 财务 only
2. 财务 + random MD&A Top-k
3. 财务 + risk-word-only MD&A Top-k
4. 财务 + financial-state-guided MD&A Top-k
5. 财务 + 原始 MD&A 统计
6. 财务 + 原始 MD&A 统计 + financial-state-guided MD&A Top-k
7. 财务 + risk-word-only MD&A Top-k + 新闻舆情
8. 财务 + financial-state-guided MD&A Top-k + 新闻舆情
9. 全部多源特征

输入：
data/processed/firm_year_dataset_v4_mda_topk_comparison.csv

输出：
outputs/reports/mda_topk_comparison_results.csv
outputs/reports/mda_topk_comparison_feature_group_report.csv
"""

import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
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

DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v4_mda_topk_comparison.csv"

OUT_RESULT_PATH = REPORT_DIR / "mda_topk_comparison_results.csv"
OUT_GROUP_REPORT_PATH = REPORT_DIR / "mda_topk_comparison_feature_group_report.csv"

TRAIN_START = 2010
TRAIN_END = 2020
TEST_START = 2021
TEST_END = 2023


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
    """将指定列转为数值型。"""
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


def get_candidate_numeric_cols(df: pd.DataFrame) -> list[str]:
    """获取候选数值特征列。"""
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
        "_non_guided_mda_key_matched",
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
    拆分用于 Top-k 对照实验的特征组。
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

    guided_mda_cols = [
        col for col in candidate_cols
        if (
            col.startswith("fg_mda_")
            or col.startswith("_fg_mda")
            or "财务引导" in col
        )
    ]

    risk_word_mda_cols = [
        col for col in candidate_cols
        if col.startswith("ng_risk_mda_")
    ]

    random_mda_cols = [
        col for col in candidate_cols
        if col.startswith("ng_random_mda_")
    ]

    all_topk_cols = set(guided_mda_cols + risk_word_mda_cols + random_mda_cols)

    tone_cols = [
        col for col in candidate_cols
        if any(keyword in col for keyword in tone_keywords)
        and col not in all_topk_cols
    ]

    news_cols = [
        col for col in candidate_cols
        if any(keyword in col for keyword in news_keywords)
        and col not in all_topk_cols
    ]

    original_mda_cols = [
        col for col in candidate_cols
        if any(keyword in col for keyword in original_mda_keywords)
        and col not in all_topk_cols
        and col not in tone_cols
        and col not in news_cols
    ]

    used_cols = set(
        tone_cols
        + news_cols
        + original_mda_cols
        + guided_mda_cols
        + risk_word_mda_cols
        + random_mda_cols
    )

    financial_cols = [
        col for col in candidate_cols
        if col not in used_cols
    ]

    groups = {
        "财务 only": financial_cols,

        "财务 + random MD&A Top-k": (
            financial_cols + random_mda_cols
        ),

        "财务 + risk-word-only MD&A Top-k": (
            financial_cols + risk_word_mda_cols
        ),

        "财务 + financial-state-guided MD&A Top-k": (
            financial_cols + guided_mda_cols
        ),

        "财务 + 原始MD&A统计": (
            financial_cols + original_mda_cols
        ),

        "财务 + 原始MD&A统计 + financial-state-guided MD&A Top-k": (
            financial_cols + original_mda_cols + guided_mda_cols
        ),

        "财务 + random MD&A Top-k + 新闻舆情": (
            financial_cols + random_mda_cols + news_cols
        ),

        "财务 + risk-word-only MD&A Top-k + 新闻舆情": (
            financial_cols + risk_word_mda_cols + news_cols
        ),

        "财务 + financial-state-guided MD&A Top-k + 新闻舆情": (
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

    group_report = pd.DataFrame({
        "特征类别": [
            "财务特征",
            "年报语气特征",
            "原始MD&A统计特征",
            "财务引导MD&A Top-k特征",
            "risk-word-only MD&A Top-k特征",
            "random MD&A Top-k特征",
            "新闻舆情特征",
        ],
        "字段数量": [
            len(financial_cols),
            len(tone_cols),
            len(original_mda_cols),
            len(guided_mda_cols),
            len(risk_word_mda_cols),
            len(random_mda_cols),
            len(news_cols),
        ],
        "字段示例": [
            "、".join(financial_cols[:20]),
            "、".join(tone_cols[:20]),
            "、".join(original_mda_cols[:20]),
            "、".join(guided_mda_cols[:20]),
            "、".join(risk_word_mda_cols[:20]),
            "、".join(random_mda_cols[:20]),
            "、".join(news_cols[:20]),
        ],
    })

    save_csv(group_report, OUT_GROUP_REPORT_PATH)

    print("\n特征类别字段数量：")
    print(group_report[["特征类别", "字段数量"]])

    return groups


def get_models() -> dict:
    """对照实验模型。"""
    models = {
        "HistGradientBoosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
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
    }

    return models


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


def main() -> None:
    if not DATASET_PATH.exists():
        raise RuntimeError(
            f"没有找到 {DATASET_PATH}，请先运行 20_merge_non_guided_mda_features.py"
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

    print("数据集规模:", df.shape)
    print("年份范围:", df["年份"].min(), "-", df["年份"].max())
    print("标签分布:")
    print(df[TARGET_COL].value_counts())

    train_df = df[df["年份"].between(TRAIN_START, TRAIN_END)].copy()
    test_df = df[df["年份"].between(TEST_START, TEST_END)].copy()

    print("\n训练集:", train_df.shape, f"年份: {TRAIN_START}-{TRAIN_END}")
    print("测试集:", test_df.shape, f"年份: {TEST_START}-{TEST_END}")
    print("训练集标签分布:")
    print(train_df[TARGET_COL].value_counts())
    print("测试集标签分布:")
    print(test_df[TARGET_COL].value_counts())

    feature_groups = split_feature_groups(df)
    models = get_models()

    rows = []

    for group_name, cols in feature_groups.items():
        cols = [col for col in cols if col in df.columns]

        if not cols:
            continue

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

    print()
    print("已输出:")
    print(OUT_RESULT_PATH)
    print(OUT_GROUP_REPORT_PATH)

    print()
    print("MD&A Top-k 策略对照结果：")
    if not results.empty:
        display_cols = [
            "特征组",
            "模型",
            "特征数",
            "AUC",
            "PR_AUC",
            "Top5%Recall",
            "Top10%Recall",
        ]

        print(
            results[display_cols]
            .sort_values(["PR_AUC", "AUC"], ascending=False)
        )
    else:
        print("没有生成结果，请检查特征分组。")


if __name__ == "__main__":
    main()