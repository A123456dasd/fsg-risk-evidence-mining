"""
财务状态引导 MD&A 证据特征消融实验。

目的：
验证新增的财务状态引导 MD&A Top-k 风险证据特征是否能带来增量预测效果。

输入：
data/processed/firm_year_dataset_v3.csv

输出：
outputs/reports/ablation_financial_guided_mda_results.csv
outputs/reports/ablation_feature_group_report.csv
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

DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v3.csv"
OUT_RESULT_PATH = REPORT_DIR / "ablation_financial_guided_mda_results.csv"
OUT_GROUP_REPORT_PATH = REPORT_DIR / "ablation_feature_group_report.csv"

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


def to_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """将指定列转为数值型。"""
    out = df[cols].copy()

    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def is_numeric_usable(df: pd.DataFrame, col: str) -> bool:
    """判断字段是否可作为数值特征。"""
    if col not in df.columns:
        return False

    s = pd.to_numeric(df[col], errors="coerce")
    return s.notna().sum() > 0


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
    """
    Top-k Recall：
    按预测概率从高到低取前 top_ratio 的样本，
    看覆盖了多少真实正样本。
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    k = max(1, int(len(y_true) * top_ratio))
    top_idx = np.argsort(-y_prob)[:k]

    positives = y_true.sum()

    if positives == 0:
        return np.nan

    return y_true[top_idx].sum() / positives


def evaluate_model(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """计算分类指标。"""
    y_pred = (y_prob >= threshold).astype(int)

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
    将 V3 数据集中的特征拆分为：
    1. 财务特征
    2. 年报语气特征
    3. 原始 MD&A 统计特征
    4. 财务引导 MD&A 证据特征
    5. 新闻舆情特征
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

    used_cols = set(tone_cols + news_cols + original_mda_cols + guided_mda_cols)

    financial_cols = [
        col for col in candidate_cols
        if col not in used_cols
    ]

    groups = {
        "财务 only": financial_cols,
        "财务 + 年报语气": financial_cols + tone_cols,
        "财务 + 原始MD&A统计": financial_cols + original_mda_cols,
        "财务 + 财务引导MD&A证据": financial_cols + guided_mda_cols,
        "财务 + 原始MD&A统计 + 财务引导MD&A证据": (
            financial_cols + original_mda_cols + guided_mda_cols
        ),
        "财务 + 新闻舆情": financial_cols + news_cols,
        "财务 + 财务引导MD&A证据 + 新闻舆情": (
            financial_cols + guided_mda_cols + news_cols
        ),
        "财务 + 原始MD&A统计 + 新闻舆情": (
            financial_cols + original_mda_cols + news_cols
        ),
        "财务 + 年报语气 + 新闻舆情": (
            financial_cols + tone_cols + news_cols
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
            "财务引导MD&A证据特征",
            "新闻舆情特征",
        ],
        "字段数量": [
            len(financial_cols),
            len(tone_cols),
            len(original_mda_cols),
            len(guided_mda_cols),
            len(news_cols),
        ],
        "字段示例": [
            "、".join(financial_cols[:20]),
            "、".join(tone_cols[:20]),
            "、".join(original_mda_cols[:20]),
            "、".join(guided_mda_cols[:20]),
            "、".join(news_cols[:20]),
        ],
    })

    save_csv(group_report, OUT_GROUP_REPORT_PATH)

    print("\n特征类别字段数量：")
    print(group_report[["特征类别", "字段数量"]])

    return groups


def get_models() -> dict:
    """
    消融实验模型。

    这里先以 HistGradientBoosting 为主模型，
    RandomForest 作为辅助对照。
    """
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


def main() -> None:
    if not DATASET_PATH.exists():
        raise RuntimeError(
            f"没有找到 {DATASET_PATH}，请先运行 11_merge_financial_guided_features.py"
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

        X_train = to_numeric_frame(train_df, cols)
        y_train = train_df[TARGET_COL].values

        X_test = to_numeric_frame(test_df, cols)
        y_test = test_df[TARGET_COL].values

        valid_cols = [
            col for col in X_train.columns
            if X_train[col].notna().sum() > 0
        ]

        X_train = X_train[valid_cols]
        X_test = X_test[valid_cols]

        if not valid_cols:
            continue

        for model_name, model in models.items():
            print(
                f"\n训练模型: {group_name} | {model_name} | 特征数: {len(valid_cols)}"
            )

            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_test)[:, 1]

            metrics = evaluate_model(y_test, y_prob)

            row = {
                "特征组": group_name,
                "模型": model_name,
                "特征数": len(valid_cols),
                "训练样本数": len(train_df),
                "测试样本数": len(test_df),
                "训练正样本数": int(y_train.sum()),
                "测试正样本数": int(y_test.sum()),
            }

            row.update(metrics)
            rows.append(row)

    results = pd.DataFrame(rows)
    save_csv(results, OUT_RESULT_PATH)

    print("\n已输出:", OUT_RESULT_PATH)
    print("已输出:", OUT_GROUP_REPORT_PATH)

    print("\n消融实验结果：")
    if not results.empty:
        display_cols = [
            "特征组",
            "模型",
            "特征数",
            "AUC",
            "PR_AUC",
            "Recall",
            "F1",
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