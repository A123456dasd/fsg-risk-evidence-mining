"""
扩展窗口时间外评估实验。

目的：
模拟真实业务中“每年新增标签后重新训练模型，再预测下一年风险”的场景。

标签定义：
用 t 年特征预测 t+1 年是否发生 ST / 特殊处理风险。

实验设计：
1. 训练 2010-2020，测试 2021 特征年，对应预测 2022 风险；
2. 训练 2010-2021，测试 2022 特征年，对应预测 2023 风险；
3. 训练 2010-2022，测试 2023 特征年，对应预测 2024 风险。

输入：
data/processed/firm_year_dataset_v3.csv

输出：
outputs/reports/expanding_window_results_by_year.csv
outputs/reports/expanding_window_results_pooled.csv
outputs/reports/expanding_window_feature_group_report.csv
"""

import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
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

OUT_BY_YEAR_PATH = REPORT_DIR / "expanding_window_results_by_year.csv"
OUT_POOLED_PATH = REPORT_DIR / "expanding_window_results_pooled.csv"
OUT_GROUP_REPORT_PATH = REPORT_DIR / "expanding_window_feature_group_report.csv"

EVALUATION_PLAN = [
    {
        "测试期": "2021",
        "训练起始年": 2010,
        "训练结束年": 2020,
        "测试年份": [2021],
        "预测事件年份": 2022,
    },
    {
        "测试期": "2022",
        "训练起始年": 2010,
        "训练结束年": 2021,
        "测试年份": [2022],
        "预测事件年份": 2023,
    },
    {
        "测试期": "2023",
        "训练起始年": 2010,
        "训练结束年": 2022,
        "测试年份": [2023],
        "预测事件年份": 2024,
    },
]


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
    拆分扩展窗口实验特征组。

    分组：
    1. 财务 only
    2. 财务 + 原始 MD&A 统计
    3. 财务 + 财务引导 MD&A 证据
    4. 财务 + 新闻舆情
    5. 财务 + 财务引导 MD&A 证据 + 新闻舆情
    6. 全部多源特征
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
        "财务 + 原始MD&A统计": financial_cols + original_mda_cols,
        "财务 + 财务引导MD&A证据": financial_cols + guided_mda_cols,
        "财务 + 新闻舆情": financial_cols + news_cols,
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


def build_model() -> Pipeline:
    """构造主模型。"""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=42,
        )),
    ])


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


def train_and_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
) -> tuple[np.ndarray, int]:
    """训练模型并预测测试集概率。"""
    valid_cols = [
        col for col in cols
        if col in train_df.columns and safe_numeric(train_df[col]).notna().sum() > 0
    ]

    if not valid_cols:
        raise RuntimeError("没有可用特征列。")

    x_train = to_numeric_frame(train_df, valid_cols)
    y_train = train_df[TARGET_COL].values

    x_test = to_numeric_frame(test_df, valid_cols)

    model = build_model()
    model.fit(x_train, y_train)

    y_prob = model.predict_proba(x_test)[:, 1]

    return y_prob, len(valid_cols)


def build_result_row(
    feature_group_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_period_name: str,
    test_years: list[int],
    prediction_event_year: int | str,
    feature_count: int,
    metrics: dict,
) -> dict:
    """构造结果行。"""
    y_true = test_df[TARGET_COL].values

    positive_count = int(y_true.sum())
    negative_count = int(len(y_true) - positive_count)
    positive_rate = float(np.mean(y_true))

    row = {
        "评估方式": "扩展窗口",
        "特征组": feature_group_name,
        "模型": "HistGradientBoosting",
        "测试期": test_period_name,
        "测试年份": ",".join(str(year) for year in test_years),
        "预测事件年份": prediction_event_year,
        "训练起始年": int(train_df["年份"].min()),
        "训练结束年": int(train_df["年份"].max()),
        "特征数": feature_count,
        "训练样本数": len(train_df),
        "测试样本数": len(test_df),
        "训练正样本数": int(train_df[TARGET_COL].sum()),
        "测试正样本数": positive_count,
        "测试负样本数": negative_count,
        "测试正样本比例": positive_rate,
        "随机PR_AUC基准": positive_rate,
    }

    row.update(metrics)

    return row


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

    print("数据集规模:", df.shape)
    print("年份范围:", df["年份"].min(), "-", df["年份"].max())
    print("标签分布:")
    print(df[TARGET_COL].value_counts())

    feature_groups = split_feature_groups(df)

    yearly_rows = []
    pooled_predictions = []

    for group_name, cols in feature_groups.items():
        print()
        print("=" * 80)
        print(f"开始特征组：{group_name}")
        print("=" * 80)

        for plan in EVALUATION_PLAN:
            train_start = plan["训练起始年"]
            train_end = plan["训练结束年"]
            test_years = plan["测试年份"]
            test_period_name = plan["测试期"]
            prediction_event_year = plan["预测事件年份"]

            train_df = df[df["年份"].between(train_start, train_end)].copy()
            test_df = df[df["年份"].isin(test_years)].copy()

            if train_df.empty or test_df.empty:
                continue

            print(
                f"训练 {train_start}-{train_end}，"
                f"测试 {test_period_name}，"
                f"特征组：{group_name}"
            )

            y_prob, feature_count = train_and_predict(train_df, test_df, cols)
            y_true = test_df[TARGET_COL].values

            metrics = evaluate_model(y_true, y_prob)

            row = build_result_row(
                feature_group_name=group_name,
                train_df=train_df,
                test_df=test_df,
                test_period_name=test_period_name,
                test_years=test_years,
                prediction_event_year=prediction_event_year,
                feature_count=feature_count,
                metrics=metrics,
            )

            yearly_rows.append(row)

            pooled_part = pd.DataFrame({
                "特征组": group_name,
                "测试期": test_period_name,
                "年份": test_df["年份"].values,
                "y_true": y_true,
                "y_prob": y_prob,
            })

            pooled_predictions.append(pooled_part)

    yearly_results = pd.DataFrame(yearly_rows)
    save_csv(yearly_results, OUT_BY_YEAR_PATH)

    # =========================================================
    # 合并各年预测结果，计算扩展窗口整体表现
    # =========================================================
    if pooled_predictions:
        pooled_df = pd.concat(pooled_predictions, ignore_index=True)
        pooled_rows = []

        for group_name, sub in pooled_df.groupby("特征组"):
            y_true = sub["y_true"].values
            y_prob = sub["y_prob"].values

            metrics = evaluate_model(y_true, y_prob)

            positive_count = int(y_true.sum())
            negative_count = int(len(y_true) - positive_count)
            positive_rate = float(np.mean(y_true))

            row = {
                "评估方式": "扩展窗口_逐年训练后合并预测",
                "特征组": group_name,
                "模型": "HistGradientBoosting",
                "测试期": "2021-2023",
                "测试年份": "2021,2022,2023",
                "预测事件年份": "2022,2023,2024",
                "训练起始年": "逐年扩展",
                "训练结束年": "2020/2021/2022",
                "特征数": np.nan,
                "训练样本数": np.nan,
                "测试样本数": len(sub),
                "训练正样本数": np.nan,
                "测试正样本数": positive_count,
                "测试负样本数": negative_count,
                "测试正样本比例": positive_rate,
                "随机PR_AUC基准": positive_rate,
            }

            row.update(metrics)
            pooled_rows.append(row)

        pooled_results = pd.DataFrame(pooled_rows)
    else:
        pooled_results = pd.DataFrame()

    save_csv(pooled_results, OUT_POOLED_PATH)

    print()
    print("已输出:")
    print(OUT_BY_YEAR_PATH)
    print(OUT_POOLED_PATH)
    print(OUT_GROUP_REPORT_PATH)

    print()
    print("扩展窗口年度结果：")
    if not yearly_results.empty:
        display_cols = [
            "特征组",
            "测试期",
            "训练结束年",
            "测试样本数",
            "测试正样本数",
            "AUC",
            "PR_AUC",
            "随机PR_AUC基准",
            "Top5%Recall",
            "Top10%Recall",
        ]
        print(yearly_results[display_cols].sort_values(["特征组", "测试期"]))

    print()
    print("扩展窗口合并结果：")
    if not pooled_results.empty:
        display_cols = [
            "特征组",
            "测试期",
            "测试样本数",
            "测试正样本数",
            "AUC",
            "PR_AUC",
            "随机PR_AUC基准",
            "Top5%Recall",
            "Top10%Recall",
        ]
        print(pooled_results[display_cols].sort_values("PR_AUC", ascending=False))


if __name__ == "__main__":
    main()