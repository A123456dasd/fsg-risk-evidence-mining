"""
Bootstrap 稳健性检验：主实验结果置信区间与差异显著性。

目的：
1. 对核心特征组的 AUC、PR-AUC、Top5% Recall、Top10% Recall 计算 bootstrap 置信区间；
2. 对关键比较进行 bootstrap paired difference test；
3. 支撑论文中“多源风险证据优于财务 only”的结论。

输入：
data/processed/firm_year_dataset_v3.csv

输出：
outputs/reports/bootstrap_metric_ci_results.csv
outputs/reports/bootstrap_pairwise_test_results.csv
outputs/reports/bootstrap_test_predictions.csv
outputs/reports/bootstrap_significance_summary.md
"""

import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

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

OUT_CI_PATH = REPORT_DIR / "bootstrap_metric_ci_results.csv"
OUT_TEST_PATH = REPORT_DIR / "bootstrap_pairwise_test_results.csv"
OUT_PRED_PATH = REPORT_DIR / "bootstrap_test_predictions.csv"
OUT_MD_PATH = REPORT_DIR / "bootstrap_significance_summary.md"

TRAIN_START = 2010
TRAIN_END = 2020
TEST_START = 2021
TEST_END = 2023

N_BOOTSTRAP = 1000
RANDOM_SEED = 42


# ============================================================
# 基础函数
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


def is_numeric_usable(df: pd.DataFrame, col: str) -> bool:
    """判断列是否至少包含一些可用数值。"""
    if col not in df.columns:
        return False

    return safe_numeric(df[col]).notna().sum() > 0


def to_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """将指定列转成数值型 DataFrame。"""
    out = df[cols].copy()

    for col in out.columns:
        out[col] = safe_numeric(out[col])

    return out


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

    positives = int(y_true.sum())

    if positives == 0:
        return np.nan

    k = max(1, int(len(y_true) * top_ratio))
    top_idx = np.argsort(-y_prob)[:k]

    return float(y_true[top_idx].sum() / positives)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """计算核心评价指标。"""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    result = {
        "AUC": np.nan,
        "PR_AUC": np.nan,
        "Top5%Recall": np.nan,
        "Top10%Recall": np.nan,
    }

    if len(np.unique(y_true)) >= 2:
        result["AUC"] = float(roc_auc_score(y_true, y_prob))
        result["PR_AUC"] = float(average_precision_score(y_true, y_prob))

    result["Top5%Recall"] = topk_recall(y_true, y_prob, 0.05)
    result["Top10%Recall"] = topk_recall(y_true, y_prob, 0.10)

    return result


# ============================================================
# 特征组构造
# ============================================================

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
    """拆分用于 bootstrap 的核心特征组。"""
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

    used_text_cols = set(
        tone_cols
        + original_mda_cols
        + guided_mda_cols
        + news_cols
    )

    financial_cols = [
        col for col in candidate_cols
        if col not in used_text_cols
    ]

    groups = {
        "财务 only": financial_cols,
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

    print("\n特征组数量：")
    for name, cols in groups.items():
        print(f"{name}: {len(cols)}")

    return groups


# ============================================================
# 模型训练与预测
# ============================================================

def build_hgb_model() -> Pipeline:
    """构造 HGB 主模型。"""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=42,
        )),
    ])


def train_and_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_groups: dict,
) -> tuple[pd.DataFrame, dict]:
    """对每个特征组训练 HGB 并生成测试集预测概率。"""
    pred_df = test_df[["股票代码", "年份", TARGET_COL]].copy()
    pred_dict = {}

    for group_name, cols in feature_groups.items():
        cols = [col for col in cols if col in train_df.columns]

        x_train = to_numeric_frame(train_df, cols)
        y_train = train_df[TARGET_COL].values

        x_test = to_numeric_frame(test_df, cols)
        y_test = test_df[TARGET_COL].values

        valid_cols = [
            col for col in x_train.columns
            if x_train[col].notna().sum() > 0
        ]

        if not valid_cols:
            print(f"跳过空特征组：{group_name}")
            continue

        x_train = x_train[valid_cols]
        x_test = x_test[valid_cols]

        print(f"\n训练 HGB：{group_name}，特征数：{len(valid_cols)}")

        model = build_hgb_model()
        model.fit(x_train, y_train)
        y_prob = model.predict_proba(x_test)[:, 1]

        pred_col = f"prob_{group_name}"
        pred_df[pred_col] = y_prob

        pred_dict[group_name] = {
            "y_true": y_test,
            "y_prob": y_prob,
            "feature_count": len(valid_cols),
        }

    return pred_df, pred_dict


# ============================================================
# Bootstrap
# ============================================================

def make_stratified_bootstrap_indices(
    y_true: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> list[np.ndarray]:
    """
    构造分层 bootstrap 样本索引。

    分层原因：
    财务困境是低频事件，如果普通 bootstrap，有些抽样可能正样本过少。
    """
    rng = np.random.default_rng(seed)

    y_true = np.asarray(y_true)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise RuntimeError("测试集中正样本或负样本为空，无法进行 bootstrap。")

    boot_indices = []

    for _ in range(n_bootstrap):
        sampled_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        sampled_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        sampled_idx = np.concatenate([sampled_pos, sampled_neg])
        rng.shuffle(sampled_idx)
        boot_indices.append(sampled_idx)

    return boot_indices


def bootstrap_metric_ci(
    pred_dict: dict,
    boot_indices: list[np.ndarray],
) -> tuple[pd.DataFrame, dict]:
    """计算每个特征组的 bootstrap 指标置信区间。"""
    rows = []
    boot_metric_values = {}

    for group_name, item in pred_dict.items():
        y_true = item["y_true"]
        y_prob = item["y_prob"]

        actual_metrics = compute_metrics(y_true, y_prob)

        metric_values = {
            "AUC": [],
            "PR_AUC": [],
            "Top5%Recall": [],
            "Top10%Recall": [],
        }

        for idx in boot_indices:
            boot_metrics = compute_metrics(y_true[idx], y_prob[idx])

            for metric_name in metric_values:
                metric_values[metric_name].append(boot_metrics[metric_name])

        boot_metric_values[group_name] = metric_values

        for metric_name, values in metric_values.items():
            arr = np.asarray(values, dtype=float)
            arr = arr[~np.isnan(arr)]

            rows.append({
                "特征组": group_name,
                "模型": "HistGradientBoosting",
                "特征数": item["feature_count"],
                "指标": metric_name,
                "原始测试集指标": actual_metrics[metric_name],
                "bootstrap_mean": float(np.mean(arr)),
                "ci_lower_2.5%": float(np.percentile(arr, 2.5)),
                "ci_upper_97.5%": float(np.percentile(arr, 97.5)),
                "bootstrap_std": float(np.std(arr)),
                "bootstrap次数": len(arr),
            })

    return pd.DataFrame(rows), boot_metric_values


def bootstrap_pairwise_tests(
    pred_dict: dict,
    boot_indices: list[np.ndarray],
) -> pd.DataFrame:
    """对关键特征组做 paired bootstrap difference test。"""
    comparisons = [
        ("财务 only", "财务 + 财务引导MD&A证据 + 新闻舆情"),
        ("财务 only", "全部多源特征"),
        ("财务 + 财务引导MD&A证据 + 新闻舆情", "全部多源特征"),
        ("财务 + 新闻舆情", "财务 + 财务引导MD&A证据 + 新闻舆情"),
    ]

    metrics = [
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]

    rows = []

    for base_name, compare_name in comparisons:
        if base_name not in pred_dict or compare_name not in pred_dict:
            continue

        y_true = pred_dict[base_name]["y_true"]

        prob_base = pred_dict[base_name]["y_prob"]
        prob_compare = pred_dict[compare_name]["y_prob"]

        original_base = compute_metrics(y_true, prob_base)
        original_compare = compute_metrics(y_true, prob_compare)

        for metric_name in metrics:
            diffs = []

            for idx in boot_indices:
                m_base = compute_metrics(y_true[idx], prob_base[idx])[metric_name]
                m_compare = compute_metrics(
                    y_true[idx],
                    prob_compare[idx],
                )[metric_name]

                if np.isnan(m_base) or np.isnan(m_compare):
                    continue

                diffs.append(m_compare - m_base)

            diff_arr = np.asarray(diffs, dtype=float)

            if len(diff_arr) == 0:
                continue

            p_left = np.mean(diff_arr <= 0)
            p_right = np.mean(diff_arr >= 0)
            p_two_sided = 2 * min(p_left, p_right)
            p_two_sided = min(float(p_two_sided), 1.0)

            rows.append({
                "基准特征组": base_name,
                "对比特征组": compare_name,
                "指标": metric_name,
                "基准原始指标": original_base[metric_name],
                "对比原始指标": original_compare[metric_name],
                "原始差值_对比减基准": (
                    original_compare[metric_name]
                    - original_base[metric_name]
                ),
                "bootstrap_diff_mean": float(np.mean(diff_arr)),
                "diff_ci_lower_2.5%": float(np.percentile(diff_arr, 2.5)),
                "diff_ci_upper_97.5%": float(np.percentile(diff_arr, 97.5)),
                "p_value_two_sided": p_two_sided,
                "bootstrap次数": len(diff_arr),
            })

    return pd.DataFrame(rows)


# ============================================================
# Markdown 报告
# ============================================================

def df_to_markdown(df: pd.DataFrame) -> str:
    """DataFrame 转 Markdown。"""
    if df.empty:
        return "（无数据）"

    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def write_markdown_report(
    ci_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
) -> None:
    """输出 Markdown 汇总报告。"""
    lines = []

    lines.append("# Bootstrap Significance and Confidence Interval Tests")
    lines.append("")
    lines.append("## Data Split")
    lines.append("")
    lines.append(f"- Training years: {TRAIN_START}-{TRAIN_END}")
    lines.append(f"- Test years: {TEST_START}-{TEST_END}")
    lines.append(f"- Training samples: {len(train_df)}")
    lines.append(f"- Test samples: {len(holdout_df)}")
    lines.append(f"- Training positives: {int(train_df[TARGET_COL].sum())}")
    lines.append(f"- Test positives: {int(holdout_df[TARGET_COL].sum())}")
    lines.append(f"- Bootstrap repetitions: {N_BOOTSTRAP}")
    lines.append("")

    lines.append("## Metric Confidence Intervals")
    lines.append("")

    ci_show = ci_df.copy()

    for col in [
        "原始测试集指标",
        "bootstrap_mean",
        "ci_lower_2.5%",
        "ci_upper_97.5%",
        "bootstrap_std",
    ]:
        ci_show[col] = pd.to_numeric(ci_show[col], errors="coerce").round(4)

    lines.append(df_to_markdown(ci_show))
    lines.append("")

    lines.append("## Paired Bootstrap Difference Tests")
    lines.append("")

    test_show = test_df.copy()

    for col in [
        "基准原始指标",
        "对比原始指标",
        "原始差值_对比减基准",
        "bootstrap_diff_mean",
        "diff_ci_lower_2.5%",
        "diff_ci_upper_97.5%",
        "p_value_two_sided",
    ]:
        test_show[col] = pd.to_numeric(test_show[col], errors="coerce").round(4)

    lines.append(df_to_markdown(test_show))
    lines.append("")

    lines.append("## Suggested Interpretation")
    lines.append("")
    lines.append(
        "If the confidence interval of the paired difference is mostly above zero, "
        "the compared feature group is considered more robust than the baseline "
        "under bootstrap resampling."
    )
    lines.append("")
    lines.append(
        "For the paper, priority should be given to PR-AUC and Top-ranked Recall, "
        "because corporate distress is a rare-event early warning problem."
    )

    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8-sig")


# ============================================================
# 主函数
# ============================================================

def main() -> None:
    if not DATASET_PATH.exists():
        raise RuntimeError(
            f"没有找到 {DATASET_PATH}，请先确认 firm_year_dataset_v3.csv 是否存在。"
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
    holdout_df = df[df["年份"].between(TEST_START, TEST_END)].copy()

    print("数据集规模:", df.shape)
    print("训练集:", train_df.shape, f"年份: {TRAIN_START}-{TRAIN_END}")
    print("测试集:", holdout_df.shape, f"年份: {TEST_START}-{TEST_END}")
    print("训练集标签分布:")
    print(train_df[TARGET_COL].value_counts())
    print("测试集标签分布:")
    print(holdout_df[TARGET_COL].value_counts())

    feature_groups = split_feature_groups(df)

    pred_df, pred_dict = train_and_predict(train_df, holdout_df, feature_groups)
    save_csv(pred_df, OUT_PRED_PATH)

    if "财务 only" not in pred_dict:
        raise RuntimeError("没有生成“财务 only”预测结果，请检查特征分组。")

    boot_indices = make_stratified_bootstrap_indices(
        y_true=holdout_df[TARGET_COL].values,
        n_bootstrap=N_BOOTSTRAP,
        seed=RANDOM_SEED,
    )

    ci_df, _ = bootstrap_metric_ci(pred_dict, boot_indices)
    save_csv(ci_df, OUT_CI_PATH)

    pairwise_df = bootstrap_pairwise_tests(pred_dict, boot_indices)
    save_csv(pairwise_df, OUT_TEST_PATH)

    write_markdown_report(ci_df, pairwise_df, train_df, holdout_df)

    print()
    print("已输出：")
    print(OUT_CI_PATH)
    print(OUT_TEST_PATH)
    print(OUT_PRED_PATH)
    print(OUT_MD_PATH)

    print()
    print("Bootstrap paired difference tests:")
    display_cols = [
        "基准特征组",
        "对比特征组",
        "指标",
        "原始差值_对比减基准",
        "diff_ci_lower_2.5%",
        "diff_ci_upper_97.5%",
        "p_value_two_sided",
    ]

    show_df = pairwise_df[display_cols].copy()

    for col in [
        "原始差值_对比减基准",
        "diff_ci_lower_2.5%",
        "diff_ci_upper_97.5%",
        "p_value_two_sided",
    ]:
        show_df[col] = pd.to_numeric(show_df[col], errors="coerce").round(4)

    print(show_df)


if __name__ == "__main__":
    main()