"""
整理 MD&A Top-k 策略对照实验表格。

目的：
将 21_train_mda_topk_comparison.py 的结果整理成论文可直接使用的表格，
重点比较：
1. random MD&A Top-k
2. risk-word-only MD&A Top-k
3. financial-state-guided MD&A Top-k

输入：
outputs/reports/mda_topk_comparison_results.csv
outputs/reports/mda_topk_comparison_feature_group_report.csv

输出：
outputs/reports/paper_table_mda_topk_comparison.csv
outputs/reports/paper_table_mda_topk_comparison_hgb_only.csv
outputs/reports/paper_table_mda_topk_comparison_with_delta.csv
outputs/reports/paper_table_mda_topk_comparison.md
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from utils import REPORT_DIR, read_csv_auto, save_csv

warnings.filterwarnings("ignore")


INPUT_RESULT_PATH = REPORT_DIR / "mda_topk_comparison_results.csv"
INPUT_GROUP_REPORT_PATH = REPORT_DIR / "mda_topk_comparison_feature_group_report.csv"

OUT_FULL_TABLE_PATH = REPORT_DIR / "paper_table_mda_topk_comparison.csv"
OUT_HGB_TABLE_PATH = REPORT_DIR / "paper_table_mda_topk_comparison_hgb_only.csv"
OUT_DELTA_TABLE_PATH = REPORT_DIR / "paper_table_mda_topk_comparison_with_delta.csv"
OUT_MARKDOWN_PATH = REPORT_DIR / "paper_table_mda_topk_comparison.md"


METRIC_COLS = [
    "AUC",
    "PR_AUC",
    "Precision",
    "Recall",
    "F1",
    "Top5%Recall",
    "Top10%Recall",
    "随机PR_AUC基准",
    "测试正样本比例",
]

DISPLAY_COLS = [
    "特征组",
    "模型",
    "特征数",
    "AUC",
    "PR_AUC",
    "Top5%Recall",
    "Top10%Recall",
]

FEATURE_ORDER = {
    "财务 only": 1,
    "财务 + random MD&A Top-k": 2,
    "财务 + risk-word-only MD&A Top-k": 3,
    "财务 + financial-state-guided MD&A Top-k": 4,
    "财务 + 原始MD&A统计": 5,
    "财务 + 原始MD&A统计 + financial-state-guided MD&A Top-k": 6,
    "财务 + random MD&A Top-k + 新闻舆情": 7,
    "财务 + risk-word-only MD&A Top-k + 新闻舆情": 8,
    "财务 + financial-state-guided MD&A Top-k + 新闻舆情": 9,
    "全部多源特征": 10,
}


RENAME_COLS_FOR_PAPER = {
    "PR_AUC": "PR-AUC",
    "Top5%Recall": "Top5% Recall",
    "Top10%Recall": "Top10% Recall",
    "随机PR_AUC基准": "随机PR-AUC基准",
}


def read_required_csv(path: Path) -> pd.DataFrame:
    """读取必要 CSV 文件。"""
    if not path.exists():
        raise RuntimeError(f"缺少必要文件：{path}")

    return read_csv_auto(path)


def round_metric_cols(df: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    """指标列保留小数。"""
    out = df.copy()

    for col in METRIC_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(decimals)

    delta_cols = [
        col for col in out.columns
        if col.startswith("Δ")
    ]

    for col in delta_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").round(decimals)

    return out


def add_feature_order(df: pd.DataFrame) -> pd.DataFrame:
    """增加特征组排序字段。"""
    out = df.copy()

    if "特征组" in out.columns:
        out["_feature_order"] = out["特征组"].map(FEATURE_ORDER).fillna(999)

    return out


def sort_by_feature_order(df: pd.DataFrame) -> pd.DataFrame:
    """按特征组排序。"""
    out = add_feature_order(df)

    sort_cols = []

    if "_feature_order" in out.columns:
        sort_cols.append("_feature_order")

    if "模型" in out.columns:
        sort_cols.append("模型")

    if sort_cols:
        out = out.sort_values(sort_cols)

    out = out.drop(columns=["_feature_order"], errors="ignore")

    return out


def select_existing_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """筛选实际存在的列。"""
    return [col for col in cols if col in df.columns]


def rename_for_paper(df: pd.DataFrame) -> pd.DataFrame:
    """重命名为论文展示格式。"""
    out = df.copy()
    rename_map = {
        old: new
        for old, new in RENAME_COLS_FOR_PAPER.items()
        if old in out.columns
    }
    out = out.rename(columns=rename_map)
    return out


def build_full_table(results: pd.DataFrame) -> pd.DataFrame:
    """构建完整模型结果表。"""
    keep_groups = list(FEATURE_ORDER.keys())

    df = results[results["特征组"].isin(keep_groups)].copy()

    cols = [
        "特征组",
        "模型",
        "特征数",
        "训练样本数",
        "测试样本数",
        "训练正样本数",
        "测试正样本数",
        "测试正样本比例",
        "随机PR_AUC基准",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]

    df = df[select_existing_cols(df, cols)].copy()
    df = round_metric_cols(df)
    df = sort_by_feature_order(df)
    df = rename_for_paper(df)

    return df


def build_hgb_only_table(results: pd.DataFrame) -> pd.DataFrame:
    """构建 HGB 主模型结果表。"""
    df = results[results["模型"] == "HistGradientBoosting"].copy()

    keep_groups = list(FEATURE_ORDER.keys())
    df = df[df["特征组"].isin(keep_groups)].copy()

    cols = [
        "特征组",
        "模型",
        "特征数",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]

    df = df[select_existing_cols(df, cols)].copy()
    df = round_metric_cols(df)
    df = sort_by_feature_order(df)
    df = rename_for_paper(df)

    return df


def get_metric_value(
    df: pd.DataFrame,
    feature_group: str,
    metric: str,
    model: str = "HistGradientBoosting",
) -> float:
    """读取某个特征组的指标值。"""
    sub = df[
        (df["特征组"] == feature_group)
        & (df["模型"] == model)
    ]

    if sub.empty or metric not in sub.columns:
        return np.nan

    return float(pd.to_numeric(sub[metric].iloc[0], errors="coerce"))


def build_delta_table(results: pd.DataFrame) -> pd.DataFrame:
    """
    构建核心对照表。

    重点比较：
    1. 不加新闻时：
       random / risk-word-only / financial-state-guided
    2. 加新闻时：
       random + news / risk-word-only + news / financial-state-guided + news
    """
    df = results[results["模型"] == "HistGradientBoosting"].copy()

    comparison_groups = [
        {
            "对照场景": "不含新闻舆情",
            "基准组": "财务 + random MD&A Top-k",
            "特征组": "财务 + random MD&A Top-k",
            "策略类型": "Random Top-k",
        },
        {
            "对照场景": "不含新闻舆情",
            "基准组": "财务 + random MD&A Top-k",
            "特征组": "财务 + risk-word-only MD&A Top-k",
            "策略类型": "Risk-word-only Top-k",
        },
        {
            "对照场景": "不含新闻舆情",
            "基准组": "财务 + random MD&A Top-k",
            "特征组": "财务 + financial-state-guided MD&A Top-k",
            "策略类型": "Financial-state-guided Top-k",
        },
        {
            "对照场景": "含新闻舆情",
            "基准组": "财务 + random MD&A Top-k + 新闻舆情",
            "特征组": "财务 + random MD&A Top-k + 新闻舆情",
            "策略类型": "Random Top-k + News",
        },
        {
            "对照场景": "含新闻舆情",
            "基准组": "财务 + random MD&A Top-k + 新闻舆情",
            "特征组": "财务 + risk-word-only MD&A Top-k + 新闻舆情",
            "策略类型": "Risk-word-only Top-k + News",
        },
        {
            "对照场景": "含新闻舆情",
            "基准组": "财务 + random MD&A Top-k + 新闻舆情",
            "特征组": "财务 + financial-state-guided MD&A Top-k + 新闻舆情",
            "策略类型": "Financial-state-guided Top-k + News",
        },
    ]

    rows = []

    for item in comparison_groups:
        feature_group = item["特征组"]
        baseline_group = item["基准组"]

        sub = df[df["特征组"] == feature_group].copy()

        if sub.empty:
            continue

        row = {
            "对照场景": item["对照场景"],
            "策略类型": item["策略类型"],
            "特征组": feature_group,
            "模型": "HistGradientBoosting",
            "特征数": int(sub["特征数"].iloc[0]) if "特征数" in sub.columns else np.nan,
            "AUC": get_metric_value(df, feature_group, "AUC"),
            "PR_AUC": get_metric_value(df, feature_group, "PR_AUC"),
            "Top5%Recall": get_metric_value(df, feature_group, "Top5%Recall"),
            "Top10%Recall": get_metric_value(df, feature_group, "Top10%Recall"),
        }

        baseline_auc = get_metric_value(df, baseline_group, "AUC")
        baseline_pr = get_metric_value(df, baseline_group, "PR_AUC")
        baseline_top5 = get_metric_value(df, baseline_group, "Top5%Recall")
        baseline_top10 = get_metric_value(df, baseline_group, "Top10%Recall")

        row["ΔAUC_vs_random"] = row["AUC"] - baseline_auc
        row["ΔPR_AUC_vs_random"] = row["PR_AUC"] - baseline_pr
        row["ΔTop5_vs_random"] = row["Top5%Recall"] - baseline_top5
        row["ΔTop10_vs_random"] = row["Top10%Recall"] - baseline_top10

        rows.append(row)

    out = pd.DataFrame(rows)

    out = round_metric_cols(out)

    # 为了论文展示，按场景和策略排序
    scenario_order = {
        "不含新闻舆情": 1,
        "含新闻舆情": 2,
    }

    strategy_order = {
        "Random Top-k": 1,
        "Risk-word-only Top-k": 2,
        "Financial-state-guided Top-k": 3,
        "Random Top-k + News": 1,
        "Risk-word-only Top-k + News": 2,
        "Financial-state-guided Top-k + News": 3,
    }

    out["_scenario_order"] = out["对照场景"].map(scenario_order).fillna(999)
    out["_strategy_order"] = out["策略类型"].map(strategy_order).fillna(999)
    out = out.sort_values(["_scenario_order", "_strategy_order"])
    out = out.drop(columns=["_scenario_order", "_strategy_order"], errors="ignore")

    out = rename_for_paper(out)

    # delta 列重命名为论文展示格式
    out = out.rename(columns={
        "ΔPR_AUC_vs_random": "ΔPR-AUC_vs_random",
    })

    return out


def df_to_markdown(df: pd.DataFrame) -> str:
    """DataFrame 转 Markdown。"""
    if df is None or df.empty:
        return "（无数据）"

    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def write_markdown_report(
    hgb_table: pd.DataFrame,
    delta_table: pd.DataFrame,
    full_table: pd.DataFrame,
    group_report: pd.DataFrame,
) -> None:
    """写出 Markdown 版本。"""
    lines = []

    lines.append("# MD&A Top-k 策略对照实验表")
    lines.append("")

    lines.append("## 表 A：HGB 主模型下的 Top-k 策略对照")
    lines.append("")
    lines.append(df_to_markdown(hgb_table))
    lines.append("")

    lines.append("## 表 B：相对 Random Top-k 的增量比较")
    lines.append("")
    lines.append(df_to_markdown(delta_table))
    lines.append("")

    lines.append("## 表 C：完整模型结果")
    lines.append("")
    lines.append(df_to_markdown(full_table))
    lines.append("")

    lines.append("## 表 D：特征分组报告")
    lines.append("")
    lines.append(df_to_markdown(group_report))
    lines.append("")

    OUT_MARKDOWN_PATH.write_text("\n".join(lines), encoding="utf-8-sig")


def main() -> None:
    results = read_required_csv(INPUT_RESULT_PATH)

    if INPUT_GROUP_REPORT_PATH.exists():
        group_report = read_csv_auto(INPUT_GROUP_REPORT_PATH)
    else:
        group_report = pd.DataFrame()

    full_table = build_full_table(results)
    hgb_table = build_hgb_only_table(results)
    delta_table = build_delta_table(results)

    save_csv(full_table, OUT_FULL_TABLE_PATH)
    save_csv(hgb_table, OUT_HGB_TABLE_PATH)
    save_csv(delta_table, OUT_DELTA_TABLE_PATH)

    write_markdown_report(
        hgb_table=hgb_table,
        delta_table=delta_table,
        full_table=full_table,
        group_report=group_report,
    )

    print("已输出:")
    print(OUT_FULL_TABLE_PATH)
    print(OUT_HGB_TABLE_PATH)
    print(OUT_DELTA_TABLE_PATH)
    print(OUT_MARKDOWN_PATH)

    print()
    print("HGB Top-k 对照表:")
    print(hgb_table)

    print()
    print("相对 Random Top-k 的增量表:")
    print(delta_table)


if __name__ == "__main__":
    main()