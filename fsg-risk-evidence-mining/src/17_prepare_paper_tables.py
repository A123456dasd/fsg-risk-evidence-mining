"""
整理论文最终实验表格。

输入：
1. outputs/reports/ablation_financial_guided_mda_results.csv
2. outputs/reports/yearly_robustness_results.csv
3. outputs/reports/expanding_window_results_by_year.csv
4. outputs/reports/expanding_window_results_pooled.csv
5. outputs/reports/final_case_summary.csv
6. outputs/reports/baseline_results_v3.csv  可选

输出：
1. outputs/reports/paper_table_main_results.csv
2. outputs/reports/paper_table_ablation.csv
3. outputs/reports/paper_table_yearly_robustness.csv
4. outputs/reports/paper_table_expanding_window_by_year.csv
5. outputs/reports/paper_table_expanding_window_pooled.csv
6. outputs/reports/paper_table_case_summary.csv
7. outputs/reports/paper_table_model_comparison.csv  如果 baseline_results_v3.csv 存在
8. outputs/reports/paper_tables_for_paper.md

用途：
将主实验、消融实验、年度稳健性、扩展窗口实验和案例分析结果整理成论文可直接使用的表格。
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from utils import REPORT_DIR, read_csv_auto, save_csv

warnings.filterwarnings("ignore")


# ============================================================
# 输入文件
# ============================================================

ABLATION_PATH = REPORT_DIR / "ablation_financial_guided_mda_results.csv"
YEARLY_PATH = REPORT_DIR / "yearly_robustness_results.csv"
EXPANDING_BY_YEAR_PATH = REPORT_DIR / "expanding_window_results_by_year.csv"
EXPANDING_POOLED_PATH = REPORT_DIR / "expanding_window_results_pooled.csv"
FINAL_CASE_PATH = REPORT_DIR / "final_case_summary.csv"
BASELINE_V3_PATH = REPORT_DIR / "baseline_results_v3.csv"

# ============================================================
# 输出文件
# ============================================================

OUT_MAIN_TABLE = REPORT_DIR / "paper_table_main_results.csv"
OUT_ABLATION_TABLE = REPORT_DIR / "paper_table_ablation.csv"
OUT_YEARLY_TABLE = REPORT_DIR / "paper_table_yearly_robustness.csv"
OUT_EXPANDING_BY_YEAR_TABLE = REPORT_DIR / "paper_table_expanding_window_by_year.csv"
OUT_EXPANDING_POOLED_TABLE = REPORT_DIR / "paper_table_expanding_window_pooled.csv"
OUT_CASE_TABLE = REPORT_DIR / "paper_table_case_summary.csv"
OUT_MODEL_COMPARISON_TABLE = REPORT_DIR / "paper_table_model_comparison.csv"
OUT_MARKDOWN = REPORT_DIR / "paper_tables_for_paper.md"


METRIC_COLS = [
    "AUC",
    "PR_AUC",
    "Precision",
    "Recall",
    "F1",
    "Top5%Recall",
    "Top10%Recall",
]

DISPLAY_METRIC_COLS = [
    "AUC",
    "PR_AUC",
    "Top5%Recall",
    "Top10%Recall",
]

FEATURE_ORDER = {
    "财务 only": 1,
    "财务 + 年报语气": 2,
    "财务 + 原始MD&A统计": 3,
    "财务 + 财务引导MD&A证据": 4,
    "财务 + 原始MD&A统计 + 财务引导MD&A证据": 5,
    "财务 + 新闻舆情": 6,
    "财务 + 原始MD&A统计 + 新闻舆情": 7,
    "财务 + 财务引导MD&A证据 + 新闻舆情": 8,
    "财务 + 年报语气 + 新闻舆情": 9,
    "全部多源特征": 10,
    "全部结构化特征": 10,
}


# ============================================================
# 工具函数
# ============================================================

def read_required_csv(path: Path) -> pd.DataFrame:
    """读取必要文件。"""
    if not path.exists():
        raise RuntimeError(f"缺少必要文件：{path}")

    return read_csv_auto(path)


def read_optional_csv(path: Path) -> pd.DataFrame | None:
    """读取可选文件。"""
    if not path.exists():
        return None

    return read_csv_auto(path)


def round_metric_cols(df: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    """对指标列保留小数。"""
    out = df.copy()

    for col in METRIC_COLS + ["随机PR_AUC基准", "测试正样本比例", "正样本比例"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(decimals)

    return out


def add_feature_order(df: pd.DataFrame) -> pd.DataFrame:
    """增加特征组排序字段。"""
    out = df.copy()

    if "特征组" in out.columns:
        out["_feature_order"] = out["特征组"].map(FEATURE_ORDER).fillna(999)

    return out


def select_existing_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """筛选实际存在的列。"""
    return [col for col in cols if col in df.columns]


def sort_table(df: pd.DataFrame, extra_cols: list[str] | None = None) -> pd.DataFrame:
    """按特征组和其他字段排序。"""
    out = add_feature_order(df)

    sort_cols = []

    if extra_cols:
        sort_cols.extend([col for col in extra_cols if col in out.columns])

    if "_feature_order" in out.columns:
        sort_cols.append("_feature_order")

    if "模型" in out.columns:
        sort_cols.append("模型")

    if sort_cols:
        out = out.sort_values(sort_cols)

    out = out.drop(columns=["_feature_order"], errors="ignore")

    return out


def get_hgb_rows(df: pd.DataFrame) -> pd.DataFrame:
    """筛选 HistGradientBoosting 结果。"""
    if "模型" not in df.columns:
        return df.copy()

    return df[df["模型"] == "HistGradientBoosting"].copy()


def df_to_markdown(df: pd.DataFrame) -> str:
    """DataFrame 转 Markdown 表格。"""
    if df.empty:
        return "（无数据）"

    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def format_case_probability(value) -> str:
    """格式化案例概率。"""
    try:
        return f"{float(value):.4f}"
    except Exception:
        return ""


# ============================================================
# 表 1：主实验结果
# ============================================================

def build_main_results_table(ablation: pd.DataFrame) -> pd.DataFrame:
    """
    主实验结果表。

    使用消融实验里的 HGB 结果，因为这里的特征组拆分最清楚。
    """
    df = get_hgb_rows(ablation)

    keep_groups = [
        "财务 only",
        "财务 + 原始MD&A统计",
        "财务 + 财务引导MD&A证据",
        "财务 + 新闻舆情",
        "财务 + 财务引导MD&A证据 + 新闻舆情",
        "全部多源特征",
    ]

    df = df[df["特征组"].isin(keep_groups)].copy()

    cols = [
        "特征组",
        "模型",
        "特征数",
        "训练样本数",
        "测试样本数",
        "训练正样本数",
        "测试正样本数",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]

    df = df[select_existing_cols(df, cols)].copy()
    df = round_metric_cols(df)
    df = sort_table(df)

    return df


# ============================================================
# 表 2：财务引导 MD&A 消融实验
# ============================================================

def build_ablation_table(ablation: pd.DataFrame) -> pd.DataFrame:
    """构建财务引导 MD&A 证据消融表。"""
    df = get_hgb_rows(ablation)

    keep_groups = [
        "财务 only",
        "财务 + 原始MD&A统计",
        "财务 + 财务引导MD&A证据",
        "财务 + 原始MD&A统计 + 财务引导MD&A证据",
        "财务 + 新闻舆情",
        "财务 + 财务引导MD&A证据 + 新闻舆情",
        "全部多源特征",
    ]

    df = df[df["特征组"].isin(keep_groups)].copy()

    # 计算相对财务 only 的提升
    base = df[df["特征组"] == "财务 only"]

    if not base.empty:
        base_auc = float(base["AUC"].iloc[0])
        base_pr = float(base["PR_AUC"].iloc[0])
        base_top5 = float(base["Top5%Recall"].iloc[0])
        base_top10 = float(base["Top10%Recall"].iloc[0])
    else:
        base_auc = base_pr = base_top5 = base_top10 = np.nan

    df["ΔAUC_vs_财务only"] = pd.to_numeric(df["AUC"], errors="coerce") - base_auc
    df["ΔPR_AUC_vs_财务only"] = pd.to_numeric(df["PR_AUC"], errors="coerce") - base_pr
    df["ΔTop5_vs_财务only"] = pd.to_numeric(df["Top5%Recall"], errors="coerce") - base_top5
    df["ΔTop10_vs_财务only"] = pd.to_numeric(df["Top10%Recall"], errors="coerce") - base_top10

    cols = [
        "特征组",
        "模型",
        "特征数",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
        "ΔAUC_vs_财务only",
        "ΔPR_AUC_vs_财务only",
        "ΔTop5_vs_财务only",
        "ΔTop10_vs_财务only",
    ]

    df = df[select_existing_cols(df, cols)].copy()
    df = round_metric_cols(df)

    for col in [
        "ΔAUC_vs_财务only",
        "ΔPR_AUC_vs_财务only",
        "ΔTop5_vs_财务only",
        "ΔTop10_vs_财务only",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(4)

    df = sort_table(df)

    return df


# ============================================================
# 表 3：分年度稳健性
# ============================================================

def build_yearly_robustness_table(yearly: pd.DataFrame) -> pd.DataFrame:
    """构建固定训练集下的年度稳健性表。"""
    df = get_hgb_rows(yearly)

    keep_groups = [
        "财务 only",
        "财务 + 财务引导MD&A证据 + 新闻舆情",
        "全部多源特征",
    ]

    df = df[df["特征组"].isin(keep_groups)].copy()

    cols = [
        "特征组",
        "测试期",
        "测试年份",
        "测试样本数",
        "测试正样本数",
        "随机PR_AUC基准",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]

    df = df[select_existing_cols(df, cols)].copy()
    df = round_metric_cols(df)
    df = sort_table(df, extra_cols=["测试期"])

    return df


# ============================================================
# 表 4：扩展窗口评估
# ============================================================

def build_expanding_by_year_table(expanding_by_year: pd.DataFrame) -> pd.DataFrame:
    """构建扩展窗口逐年结果表。"""
    df = expanding_by_year.copy()

    keep_groups = [
        "财务 only",
        "财务 + 财务引导MD&A证据 + 新闻舆情",
        "全部多源特征",
    ]

    df = df[df["特征组"].isin(keep_groups)].copy()

    cols = [
        "特征组",
        "测试期",
        "训练起始年",
        "训练结束年",
        "测试年份",
        "预测事件年份",
        "测试样本数",
        "测试正样本数",
        "随机PR_AUC基准",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]

    df = df[select_existing_cols(df, cols)].copy()
    df = round_metric_cols(df)
    df = sort_table(df, extra_cols=["测试期"])

    return df


def build_expanding_pooled_table(expanding_pooled: pd.DataFrame) -> pd.DataFrame:
    """构建扩展窗口合并结果表。"""
    df = expanding_pooled.copy()

    keep_groups = [
        "财务 only",
        "财务 + 原始MD&A统计",
        "财务 + 财务引导MD&A证据",
        "财务 + 新闻舆情",
        "财务 + 财务引导MD&A证据 + 新闻舆情",
        "全部多源特征",
    ]

    df = df[df["特征组"].isin(keep_groups)].copy()

    cols = [
        "特征组",
        "评估方式",
        "测试期",
        "测试样本数",
        "测试正样本数",
        "随机PR_AUC基准",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]

    df = df[select_existing_cols(df, cols)].copy()
    df = round_metric_cols(df)
    df = sort_table(df)

    return df


# ============================================================
# 表 5：模型对比，可选
# ============================================================

def build_model_comparison_table(baseline_v3: pd.DataFrame | None) -> pd.DataFrame:
    """构建模型对比表。"""
    if baseline_v3 is None or baseline_v3.empty:
        return pd.DataFrame()

    df = baseline_v3.copy()

    # 优先使用全部结构化/全部多源特征，如果名称不一致则尽量兼容
    target_groups = ["全部多源特征", "全部结构化特征"]

    sub = df[df["特征组"].isin(target_groups)].copy()

    if sub.empty:
        # 如果没有明确名称，则取每个模型 PR-AUC 最好的行
        sub = (
            df.sort_values(["模型", "PR_AUC"], ascending=[True, False])
            .groupby("模型", as_index=False)
            .head(1)
            .copy()
        )

    cols = [
        "特征组",
        "模型",
        "特征数",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]

    sub = sub[select_existing_cols(sub, cols)].copy()
    sub = round_metric_cols(sub)
    sub = sub.sort_values("PR_AUC", ascending=False)

    return sub


# ============================================================
# 表 6：案例汇总
# ============================================================

def build_case_summary_table(case_summary: pd.DataFrame) -> pd.DataFrame:
    """构建案例分析汇总表。"""
    df = case_summary.copy()

    cols = [
        "案例名称",
        "股票代码",
        "股票简称",
        "行业名称",
        "年份",
        "事件年份",
        "变动后的证券简称",
        "变动原因",
        "pred_prob_financial_only",
        "pred_prob_all_multi_source",
        "pred_prob_gain",
        "risk_rank_all_multi_source",
        "财务弱项标签",
        "新闻总数",
        "负面新闻数",
        "负面新闻占比",
    ]

    df = df[select_existing_cols(df, cols)].copy()

    rename_map = {
        "年份": "特征年份",
        "pred_prob_financial_only": "财务only预测概率",
        "pred_prob_all_multi_source": "全部多源预测概率",
        "pred_prob_gain": "多源增益",
        "risk_rank_all_multi_source": "风险排名",
    }

    df = df.rename(columns=rename_map)

    for col in ["财务only预测概率", "全部多源预测概率", "多源增益", "负面新闻占比"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(4)

    for col in ["新闻总数", "负面新闻数", "风险排名"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(0).astype("Int64")

    return df


# ============================================================
# Markdown 汇总
# ============================================================

def write_markdown_report(
    main_table: pd.DataFrame,
    ablation_table: pd.DataFrame,
    yearly_table: pd.DataFrame,
    expanding_by_year_table: pd.DataFrame,
    expanding_pooled_table: pd.DataFrame,
    model_comparison_table: pd.DataFrame,
    case_table: pd.DataFrame,
) -> None:
    """写出 Markdown 版本，方便复制进论文草稿。"""
    lines = []

    lines.append("# 论文实验结果表汇总")
    lines.append("")

    lines.append("## 表 1 主实验结果")
    lines.append("")
    lines.append(df_to_markdown(main_table))
    lines.append("")

    lines.append("## 表 2 财务状态引导 MD&A 证据消融实验")
    lines.append("")
    lines.append(df_to_markdown(ablation_table))
    lines.append("")

    lines.append("## 表 3 固定训练集下的分年度稳健性验证")
    lines.append("")
    lines.append(df_to_markdown(yearly_table))
    lines.append("")

    lines.append("## 表 4 扩展窗口逐年评估")
    lines.append("")
    lines.append(df_to_markdown(expanding_by_year_table))
    lines.append("")

    lines.append("## 表 5 扩展窗口合并结果")
    lines.append("")
    lines.append(df_to_markdown(expanding_pooled_table))
    lines.append("")

    if not model_comparison_table.empty:
        lines.append("## 表 6 模型对比结果")
        lines.append("")
        lines.append(df_to_markdown(model_comparison_table))
        lines.append("")

    lines.append("## 表 7 典型案例汇总")
    lines.append("")
    lines.append(df_to_markdown(case_table))
    lines.append("")

    OUT_MARKDOWN.write_text("\n".join(lines), encoding="utf-8-sig")


# ============================================================
# 主函数
# ============================================================

def main() -> None:
    ablation = read_required_csv(ABLATION_PATH)
    yearly = read_required_csv(YEARLY_PATH)
    expanding_by_year = read_required_csv(EXPANDING_BY_YEAR_PATH)
    expanding_pooled = read_required_csv(EXPANDING_POOLED_PATH)
    final_case = read_required_csv(FINAL_CASE_PATH)
    baseline_v3 = read_optional_csv(BASELINE_V3_PATH)

    main_table = build_main_results_table(ablation)
    ablation_table = build_ablation_table(ablation)
    yearly_table = build_yearly_robustness_table(yearly)
    expanding_by_year_table = build_expanding_by_year_table(expanding_by_year)
    expanding_pooled_table = build_expanding_pooled_table(expanding_pooled)
    model_comparison_table = build_model_comparison_table(baseline_v3)
    case_table = build_case_summary_table(final_case)

    save_csv(main_table, OUT_MAIN_TABLE)
    save_csv(ablation_table, OUT_ABLATION_TABLE)
    save_csv(yearly_table, OUT_YEARLY_TABLE)
    save_csv(expanding_by_year_table, OUT_EXPANDING_BY_YEAR_TABLE)
    save_csv(expanding_pooled_table, OUT_EXPANDING_POOLED_TABLE)
    save_csv(case_table, OUT_CASE_TABLE)

    if not model_comparison_table.empty:
        save_csv(model_comparison_table, OUT_MODEL_COMPARISON_TABLE)

    write_markdown_report(
        main_table=main_table,
        ablation_table=ablation_table,
        yearly_table=yearly_table,
        expanding_by_year_table=expanding_by_year_table,
        expanding_pooled_table=expanding_pooled_table,
        model_comparison_table=model_comparison_table,
        case_table=case_table,
    )

    print("已输出论文表格：")
    print(OUT_MAIN_TABLE)
    print(OUT_ABLATION_TABLE)
    print(OUT_YEARLY_TABLE)
    print(OUT_EXPANDING_BY_YEAR_TABLE)
    print(OUT_EXPANDING_POOLED_TABLE)
    print(OUT_CASE_TABLE)

    if not model_comparison_table.empty:
        print(OUT_MODEL_COMPARISON_TABLE)

    print(OUT_MARKDOWN)

    print()
    print("主实验表：")
    print(main_table)

    print()
    print("扩展窗口合并结果：")
    print(expanding_pooled_table)


if __name__ == "__main__":
    main()