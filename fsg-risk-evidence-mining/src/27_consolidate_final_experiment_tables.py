"""
整理最终论文实验表格。

目的：
1. 不重新训练模型；
2. 不覆盖原始实验结果；
3. 将已有实验输出统一整理成 paper-ready tables；
4. 生成一个总 Markdown 文件，方便后续写英文论文 Experiments 部分。

输入：
主要来自 outputs/reports/ 下已经生成的实验结果文件。

输出目录：
outputs/reports/final_paper_experiment_tables/

主要输出：
1. final_table_index.csv
2. final_experiment_tables_for_paper.md
3. 若干 final_table_*.csv
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from utils import REPORT_DIR, read_csv_auto, save_csv

warnings.filterwarnings("ignore")


FINAL_DIR = REPORT_DIR / "final_paper_experiment_tables"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

OUT_INDEX_PATH = FINAL_DIR / "final_table_index.csv"
OUT_MARKDOWN_PATH = FINAL_DIR / "final_experiment_tables_for_paper.md"


# ============================================================
# 候选输入文件
# ============================================================

TABLE_SOURCES = {
    "main_results": [
        "paper_table_main_results_polished.csv",
        "paper_table_main_results.csv",
        "paper_table_feature_group_comparison_polished.csv",
        "paper_table_feature_group_comparison.csv",
        "baseline_results_v2.csv",
        "baseline_results.csv",
    ],
    "ablation_results": [
        "paper_table_ablation_polished.csv",
        "paper_table_ablation.csv",
        "paper_table_ablation_results.csv",
        "ablation_results.csv",
    ],
    "mda_topk_hgb": [
        "paper_table_mda_topk_comparison_hgb_only.csv",
    ],
    "mda_topk_delta": [
        "paper_table_mda_topk_comparison_with_delta.csv",
    ],
    "model_comparison": [
        "paper_table_model_comparison_final.csv",
        "paper_table_model_comparison_extended.csv",
        "paper_table_model_comparison_polished.csv",
    ],
    "yearly_robustness": [
        "paper_table_yearly_robustness_polished.csv",
        "paper_table_yearly_robustness.csv",
        "yearly_robustness_results.csv",
    ],
    "expanding_window": [
        "paper_table_expanding_window_pooled_polished.csv",
        "paper_table_expanding_window_pooled.csv",
        "paper_table_expanding_window_by_year_polished.csv",
        "paper_table_expanding_window_by_year.csv",
        "expanding_window_results_pooled.csv",
        "expanding_window_results_by_year.csv",
        "expanding_window_feature_group_report.csv",
    ],
    "bootstrap_ci": [
        "bootstrap_metric_ci_results.csv",
    ],
    "bootstrap_pairwise": [
        "bootstrap_pairwise_test_results.csv",
    ],
    "random_topk_multiseed_summary": [
        "random_topk_multiseed_summary.csv",
    ],
    "random_topk_delta_summary": [
        "random_topk_vs_guided_multiseed_delta_summary.csv",
    ],
    "case_study": [
        "paper_table_case_study_final.csv",
        "paper_table_case_summary.csv",
        "case_analysis_final_table.csv",
        "case_candidates_final.csv",
    ],
}


# ============================================================
# 基础工具函数
# ============================================================

def find_first_existing(candidates: list[str]) -> Path | None:
    """在 outputs/reports 下寻找第一个存在的候选文件。"""
    for name in candidates:
        path = REPORT_DIR / name
        if path.exists():
            return path
    return None


def read_optional_table(key: str) -> tuple[pd.DataFrame | None, Path | None]:
    """读取可选表格。"""
    path = find_first_existing(TABLE_SOURCES[key])

    if path is None:
        return None, None

    df = read_csv_auto(path)
    return df, path


def round_numeric_cols(df: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    """数值列保留小数。"""
    out = df.copy()

    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce").round(decimals)

    return out


def normalize_metric_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """统一常见指标列名。"""
    out = df.copy()

    rename_map = {
        "PR_AUC": "PR-AUC",
        "Top5%Recall": "Top5% Recall",
        "Top10%Recall": "Top10% Recall",
        "随机PR_AUC基准": "随机PR-AUC基准",
        "ci_lower_2.5%": "CI Lower 2.5%",
        "ci_upper_97.5%": "CI Upper 97.5%",
        "diff_ci_lower_2.5%": "Diff CI Lower 2.5%",
        "diff_ci_upper_97.5%": "Diff CI Upper 97.5%",
        "p_value_two_sided": "p-value",
        "原始差值_对比减基准": "Difference",
        "bootstrap_diff_mean": "Bootstrap Diff Mean",
    }

    rename_map = {
        old: new
        for old, new in rename_map.items()
        if old in out.columns
    }

    out = out.rename(columns=rename_map)

    return out


def select_existing_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """筛选实际存在的列。"""
    return [col for col in cols if col in df.columns]


def save_final_table(
    df: pd.DataFrame,
    filename: str,
) -> Path:
    """保存最终表格。"""
    out_path = FINAL_DIR / filename
    save_csv(df, out_path)
    return out_path


def df_to_markdown(df: pd.DataFrame) -> str:
    """DataFrame 转 Markdown。"""
    if df is None or df.empty:
        return "（无数据）"

    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


# ============================================================
# 各类表格整理函数
# ============================================================

def clean_general_result_table(df: pd.DataFrame) -> pd.DataFrame:
    """整理一般实验结果表。"""
    out = df.copy()
    out = normalize_metric_column_names(out)
    out = round_numeric_cols(out)

    preferred_cols = [
        "特征组",
        "模型",
        "特征数",
        "AUC",
        "PR-AUC",
        "Top5% Recall",
        "Top10% Recall",
        "Precision",
        "Recall",
        "F1",
    ]

    existing = select_existing_cols(out, preferred_cols)

    if existing:
        out = out[existing].copy()

    return out


def clean_mda_delta_table(df: pd.DataFrame) -> pd.DataFrame:
    """整理 MD&A Top-k 相对 random 的增量表。"""
    out = df.copy()
    out = normalize_metric_column_names(out)

    rename_map = {
        "ΔPR_AUC_vs_random": "ΔPR-AUC_vs_random",
        "ΔTop5_vs_random": "ΔTop5 Recall_vs_random",
        "ΔTop10_vs_random": "ΔTop10 Recall_vs_random",
    }

    out = out.rename(columns={
        old: new
        for old, new in rename_map.items()
        if old in out.columns
    })

    preferred_cols = [
        "对照场景",
        "策略类型",
        "特征组",
        "模型",
        "特征数",
        "AUC",
        "PR-AUC",
        "Top5% Recall",
        "Top10% Recall",
        "ΔAUC_vs_random",
        "ΔPR-AUC_vs_random",
        "ΔTop5 Recall_vs_random",
        "ΔTop10 Recall_vs_random",
    ]

    existing = select_existing_cols(out, preferred_cols)

    if existing:
        out = out[existing].copy()

    out = round_numeric_cols(out)

    return out


def clean_bootstrap_pairwise_table(df: pd.DataFrame) -> pd.DataFrame:
    """整理 paired bootstrap 差异检验表。"""
    out = df.copy()
    out = normalize_metric_column_names(out)

    # 重点保留论文最需要的几个比较
    key_comparisons = [
        ("财务 only", "全部多源特征"),
        ("财务 only", "财务 + 财务引导MD&A证据 + 新闻舆情"),
        ("财务 + 新闻舆情", "财务 + 财务引导MD&A证据 + 新闻舆情"),
    ]

    if "基准特征组" in out.columns and "对比特征组" in out.columns:
        mask = pd.Series(False, index=out.index)

        for base, compare in key_comparisons:
            mask = mask | (
                (out["基准特征组"] == base)
                & (out["对比特征组"] == compare)
            )

        out = out[mask].copy()

    metric_col = "指标"

    if metric_col in out.columns:
        out = out[out[metric_col].isin([
            "AUC",
            "PR_AUC",
            "PR-AUC",
            "Top5%Recall",
            "Top5% Recall",
            "Top10%Recall",
            "Top10% Recall",
        ])].copy()

        out[metric_col] = out[metric_col].replace({
            "PR_AUC": "PR-AUC",
            "Top5%Recall": "Top5% Recall",
            "Top10%Recall": "Top10% Recall",
        })

    preferred_cols = [
        "基准特征组",
        "对比特征组",
        "指标",
        "基准原始指标",
        "对比原始指标",
        "Difference",
        "Bootstrap Diff Mean",
        "Diff CI Lower 2.5%",
        "Diff CI Upper 97.5%",
        "p-value",
        "bootstrap次数",
    ]

    existing = select_existing_cols(out, preferred_cols)

    if existing:
        out = out[existing].copy()

    out = round_numeric_cols(out)

    return out


def clean_bootstrap_ci_table(df: pd.DataFrame) -> pd.DataFrame:
    """整理 bootstrap 置信区间表。"""
    out = df.copy()
    out = normalize_metric_column_names(out)

    if "指标" in out.columns:
        out["指标"] = out["指标"].replace({
            "PR_AUC": "PR-AUC",
            "Top5%Recall": "Top5% Recall",
            "Top10%Recall": "Top10% Recall",
        })

    preferred_groups = [
        "财务 only",
        "财务 + 财务引导MD&A证据 + 新闻舆情",
        "全部多源特征",
    ]

    if "特征组" in out.columns:
        out = out[out["特征组"].isin(preferred_groups)].copy()

    preferred_cols = [
        "特征组",
        "模型",
        "特征数",
        "指标",
        "原始测试集指标",
        "bootstrap_mean",
        "CI Lower 2.5%",
        "CI Upper 97.5%",
        "bootstrap_std",
        "bootstrap次数",
    ]

    existing = select_existing_cols(out, preferred_cols)

    if existing:
        out = out[existing].copy()

    out = round_numeric_cols(out)

    return out


def clean_random_topk_delta_summary(df: pd.DataFrame) -> pd.DataFrame:
    """整理 random Top-k 多 seed 差异汇总表。"""
    out = df.copy()

    if "指标" in out.columns:
        out["指标"] = out["指标"].replace({
            "PR_AUC": "PR-AUC",
            "Top5%Recall": "Top5% Recall",
            "Top10%Recall": "Top10% Recall",
        })

    preferred_cols = [
        "对照场景",
        "指标",
        "guided_minus_random_mean",
        "guided_minus_random_std",
        "guided_minus_random_min",
        "guided_minus_random_max",
        "guided优于random的seed数",
        "总seed数",
        "guided优于random的比例",
    ]

    existing = select_existing_cols(out, preferred_cols)

    if existing:
        out = out[existing].copy()

    out = round_numeric_cols(out)

    return out


def clean_random_topk_multiseed_summary(df: pd.DataFrame) -> pd.DataFrame:
    """整理 random Top-k 多 seed mean/std 表。"""
    out = df.copy()

    if "指标" in out.columns:
        out["指标"] = out["指标"].replace({
            "PR_AUC": "PR-AUC",
            "Top5%Recall": "Top5% Recall",
            "Top10%Recall": "Top10% Recall",
        })

    preferred_cols = [
        "特征组",
        "指标",
        "mean",
        "std",
        "min",
        "max",
        "n",
    ]

    existing = select_existing_cols(out, preferred_cols)

    if existing:
        out = out[existing].copy()

    out = round_numeric_cols(out)

    return out


def clean_yearly_robustness_table(df: pd.DataFrame) -> pd.DataFrame:
    """整理年度稳健性表，保留测试年份/测试窗口等时间字段，过滤合并年度结果。"""
    out = df.copy()
    out = normalize_metric_column_names(out)
    out = round_numeric_cols(out)

    # 如果年度表中同时包含 pooled 结果，例如 "2021,2022,2023"，
    # 则在 Yearly Robustness 表中只保留单年测试结果。
    year_col = None
    for col in ["测试年份", "test_year", "年份", "评估年份", "预测年份"]:
        if col in out.columns:
            year_col = col
            break

    if year_col is not None:
        out[year_col] = out[year_col].astype(str)
        out = out[~out[year_col].str.contains(",", regex=False, na=False)].copy()

    # 优先保留年度相关核心列 + 指标列
    year_candidate_cols = [
        "测试年份",
        "test_year",
        "年份",
        "评估年份",
        "预测年份",
        "测试窗口",
        "test_window",
        "训练年份",
        "训练区间",
        "测试区间",
    ]
    metric_cols = [
        "特征组",
        "模型",
        "特征数",
        "AUC",
        "PR-AUC",
        "Top5% Recall",
        "Top10% Recall",
        "Precision",
        "Recall",
        "F1",
    ]

    # 合并列优先级：年度列 > 指标列
    preferred_cols = select_existing_cols(out, year_candidate_cols) + select_existing_cols(out, metric_cols)
    if preferred_cols:
        out = out[preferred_cols].copy()

    return out


# ============================================================
# 主流程
# ============================================================

def main() -> None:
    index_rows = []
    markdown_sections = []

    markdown_sections.append("# Final Experiment Tables for Paper")
    markdown_sections.append("")
    markdown_sections.append(
        "This file consolidates the final experimental tables for the paper draft. "
        "The tables are generated from existing experiment outputs without retraining models."
    )
    markdown_sections.append("")

    table_plan = [
        {
            "key": "main_results",
            "table_id": "Table 1",
            "title": "Main Results by Feature Group",
            "output": "final_table_1_main_results.csv",
            "cleaner": clean_general_result_table,
            "paper_usage": "Main results: show whether multi-source evidence improves corporate distress prediction.",
            "required": False,
        },
        {
            "key": "ablation_results",
            "table_id": "Table 2",
            "title": "Ablation Study",
            "output": "final_table_2_ablation_results.csv",
            "cleaner": clean_general_result_table,
            "paper_usage": "Ablation: show the contribution of different information sources.",
            "required": False,
        },
        {
            "key": "mda_topk_hgb",
            "table_id": "Table 3A",
            "title": "MD&A Top-k Strategy Comparison under HGB",
            "output": "final_table_3a_mda_topk_hgb.csv",
            "cleaner": clean_general_result_table,
            "paper_usage": "Top-k comparison: compare random, risk-word-only, and financial-state-guided MD&A evidence.",
            "required": True,
        },
        {
            "key": "mda_topk_delta",
            "table_id": "Table 3B",
            "title": "MD&A Top-k Strategy Delta over Random Top-k",
            "output": "final_table_3b_mda_topk_delta.csv",
            "cleaner": clean_mda_delta_table,
            "paper_usage": "Top-k delta: show improvement over random paragraph selection.",
            "required": True,
        },
        {
            "key": "model_comparison",
            "table_id": "Table 4",
            "title": "Extended Model Baseline Comparison",
            "output": "final_table_4_model_comparison.csv",
            "cleaner": clean_general_result_table,
            "paper_usage": "Model comparison: justify HGB against LR/RF/LightGBM/XGBoost/CatBoost.",
            "required": True,
        },
        {
            "key": "yearly_robustness",
            "table_id": "Table 5",
            "title": "Yearly Robustness Evaluation",
            "output": "final_table_5_yearly_robustness.csv",
            "cleaner": clean_yearly_robustness_table,
            "paper_usage": "Yearly robustness: show performance across test years.",
            "required": False,
        },
        {
            "key": "expanding_window",
            "table_id": "Table 6",
            "title": "Expanding-window Evaluation",
            "output": "final_table_6_expanding_window.csv",
            "cleaner": clean_general_result_table,
            "paper_usage": "Temporal validation: approximate realistic year-by-year model updating.",
            "required": False,
        },
        {
            "key": "bootstrap_ci",
            "table_id": "Table 7A",
            "title": "Bootstrap Confidence Intervals",
            "output": "final_table_7a_bootstrap_ci.csv",
            "cleaner": clean_bootstrap_ci_table,
            "paper_usage": "Robustness check: confidence intervals for key feature groups.",
            "required": True,
        },
        {
            "key": "bootstrap_pairwise",
            "table_id": "Table 7B",
            "title": "Paired Bootstrap Difference Tests",
            "output": "final_table_7b_bootstrap_pairwise.csv",
            "cleaner": clean_bootstrap_pairwise_table,
            "paper_usage": "Robustness check: paired bootstrap tests for key comparisons.",
            "required": True,
        },
        {
            "key": "random_topk_multiseed_summary",
            "table_id": "Table 8A",
            "title": "Random Top-k Multi-seed Summary",
            "output": "final_table_8a_random_topk_multiseed_summary.csv",
            "cleaner": clean_random_topk_multiseed_summary,
            "paper_usage": "Robustness check: summarize random Top-k performance across 10 seeds.",
            "required": True,
        },
        {
            "key": "random_topk_delta_summary",
            "table_id": "Table 8B",
            "title": "Guided vs Random Top-k Multi-seed Delta",
            "output": "final_table_8b_guided_vs_random_multiseed_delta.csv",
            "cleaner": clean_random_topk_delta_summary,
            "paper_usage": "Robustness check: show guided Top-k consistently beats random Top-k in PR-AUC and Top5% Recall.",
            "required": True,
        },
        {
            "key": "case_study",
            "table_id": "Table 9",
            "title": "Case Study and Explainability Summary",
            "output": "final_table_9_case_study.csv",
            "cleaner": clean_general_result_table,
            "paper_usage": "Case study: support evidence-chain explanation.",
            "required": False,
        },
    ]

    for item in table_plan:
        raw_df, source_path = read_optional_table(item["key"])

        if raw_df is None:
            status = "missing_required" if item["required"] else "missing_optional"

            index_rows.append({
                "table_id": item["table_id"],
                "title": item["title"],
                "source_file": "",
                "output_file": "",
                "status": status,
                "paper_usage": item["paper_usage"],
            })

            markdown_sections.append(f"## {item['table_id']}: {item['title']}")
            markdown_sections.append("")
            markdown_sections.append(f"Status: {status}")
            markdown_sections.append("")
            markdown_sections.append("No source file found. This table was skipped.")
            markdown_sections.append("")

            continue

        cleaned = item["cleaner"](raw_df)
        out_path = save_final_table(cleaned, item["output"])

        index_rows.append({
            "table_id": item["table_id"],
            "title": item["title"],
            "source_file": str(source_path),
            "output_file": str(out_path),
            "status": "generated",
            "paper_usage": item["paper_usage"],
        })

        markdown_sections.append(f"## {item['table_id']}: {item['title']}")
        markdown_sections.append("")
        markdown_sections.append(f"Source: `{source_path.name}`")
        markdown_sections.append("")
        markdown_sections.append(f"Paper usage: {item['paper_usage']}")
        markdown_sections.append("")
        markdown_sections.append(df_to_markdown(cleaned))
        markdown_sections.append("")

    # ========================================================
    # 总索引
    # ========================================================
    index_df = pd.DataFrame(index_rows)
    save_csv(index_df, OUT_INDEX_PATH)

    markdown_sections.append("## Table Index")
    markdown_sections.append("")
    markdown_sections.append(df_to_markdown(index_df))
    markdown_sections.append("")

    markdown_sections.append("## Suggested Experiment Section Structure")
    markdown_sections.append("")
    markdown_sections.append("1. Dataset and label construction")
    markdown_sections.append("2. Experimental setup and evaluation metrics")
    markdown_sections.append("3. Main results and ablation study")
    markdown_sections.append("4. MD&A Top-k evidence selection comparison")
    markdown_sections.append("5. Model comparison")
    markdown_sections.append("6. Temporal robustness and expanding-window evaluation")
    markdown_sections.append("7. Bootstrap and random Top-k multi-seed robustness checks")
    markdown_sections.append("8. Case study and explainability analysis")
    markdown_sections.append("")

    OUT_MARKDOWN_PATH.write_text(
        "\n".join(markdown_sections),
        encoding="utf-8-sig",
    )

    print()
    print("最终实验表格整理完成。")
    print()
    print("输出目录:")
    print(FINAL_DIR)
    print()
    print("总索引:")
    print(OUT_INDEX_PATH)
    print()
    print("Markdown 汇总:")
    print(OUT_MARKDOWN_PATH)
    print()
    print("表格索引:")
    print(index_df)


if __name__ == "__main__":
    main()