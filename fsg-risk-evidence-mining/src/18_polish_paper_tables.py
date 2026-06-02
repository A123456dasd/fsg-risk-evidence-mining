"""
润色论文实验表格格式。

主要修正：
1. 股票代码保留 6 位字符串；
2. 将“全部结构化特征”统一改为“全部多源特征”；
3. 调整分年度稳健性表和扩展窗口逐年表的排序；
4. 规范指标列小数位；
5. 生成 polished 版本 CSV 和 Markdown，便于直接复制进论文。

输入：
outputs/reports/paper_table_main_results.csv
outputs/reports/paper_table_ablation.csv
outputs/reports/paper_table_yearly_robustness.csv
outputs/reports/paper_table_expanding_window_by_year.csv
outputs/reports/paper_table_expanding_window_pooled.csv
outputs/reports/paper_table_case_summary.csv
outputs/reports/paper_table_model_comparison.csv

输出：
outputs/reports/paper_table_main_results_polished.csv
outputs/reports/paper_table_ablation_polished.csv
outputs/reports/paper_table_yearly_robustness_polished.csv
outputs/reports/paper_table_expanding_window_by_year_polished.csv
outputs/reports/paper_table_expanding_window_pooled_polished.csv
outputs/reports/paper_table_case_summary_polished.csv
outputs/reports/paper_table_model_comparison_polished.csv
outputs/reports/paper_tables_for_paper_polished.md
outputs/reports/paper_tables_polish_summary.csv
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

INPUT_TABLES = {
    "main": REPORT_DIR / "paper_table_main_results.csv",
    "ablation": REPORT_DIR / "paper_table_ablation.csv",
    "yearly": REPORT_DIR / "paper_table_yearly_robustness.csv",
    "expanding_by_year": REPORT_DIR / "paper_table_expanding_window_by_year.csv",
    "expanding_pooled": REPORT_DIR / "paper_table_expanding_window_pooled.csv",
    "case": REPORT_DIR / "paper_table_case_summary.csv",
    "model_comparison": REPORT_DIR / "paper_table_model_comparison.csv",
}


# ============================================================
# 输出文件
# ============================================================

OUTPUT_TABLES = {
    "main": REPORT_DIR / "paper_table_main_results_polished.csv",
    "ablation": REPORT_DIR / "paper_table_ablation_polished.csv",
    "yearly": REPORT_DIR / "paper_table_yearly_robustness_polished.csv",
    "expanding_by_year": REPORT_DIR / "paper_table_expanding_window_by_year_polished.csv",
    "expanding_pooled": REPORT_DIR / "paper_table_expanding_window_pooled_polished.csv",
    "case": REPORT_DIR / "paper_table_case_summary_polished.csv",
    "model_comparison": REPORT_DIR / "paper_table_model_comparison_polished.csv",
}

OUT_MARKDOWN = REPORT_DIR / "paper_tables_for_paper_polished.md"
OUT_SUMMARY = REPORT_DIR / "paper_tables_polish_summary.csv"


# ============================================================
# 排序规则
# ============================================================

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
}

PERIOD_ORDER = {
    "2021": 1,
    "2022": 2,
    "2023": 3,
    "2021-2023": 4,
}


METRIC_COLS = [
    "AUC",
    "PR_AUC",
    "PR-AUC",
    "Precision",
    "Recall",
    "F1",
    "Top5%Recall",
    "Top10%Recall",
    "随机PR_AUC基准",
    "随机PR-AUC基准",
    "测试正样本比例",
    "正样本比例",
    "负面新闻占比",
    "财务only预测概率",
    "全部多源预测概率",
    "多源增益",
    "ΔAUC_vs_财务only",
    "ΔPR_AUC_vs_财务only",
    "ΔTop5_vs_财务only",
    "ΔTop10_vs_财务only",
]


RENAME_COLS_FOR_PAPER = {
    "PR_AUC": "PR-AUC",
    "随机PR_AUC基准": "随机PR-AUC基准",
    "Top5%Recall": "Top5% Recall",
    "Top10%Recall": "Top10% Recall",
    "risk_label_next_year": "真实标签",
}


# ============================================================
# 工具函数
# ============================================================

def read_optional_table(path: Path) -> pd.DataFrame | None:
    """读取可选表格。"""
    if not path.exists():
        return None

    return read_csv_auto(path)


def normalize_feature_names(df: pd.DataFrame) -> pd.DataFrame:
    """统一特征组命名。"""
    out = df.copy()

    if "特征组" in out.columns:
        out["特征组"] = out["特征组"].replace({
            "全部结构化特征": "全部多源特征",
        })

    return out


def pad_stock_code(df: pd.DataFrame) -> pd.DataFrame:
    """股票代码补齐 6 位。"""
    out = df.copy()

    if "股票代码" in out.columns:
        out["股票代码"] = (
            out["股票代码"]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
            .str.zfill(6)
        )

    return out


def clean_event_year(df: pd.DataFrame) -> pd.DataFrame:
    """事件年份转成整数显示。"""
    out = df.copy()

    if "事件年份" in out.columns:
        values = pd.to_numeric(out["事件年份"], errors="coerce")
        out["事件年份"] = values.round(0).astype("Int64")

    return out


def round_metrics(df: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    """指标列保留小数。"""
    out = df.copy()

    for col in METRIC_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(decimals)

    return out


def rename_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """将部分指标列名改成论文展示格式。"""
    out = df.copy()
    rename_map = {k: v for k, v in RENAME_COLS_FOR_PAPER.items() if k in out.columns}
    out = out.rename(columns=rename_map)
    return out


def add_sort_keys(df: pd.DataFrame) -> pd.DataFrame:
    """增加排序字段。"""
    out = df.copy()

    if "特征组" in out.columns:
        out["_feature_order"] = out["特征组"].map(FEATURE_ORDER).fillna(999)

    if "测试期" in out.columns:
        out["_period_order"] = out["测试期"].astype(str).map(PERIOD_ORDER).fillna(999)

    return out


def drop_sort_keys(df: pd.DataFrame) -> pd.DataFrame:
    """删除排序辅助字段。"""
    return df.drop(columns=["_feature_order", "_period_order"], errors="ignore")


def sort_general_table(df: pd.DataFrame) -> pd.DataFrame:
    """常规表格排序。"""
    out = add_sort_keys(df)

    sort_cols = []

    if "_feature_order" in out.columns:
        sort_cols.append("_feature_order")

    if "模型" in out.columns:
        sort_cols.append("模型")

    if sort_cols:
        out = out.sort_values(sort_cols)

    return drop_sort_keys(out)


def sort_yearly_table(df: pd.DataFrame) -> pd.DataFrame:
    """年度表按年份优先排序，再按特征组排序。"""
    out = add_sort_keys(df)

    sort_cols = []

    if "_period_order" in out.columns:
        sort_cols.append("_period_order")

    if "_feature_order" in out.columns:
        sort_cols.append("_feature_order")

    if sort_cols:
        out = out.sort_values(sort_cols)

    return drop_sort_keys(out)


def polish_common(df: pd.DataFrame) -> pd.DataFrame:
    """通用润色流程。"""
    out = df.copy()
    out = normalize_feature_names(out)
    out = pad_stock_code(out)
    out = clean_event_year(out)
    out = round_metrics(out)
    return out


def polish_main_table(df: pd.DataFrame) -> pd.DataFrame:
    out = polish_common(df)
    out = sort_general_table(out)
    out = rename_metric_columns(out)
    return out


def polish_ablation_table(df: pd.DataFrame) -> pd.DataFrame:
    out = polish_common(df)
    out = sort_general_table(out)
    out = rename_metric_columns(out)
    return out


def polish_yearly_table(df: pd.DataFrame) -> pd.DataFrame:
    out = polish_common(df)
    out = sort_yearly_table(out)
    out = rename_metric_columns(out)
    return out


def polish_expanding_by_year_table(df: pd.DataFrame) -> pd.DataFrame:
    out = polish_common(df)
    out = sort_yearly_table(out)
    out = rename_metric_columns(out)
    return out


def polish_expanding_pooled_table(df: pd.DataFrame) -> pd.DataFrame:
    out = polish_common(df)
    out = sort_general_table(out)
    out = rename_metric_columns(out)
    return out


def polish_model_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    out = polish_common(df)
    out = sort_general_table(out)
    out = rename_metric_columns(out)

    if "PR-AUC" in out.columns:
        out = out.sort_values("PR-AUC", ascending=False)

    return out


def polish_case_table(df: pd.DataFrame) -> pd.DataFrame:
    out = polish_common(df)

    # 案例表中新闻总数、负面新闻数、风险排名用整数展示
    for col in ["新闻总数", "负面新闻数", "风险排名"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(0).astype("Int64")

    # 让案例按风险排名排序
    if "风险排名" in out.columns:
        out = out.sort_values("风险排名")

    return out


def df_to_markdown(df: pd.DataFrame) -> str:
    """DataFrame 转 Markdown。"""
    if df is None or df.empty:
        return "（无数据）"

    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def write_markdown_report(tables: dict[str, pd.DataFrame]) -> None:
    """写出 Markdown 总表。"""
    lines = []

    lines.append("# 论文实验结果表汇总（润色版）")
    lines.append("")

    table_titles = {
        "main": "表 1 主实验结果",
        "ablation": "表 2 财务状态引导 MD&A 证据消融实验",
        "yearly": "表 3 固定训练集下的分年度稳健性验证",
        "expanding_by_year": "表 4 扩展窗口逐年评估",
        "expanding_pooled": "表 5 扩展窗口合并结果",
        "model_comparison": "表 6 模型对比结果",
        "case": "表 7 典型案例汇总",
    }

    for key in [
        "main",
        "ablation",
        "yearly",
        "expanding_by_year",
        "expanding_pooled",
        "model_comparison",
        "case",
    ]:
        if key not in tables or tables[key] is None or tables[key].empty:
            continue

        lines.append(f"## {table_titles[key]}")
        lines.append("")
        lines.append(df_to_markdown(tables[key]))
        lines.append("")

    OUT_MARKDOWN.write_text("\n".join(lines), encoding="utf-8-sig")


# ============================================================
# 主函数
# ============================================================

def main() -> None:
    raw_tables = {}

    for key, path in INPUT_TABLES.items():
        table = read_optional_table(path)

        if table is None:
            print(f"跳过：未找到 {path}")
            continue

        raw_tables[key] = table

    polished_tables = {}

    if "main" in raw_tables:
        polished_tables["main"] = polish_main_table(raw_tables["main"])

    if "ablation" in raw_tables:
        polished_tables["ablation"] = polish_ablation_table(raw_tables["ablation"])

    if "yearly" in raw_tables:
        polished_tables["yearly"] = polish_yearly_table(raw_tables["yearly"])

    if "expanding_by_year" in raw_tables:
        polished_tables["expanding_by_year"] = polish_expanding_by_year_table(
            raw_tables["expanding_by_year"]
        )

    if "expanding_pooled" in raw_tables:
        polished_tables["expanding_pooled"] = polish_expanding_pooled_table(
            raw_tables["expanding_pooled"]
        )

    if "model_comparison" in raw_tables:
        polished_tables["model_comparison"] = polish_model_comparison_table(
            raw_tables["model_comparison"]
        )

    if "case" in raw_tables:
        polished_tables["case"] = polish_case_table(raw_tables["case"])

    summary_rows = []

    for key, table in polished_tables.items():
        out_path = OUTPUT_TABLES[key]
        save_csv(table, out_path)

        summary_rows.append({
            "表格": key,
            "输出路径": str(out_path),
            "行数": len(table),
            "列数": table.shape[1],
        })

    write_markdown_report(polished_tables)

    summary = pd.DataFrame(summary_rows)
    save_csv(summary, OUT_SUMMARY)

    print("已输出润色版表格：")

    for row in summary_rows:
        print(row["输出路径"])

    print(OUT_MARKDOWN)
    print(OUT_SUMMARY)

    print()
    print("案例表预览：")
    if "case" in polished_tables:
        print(polished_tables["case"])

    print()
    print("扩展窗口合并结果预览：")
    if "expanding_pooled" in polished_tables:
        print(polished_tables["expanding_pooled"])


if __name__ == "__main__":
    main()