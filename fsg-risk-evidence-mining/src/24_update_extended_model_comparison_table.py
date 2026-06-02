"""
更新论文表格中的模型对比结果。

目的：
将原来的 paper_table_model_comparison_polished.csv
替换为包含 CatBoost 和 XGBoost 的扩展模型对比表，
并同步更新 paper_tables_for_paper_polished.md 中的“表 6 模型对比结果”。

输入：
1. outputs/reports/paper_table_model_comparison_extended.csv
2. outputs/reports/paper_tables_for_paper_polished.md

输出：
1. outputs/reports/paper_table_model_comparison_polished.csv
2. outputs/reports/paper_table_model_comparison_final.csv
3. outputs/reports/paper_tables_for_paper_final.md
"""

import re
import shutil
import warnings
from pathlib import Path

import pandas as pd

from utils import REPORT_DIR, read_csv_auto, save_csv

warnings.filterwarnings("ignore")


EXTENDED_MODEL_TABLE_PATH = REPORT_DIR / "paper_table_model_comparison_extended.csv"
OLD_POLISHED_MODEL_TABLE_PATH = REPORT_DIR / "paper_table_model_comparison_polished.csv"
FINAL_MODEL_TABLE_PATH = REPORT_DIR / "paper_table_model_comparison_final.csv"

OLD_MARKDOWN_PATH = REPORT_DIR / "paper_tables_for_paper_polished.md"
FINAL_MARKDOWN_PATH = REPORT_DIR / "paper_tables_for_paper_final.md"

BACKUP_MODEL_TABLE_PATH = REPORT_DIR / "paper_table_model_comparison_polished_backup.csv"
BACKUP_MARKDOWN_PATH = REPORT_DIR / "paper_tables_for_paper_polished_backup.md"


MODEL_ORDER = {
    "HistGradientBoosting": 1,
    "CatBoost": 2,
    "RandomForest": 3,
    "XGBoost": 4,
    "LightGBM": 5,
    "LogisticRegression": 6,
}


def normalize_table(df: pd.DataFrame) -> pd.DataFrame:
    """统一扩展模型对比表格式。"""
    out = df.copy()

    # 统一特征组名称
    if "特征组" in out.columns:
        out["特征组"] = out["特征组"].replace({
            "全部结构化特征": "全部多源特征",
        })

    # 统一指标列名
    rename_map = {
        "PR_AUC": "PR-AUC",
        "Top5%Recall": "Top5% Recall",
        "Top10%Recall": "Top10% Recall",
    }

    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})

    # 指标保留 4 位小数
    metric_cols = [
        "AUC",
        "PR-AUC",
        "Top5% Recall",
        "Top10% Recall",
    ]

    for col in metric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(4)

    # 特征数转整数
    if "特征数" in out.columns:
        out["特征数"] = pd.to_numeric(out["特征数"], errors="coerce").astype("Int64")

    # 排序
    if "模型" in out.columns:
        out["_model_order"] = out["模型"].map(MODEL_ORDER).fillna(999)
        out = out.sort_values(["_model_order"])
        out = out.drop(columns=["_model_order"], errors="ignore")

    # 保留论文展示列
    keep_cols = [
        "特征组",
        "模型",
        "特征数",
        "AUC",
        "PR-AUC",
        "Top5% Recall",
        "Top10% Recall",
    ]

    keep_cols = [col for col in keep_cols if col in out.columns]
    out = out[keep_cols].copy()

    return out


def df_to_markdown(df: pd.DataFrame) -> str:
    """DataFrame 转 Markdown 表格。"""
    if df.empty:
        return "（无数据）"

    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def replace_model_table_in_markdown(markdown_text: str, model_table_md: str) -> str:
    """
    替换 Markdown 中的“表 6 模型对比结果”。

    替换范围：
    从 ## 表 6 模型对比结果
    到下一个 ## 表 7 典型案例汇总 之前。
    """
    section_title = "## 表 6 模型对比结果"
    next_title = "## 表 7 典型案例汇总"

    if section_title not in markdown_text:
        raise RuntimeError("没有在 Markdown 中找到“## 表 6 模型对比结果”。")

    if next_title not in markdown_text:
        raise RuntimeError("没有在 Markdown 中找到“## 表 7 典型案例汇总”。")

    pattern = re.compile(
        rf"{re.escape(section_title)}\n\n.*?\n\n(?={re.escape(next_title)})",
        flags=re.S,
    )

    replacement = f"{section_title}\n\n{model_table_md}\n\n"

    updated = pattern.sub(replacement, markdown_text)

    return updated


def main() -> None:
    if not EXTENDED_MODEL_TABLE_PATH.exists():
        raise RuntimeError(
            f"没有找到 {EXTENDED_MODEL_TABLE_PATH}，请先运行 src/23_train_extended_model_baselines.py"
        )

    if not OLD_MARKDOWN_PATH.exists():
        raise RuntimeError(
            f"没有找到 {OLD_MARKDOWN_PATH}，请先运行 src/18_polish_paper_tables.py"
        )

    # 备份旧文件
    if OLD_POLISHED_MODEL_TABLE_PATH.exists():
        shutil.copy2(OLD_POLISHED_MODEL_TABLE_PATH, BACKUP_MODEL_TABLE_PATH)

    if OLD_MARKDOWN_PATH.exists():
        shutil.copy2(OLD_MARKDOWN_PATH, BACKUP_MARKDOWN_PATH)

    # 读取并整理扩展模型对比表
    extended = read_csv_auto(EXTENDED_MODEL_TABLE_PATH)
    final_model_table = normalize_table(extended)

    # 输出最终模型表
    save_csv(final_model_table, OLD_POLISHED_MODEL_TABLE_PATH)
    save_csv(final_model_table, FINAL_MODEL_TABLE_PATH)

    # 更新 Markdown 中的表 6
    old_markdown = OLD_MARKDOWN_PATH.read_text(encoding="utf-8-sig")
    model_table_md = df_to_markdown(final_model_table)
    final_markdown = replace_model_table_in_markdown(old_markdown, model_table_md)

    FINAL_MARKDOWN_PATH.write_text(final_markdown, encoding="utf-8-sig")

    print("已更新模型对比表：")
    print(OLD_POLISHED_MODEL_TABLE_PATH)
    print(FINAL_MODEL_TABLE_PATH)

    print()
    print("已输出更新后的论文表格 Markdown：")
    print(FINAL_MARKDOWN_PATH)

    print()
    print("已备份旧文件：")
    print(BACKUP_MODEL_TABLE_PATH)
    print(BACKUP_MARKDOWN_PATH)

    print()
    print("新的表 6 模型对比结果：")
    print(final_model_table)


if __name__ == "__main__":
    main()