"""
合并非财务引导 MD&A Top-k 对照特征。

目的：
将 risk-word-only Top-k 和 random Top-k 两类非财务引导 MD&A 特征
合并到 firm_year_dataset_v3.csv 中，形成用于 Top-k 策略对照实验的数据集。

输入：
1. data/processed/firm_year_dataset_v3.csv
2. data/processed/non_guided_mda_evidence_features.csv

输出：
1. data/processed/firm_year_dataset_v4_mda_topk_comparison.csv
2. outputs/reports/firm_year_dataset_v4_mda_topk_merge_report.csv
3. outputs/reports/non_guided_mda_feature_report.csv
"""

import warnings

import numpy as np
import pandas as pd

from utils import (
    PROCESSED_DIR,
    REPORT_DIR,
    read_csv_auto,
    save_csv,
    normalize_code_column,
)

warnings.filterwarnings("ignore")


BASE_PATH = PROCESSED_DIR / "firm_year_dataset_v3.csv"
NON_GUIDED_PATH = PROCESSED_DIR / "non_guided_mda_evidence_features.csv"

OUT_DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v4_mda_topk_comparison.csv"
OUT_MERGE_REPORT_PATH = REPORT_DIR / "firm_year_dataset_v4_mda_topk_merge_report.csv"
OUT_FEATURE_REPORT_PATH = REPORT_DIR / "non_guided_mda_feature_report.csv"

KEY_COLS = ["股票代码", "年份"]
TARGET_COL = "risk_label_next_year"


def prepare_key(df: pd.DataFrame) -> pd.DataFrame:
    """统一 股票代码 + 年份。"""
    df = normalize_code_column(df)

    if "年份" not in df.columns:
        raise ValueError("数据中没有找到“年份”字段。")

    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df = df.dropna(subset=["股票代码", "年份"]).copy()
    df["年份"] = df["年份"].astype(int)

    return df


def collapse_duplicate_keys(df: pd.DataFrame, key_cols: list[str]) -> pd.DataFrame:
    """
    如果同一 股票代码 + 年份 出现重复：
    数值字段取均值，非数值字段取第一条。
    """
    duplicate_count = df.duplicated(key_cols).sum()

    if duplicate_count == 0:
        return df

    agg_dict = {}

    for col in df.columns:
        if col in key_cols:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            agg_dict[col] = "mean"
        else:
            agg_dict[col] = "first"

    return df.groupby(key_cols, as_index=False).agg(agg_dict)


def get_non_guided_feature_cols(df: pd.DataFrame) -> list[str]:
    """识别非财务引导 MD&A 对照特征列。"""
    return [
        col for col in df.columns
        if col not in KEY_COLS
    ]


def build_feature_report(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """生成新增非财务引导特征字段报告。"""
    rows = []

    for col in feature_cols:
        s = pd.to_numeric(df[col], errors="coerce")

        rows.append({
            "字段名": col,
            "缺失率": float(s.isna().mean()),
            "非零样本数": int((s.fillna(0) != 0).sum()),
            "非零样本比例": float((s.fillna(0) != 0).mean()),
            "均值": float(s.mean()) if s.notna().sum() > 0 else np.nan,
            "标准差": float(s.std()) if s.notna().sum() > 0 else np.nan,
            "最小值": float(s.min()) if s.notna().sum() > 0 else np.nan,
            "中位数": float(s.median()) if s.notna().sum() > 0 else np.nan,
            "最大值": float(s.max()) if s.notna().sum() > 0 else np.nan,
        })

    return pd.DataFrame(rows)


def main() -> None:
    if not BASE_PATH.exists():
        raise RuntimeError(f"没有找到 {BASE_PATH}，请先生成 firm_year_dataset_v3.csv")

    if not NON_GUIDED_PATH.exists():
        raise RuntimeError(
            f"没有找到 {NON_GUIDED_PATH}，请先运行 19_build_non_guided_mda_features.py"
        )

    # =========================================================
    # 1. 读取数据
    # =========================================================
    base = read_csv_auto(BASE_PATH)
    non_guided = read_csv_auto(NON_GUIDED_PATH)

    base = prepare_key(base)
    non_guided = prepare_key(non_guided)

    base_rows_before = len(base)
    non_guided_rows_before = len(non_guided)

    base_dup_count = int(base.duplicated(KEY_COLS).sum())
    non_guided_dup_count = int(non_guided.duplicated(KEY_COLS).sum())

    base = collapse_duplicate_keys(base, KEY_COLS)
    non_guided = collapse_duplicate_keys(non_guided, KEY_COLS)

    base_key_count = base[KEY_COLS].drop_duplicates().shape[0]
    non_guided_key_count = non_guided[KEY_COLS].drop_duplicates().shape[0]

    non_guided_feature_cols = get_non_guided_feature_cols(non_guided)

    risk_feature_cols = [
        col for col in non_guided_feature_cols
        if col.startswith("ng_risk_mda_")
    ]

    random_feature_cols = [
        col for col in non_guided_feature_cols
        if col.startswith("ng_random_mda_")
    ]

    print("V3 主数据:", base.shape)
    print("非财务引导 MD&A 特征:", non_guided.shape)
    print("新增非财务引导特征数:", len(non_guided_feature_cols))
    print("risk-word-only 特征数:", len(risk_feature_cols))
    print("random 特征数:", len(random_feature_cols))

    # =========================================================
    # 2. 匹配情况
    # =========================================================
    base_keys = base[KEY_COLS].drop_duplicates()
    non_guided_keys = non_guided[KEY_COLS].drop_duplicates()

    matched_keys = base_keys.merge(
        non_guided_keys.assign(_non_guided_key_exists=1),
        on=KEY_COLS,
        how="left",
    )

    matched_key_count = int(matched_keys["_non_guided_key_exists"].fillna(0).sum())
    unmatched_key_count = int(len(matched_keys) - matched_key_count)

    # =========================================================
    # 3. 合并
    # =========================================================
    merged = base.merge(
        non_guided,
        on=KEY_COLS,
        how="left",
        suffixes=("", "_non_guided"),
    )

    merged["_non_guided_mda_key_matched"] = 0

    if non_guided_feature_cols:
        matched_mask = merged[non_guided_feature_cols].notna().any(axis=1)
        merged.loc[matched_mask, "_non_guided_mda_key_matched"] = 1

        for col in non_guided_feature_cols:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0)

    # 标记是否没有 risk-word-only / random Top-k 段落
    risk_count_col = "ng_risk_mda_top10_段落数"
    random_count_col = "ng_random_mda_top10_段落数"

    if risk_count_col in merged.columns:
        merged["ng_risk_mda_no_top_paragraph"] = (
            pd.to_numeric(merged[risk_count_col], errors="coerce").fillna(0) <= 0
        ).astype(int)
    else:
        merged["ng_risk_mda_no_top_paragraph"] = (
            merged["_non_guided_mda_key_matched"] == 0
        ).astype(int)

    if random_count_col in merged.columns:
        merged["ng_random_mda_no_top_paragraph"] = (
            pd.to_numeric(merged[random_count_col], errors="coerce").fillna(0) <= 0
        ).astype(int)
    else:
        merged["ng_random_mda_no_top_paragraph"] = (
            merged["_non_guided_mda_key_matched"] == 0
        ).astype(int)

    merged = merged[merged["年份"].between(2010, 2023)].copy()

    # =========================================================
    # 4. 输出 V4 数据
    # =========================================================
    save_csv(merged, OUT_DATASET_PATH)

    # =========================================================
    # 5. 合并报告
    # =========================================================
    if TARGET_COL in merged.columns:
        positive_count = int((merged[TARGET_COL] == 1).sum())
        negative_count = int((merged[TARGET_COL] == 0).sum())
        positive_rate = float(merged[TARGET_COL].mean())
    else:
        positive_count = np.nan
        negative_count = np.nan
        positive_rate = np.nan

    risk_no_top_count = int(merged["ng_risk_mda_no_top_paragraph"].sum())
    risk_no_top_rate = float(merged["ng_risk_mda_no_top_paragraph"].mean())

    random_no_top_count = int(merged["ng_random_mda_no_top_paragraph"].sum())
    random_no_top_rate = float(merged["ng_random_mda_no_top_paragraph"].mean())

    merge_report = pd.DataFrame({
        "项目": [
            "V3原始行数",
            "V3去重后行数",
            "V3字段数",
            "V3企业-年份键数量",
            "非财务引导MD&A特征原始行数",
            "非财务引导MD&A特征去重后行数",
            "非财务引导MD&A特征字段数",
            "新增非财务引导MD&A特征数",
            "risk-word-only特征数",
            "random特征数",
            "V3重复键数量",
            "非财务引导MD&A特征重复键数量",
            "匹配到非财务引导MD&A特征的企业-年份数",
            "未匹配到非财务引导MD&A特征的企业-年份数",
            "匹配率",
            "V4输出行数",
            "V4输出字段数",
            "V4公司数量",
            "V4最小年份",
            "V4最大年份",
            "正样本数",
            "负样本数",
            "正样本比例",
            "risk-word-only无Top-k段落样本数",
            "risk-word-only无Top-k段落比例",
            "random无Top-k段落样本数",
            "random无Top-k段落比例",
        ],
        "数值": [
            base_rows_before,
            len(base),
            base.shape[1],
            base_key_count,
            non_guided_rows_before,
            len(non_guided),
            non_guided.shape[1],
            len(non_guided_feature_cols),
            len(risk_feature_cols),
            len(random_feature_cols),
            base_dup_count,
            non_guided_dup_count,
            matched_key_count,
            unmatched_key_count,
            matched_key_count / base_key_count if base_key_count > 0 else np.nan,
            len(merged),
            merged.shape[1],
            merged["股票代码"].nunique(),
            merged["年份"].min(),
            merged["年份"].max(),
            positive_count,
            negative_count,
            positive_rate,
            risk_no_top_count,
            risk_no_top_rate,
            random_no_top_count,
            random_no_top_rate,
        ],
    })

    save_csv(merge_report, OUT_MERGE_REPORT_PATH)

    # =========================================================
    # 6. 新增特征字段报告
    # =========================================================
    feature_report = build_feature_report(merged, non_guided_feature_cols)
    save_csv(feature_report, OUT_FEATURE_REPORT_PATH)

    # =========================================================
    # 7. 控制台输出
    # =========================================================
    print()
    print("已输出:")
    print(OUT_DATASET_PATH)
    print(OUT_MERGE_REPORT_PATH)
    print(OUT_FEATURE_REPORT_PATH)

    print()
    print("合并报告:")
    print(merge_report)

    print()
    print("V4 标签分布:")
    if TARGET_COL in merged.columns:
        print(merged[TARGET_COL].value_counts())
        print("正样本比例:", round(positive_rate, 4))

    print()
    print("risk-word-only 无 Top-k 段落样本数:", risk_no_top_count)
    print("risk-word-only 无 Top-k 段落比例:", round(risk_no_top_rate, 4))
    print("random 无 Top-k 段落样本数:", random_no_top_count)
    print("random 无 Top-k 段落比例:", round(random_no_top_rate, 4))


if __name__ == "__main__":
    main()