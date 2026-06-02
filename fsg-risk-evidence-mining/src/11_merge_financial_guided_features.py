"""
合并财务状态引导的 MD&A Top-k 证据特征，并生成合并报告。

输入：
1. data/processed/firm_year_dataset_v2.csv
2. data/processed/mda_financial_guided_evidence_features.csv

输出：
1. data/processed/firm_year_dataset_v3.csv
2. outputs/reports/firm_year_dataset_v3_merge_report.csv
3. outputs/reports/firm_year_dataset_v3_feature_report.csv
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


BASE_PATH = PROCESSED_DIR / "firm_year_dataset_v2.csv"
FG_MDA_PATH = PROCESSED_DIR / "mda_financial_guided_evidence_features.csv"

OUT_DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v3.csv"
OUT_MERGE_REPORT_PATH = REPORT_DIR / "firm_year_dataset_v3_merge_report.csv"
OUT_FEATURE_REPORT_PATH = REPORT_DIR / "firm_year_dataset_v3_feature_report.csv"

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

    collapsed = df.groupby(key_cols, as_index=False).agg(agg_dict)
    return collapsed


def get_fg_feature_cols(fg: pd.DataFrame) -> list[str]:
    """识别财务引导 MD&A 证据特征列。"""
    return [
        col for col in fg.columns
        if col not in KEY_COLS
    ]


def build_feature_report(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """生成新增特征字段报告。"""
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
        raise RuntimeError(f"没有找到 {BASE_PATH}，请先生成 firm_year_dataset_v2.csv")

    if not FG_MDA_PATH.exists():
        raise RuntimeError(
            f"没有找到 {FG_MDA_PATH}，请先运行 10_build_financial_guided_mda_features.py"
        )

    # =========================================================
    # 1. 读取数据
    # =========================================================
    base = read_csv_auto(BASE_PATH)
    fg = read_csv_auto(FG_MDA_PATH)

    base = prepare_key(base)
    fg = prepare_key(fg)

    base_rows_before = len(base)
    fg_rows_before = len(fg)

    base_dup_count = int(base.duplicated(KEY_COLS).sum())
    fg_dup_count = int(fg.duplicated(KEY_COLS).sum())

    # 如果有重复键，先聚合
    base = collapse_duplicate_keys(base, KEY_COLS)
    fg = collapse_duplicate_keys(fg, KEY_COLS)

    base_key_count = base[KEY_COLS].drop_duplicates().shape[0]
    fg_key_count = fg[KEY_COLS].drop_duplicates().shape[0]

    fg_feature_cols = get_fg_feature_cols(fg)

    print("V2 主数据:", base.shape)
    print("财务引导 MD&A 特征:", fg.shape)
    print("新增特征数:", len(fg_feature_cols))

    # =========================================================
    # 2. 计算匹配情况
    # =========================================================
    base_keys = base[KEY_COLS].drop_duplicates()
    fg_keys = fg[KEY_COLS].drop_duplicates()

    matched_keys = base_keys.merge(
        fg_keys.assign(_fg_key_exists=1),
        on=KEY_COLS,
        how="left",
    )

    matched_key_count = int(matched_keys["_fg_key_exists"].fillna(0).sum())
    unmatched_key_count = int(len(matched_keys) - matched_key_count)

    # =========================================================
    # 3. 合并
    # =========================================================
    merged = base.merge(
        fg,
        on=KEY_COLS,
        how="left",
        suffixes=("", "_fg_mda"),
    )

    # 标记是否匹配到财务引导 MD&A 特征表
    merged["_fg_mda_key_matched"] = 0

    if fg_feature_cols:
        # 如果任意一个新增特征非空，说明匹配到了
        matched_mask = merged[fg_feature_cols].notna().any(axis=1)
        merged.loc[matched_mask, "_fg_mda_key_matched"] = 1

        # 新增特征缺失填 0
        for col in fg_feature_cols:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0)

    # 标记是否无 Top-k 证据段落
    top10_count_col = "fg_mda_top10_段落数"

    if top10_count_col in merged.columns:
        merged["fg_mda_no_top_paragraph"] = (
            pd.to_numeric(merged[top10_count_col], errors="coerce").fillna(0) <= 0
        ).astype(int)
    else:
        merged["fg_mda_no_top_paragraph"] = (
            merged["_fg_mda_key_matched"] == 0
        ).astype(int)

    # 再保险：年份范围
    merged = merged[merged["年份"].between(2010, 2023)].copy()

    # =========================================================
    # 4. 输出 V3 数据
    # =========================================================
    save_csv(merged, OUT_DATASET_PATH)

    # =========================================================
    # 5. 生成合并报告
    # =========================================================
    if TARGET_COL in merged.columns:
        positive_count = int((merged[TARGET_COL] == 1).sum())
        negative_count = int((merged[TARGET_COL] == 0).sum())
        positive_rate = float(merged[TARGET_COL].mean())
    else:
        positive_count = np.nan
        negative_count = np.nan
        positive_rate = np.nan

    if "fg_mda_no_top_paragraph" in merged.columns:
        no_top_count = int(merged["fg_mda_no_top_paragraph"].sum())
        no_top_rate = float(merged["fg_mda_no_top_paragraph"].mean())
    else:
        no_top_count = np.nan
        no_top_rate = np.nan

    merge_report = pd.DataFrame({
        "项目": [
            "V2原始行数",
            "V2去重后行数",
            "V2字段数",
            "V2企业-年份键数量",
            "财务引导MD&A特征原始行数",
            "财务引导MD&A特征去重后行数",
            "财务引导MD&A特征字段数",
            "新增财务引导MD&A特征数",
            "V2重复键数量",
            "财务引导MD&A特征重复键数量",
            "匹配到财务引导MD&A特征的企业-年份数",
            "未匹配到财务引导MD&A特征的企业-年份数",
            "匹配率",
            "V3输出行数",
            "V3输出字段数",
            "V3公司数量",
            "V3最小年份",
            "V3最大年份",
            "正样本数",
            "负样本数",
            "正样本比例",
            "无Top-k证据段落样本数",
            "无Top-k证据段落比例",
        ],
        "数值": [
            base_rows_before,
            len(base),
            base.shape[1],
            base_key_count,
            fg_rows_before,
            len(fg),
            fg.shape[1],
            len(fg_feature_cols),
            base_dup_count,
            fg_dup_count,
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
            no_top_count,
            no_top_rate,
        ],
    })

    save_csv(merge_report, OUT_MERGE_REPORT_PATH)

    # =========================================================
    # 6. 生成新增特征字段报告
    # =========================================================
    feature_report = build_feature_report(merged, fg_feature_cols)
    save_csv(feature_report, OUT_FEATURE_REPORT_PATH)

    # =========================================================
    # 7. 控制台输出
    # =========================================================
    print()
    print("已输出:", OUT_DATASET_PATH)
    print("已输出:", OUT_MERGE_REPORT_PATH)
    print("已输出:", OUT_FEATURE_REPORT_PATH)

    print()
    print("合并报告:")
    print(merge_report)

    print()
    print("V3 标签分布:")
    if TARGET_COL in merged.columns:
        print(merged[TARGET_COL].value_counts())
        print("正样本比例:", round(positive_rate, 4))

    print()
    print("无 Top-k 证据段落样本数:", no_top_count)
    print("无 Top-k 证据段落比例:", round(no_top_rate, 4))


if __name__ == "__main__":
    main()