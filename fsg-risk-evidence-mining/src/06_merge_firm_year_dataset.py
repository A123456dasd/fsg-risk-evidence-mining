import pandas as pd
import numpy as np

from utils import (
    RAW_DIR,
    PROCESSED_DIR,
    REPORT_DIR,
    read_csv_auto,
    save_csv,
    normalize_code_column,
)


def safe_divide(a, b):
    """安全除法，避免除以 0。"""
    return np.where((b != 0) & (~pd.isna(b)), a / b, 0)


def ensure_year_int(df, year_col="年份"):
    """统一年份为 int。"""
    df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
    df = df.dropna(subset=[year_col]).copy()
    df[year_col] = df[year_col].astype(int)
    return df


def prepare_key(df, year_col="年份"):
    """统一 股票代码 + 年份 键。"""
    df = normalize_code_column(df)
    df = ensure_year_int(df, year_col=year_col)
    return df


def collapse_duplicate_keys(df, key_cols=["股票代码", "年份"]):
    """
    如果同一 股票代码-年份 出现重复记录：
    数值字段取均值，非数值字段取第一条。
    """
    if not df.duplicated(key_cols).any():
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


def convert_possible_numeric_columns(df, exclude_cols=None):
    """
    尝试把可能的数值列转成数值。
    为兼容新版 pandas，不使用 errors='ignore'。
    """
    if exclude_cols is None:
        exclude_cols = []

    for col in df.columns:
        if col in exclude_cols:
            continue

        converted = pd.to_numeric(df[col], errors="coerce")

        # 如果转换后存在有效数值，就认为该列可以作为数值列
        if converted.notna().sum() > 0:
            df[col] = converted

    return df


def build_annual_report_tone_features():
    """读取并处理 annual_report_tone.csv。"""
    path = RAW_DIR / "annual_report_tone.csv"
    tone = read_csv_auto(path)

    tone = normalize_code_column(tone)

    if "会计年度" in tone.columns:
        tone["年份"] = pd.to_numeric(tone["会计年度"], errors="coerce")
    elif "年份" in tone.columns:
        tone["年份"] = pd.to_numeric(tone["年份"], errors="coerce")
    else:
        raise ValueError("annual_report_tone.csv 中没有找到“会计年度”或“年份”字段。")

    tone = tone.dropna(subset=["股票代码", "年份"]).copy()
    tone["年份"] = tone["年份"].astype(int)

    # 数值字段转数值
    tone = convert_possible_numeric_columns(
        tone,
        exclude_cols=["股票代码", "股票简称", "公司简称"]
    )

    # 构造年报语气衍生特征
    if "年报词汇数" in tone.columns:
        word_col = "年报词汇数"

        if "LM词典积极词汇数" in tone.columns:
            tone["LM积极词占比"] = safe_divide(
                pd.to_numeric(tone["LM词典积极词汇数"], errors="coerce"),
                pd.to_numeric(tone[word_col], errors="coerce"),
            )

        if "LM词典消极词汇数" in tone.columns:
            tone["LM消极词占比"] = safe_divide(
                pd.to_numeric(tone["LM词典消极词汇数"], errors="coerce"),
                pd.to_numeric(tone[word_col], errors="coerce"),
            )

        if "台大词典积极词汇数" in tone.columns:
            tone["台大积极词占比"] = safe_divide(
                pd.to_numeric(tone["台大词典积极词汇数"], errors="coerce"),
                pd.to_numeric(tone[word_col], errors="coerce"),
            )

        if "台大词典消极词汇数" in tone.columns:
            tone["台大消极词占比"] = safe_divide(
                pd.to_numeric(tone["台大词典消极词汇数"], errors="coerce"),
                pd.to_numeric(tone[word_col], errors="coerce"),
            )

    if "年报字数" in tone.columns and "年报句子数" in tone.columns:
        tone["年报平均句长"] = safe_divide(
            pd.to_numeric(tone["年报字数"], errors="coerce"),
            pd.to_numeric(tone["年报句子数"], errors="coerce"),
        )

    tone = collapse_duplicate_keys(tone, ["股票代码", "年份"])

    save_csv(tone, PROCESSED_DIR / "annual_report_tone_features.csv")
    return tone


def fill_missing_modality_features(df, original_cols, missing_flag_col):
    """
    对某一模态合并后缺失的样本：
    1. 设置 missing flag；
    2. 数值字段填 0；
    3. 文本/路径字段填空字符串。
    """
    if missing_flag_col not in df.columns:
        df[missing_flag_col] = 0

    cols_to_check = [
        c for c in original_cols
        if c in df.columns and c not in ["股票代码", "年份"]
    ]

    if cols_to_check:
        missing_mask = df[cols_to_check].isna().all(axis=1)
        df.loc[missing_mask, missing_flag_col] = 1

    for col in cols_to_check:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(0)
        else:
            df[col] = df[col].fillna("")

    return df


def main():
    # =========================================================
    # 1. 读取财务面板
    # =========================================================
    financial_path = PROCESSED_DIR / "financial_panel.csv"
    df = read_csv_auto(financial_path)
    df = prepare_key(df, "年份")
    df = collapse_duplicate_keys(df, ["股票代码", "年份"])

    print("财务面板:", df.shape)

    # =========================================================
    # 2. 合并标签
    # =========================================================
    labels = read_csv_auto(PROCESSED_DIR / "labels_next_year.csv")
    labels = prepare_key(labels, "年份")
    labels = collapse_duplicate_keys(labels, ["股票代码", "年份"])

    df = df.merge(labels, on=["股票代码", "年份"], how="left")
    df["risk_label_next_year"] = df["risk_label_next_year"].fillna(0).astype(int)

    print("合并标签后:", df.shape)

    # =========================================================
    # 3. 合并年报语气特征
    # =========================================================
    tone = build_annual_report_tone_features()
    tone = prepare_key(tone, "年份")
    tone = collapse_duplicate_keys(tone, ["股票代码", "年份"])

    tone_cols = [c for c in tone.columns if c not in ["股票代码", "年份"]]

    df = df.merge(
        tone,
        on=["股票代码", "年份"],
        how="left",
        suffixes=("", "_年报语气")
    )

    df = fill_missing_modality_features(
        df,
        original_cols=tone_cols,
        missing_flag_col="annual_tone_missing"
    )

    print("合并年报语气后:", df.shape)

    # =========================================================
    # 4. 合并 MD&A 特征
    # =========================================================
    mda = read_csv_auto(PROCESSED_DIR / "mda_features.csv")
    mda = prepare_key(mda, "年份")
    mda = collapse_duplicate_keys(mda, ["股票代码", "年份"])

    mda_cols = [c for c in mda.columns if c not in ["股票代码", "年份"]]

    df = df.merge(
        mda,
        on=["股票代码", "年份"],
        how="left",
        suffixes=("", "_mda")
    )

    df = fill_missing_modality_features(
        df,
        original_cols=mda_cols,
        missing_flag_col="mda_missing"
    )

    print("合并 MD&A 后:", df.shape)

    # =========================================================
    # 5. 合并新闻舆情特征
    # =========================================================
    news = read_csv_auto(PROCESSED_DIR / "news_features.csv")
    news = prepare_key(news, "年份")
    news = collapse_duplicate_keys(news, ["股票代码", "年份"])

    news_cols = [c for c in news.columns if c not in ["股票代码", "年份"]]

    df = df.merge(
        news,
        on=["股票代码", "年份"],
        how="left",
        suffixes=("", "_news")
    )

    # 新闻比较特殊：没有新闻不代表坏数据，而是 no_news = 1
    news_feature_cols = [c for c in news_cols if c in df.columns]

    if news_feature_cols:
        no_news_mask = df[news_feature_cols].isna().all(axis=1)
    else:
        no_news_mask = pd.Series(False, index=df.index)

    for col in news_feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(0)
        else:
            df[col] = df[col].fillna("")

    if "no_news" in df.columns:
        df["no_news"] = df["no_news"].fillna(0)
        df.loc[no_news_mask, "no_news"] = 1
        df["no_news"] = df["no_news"].astype(int)
    else:
        df["no_news"] = 0
        df.loc[no_news_mask, "no_news"] = 1
        df["no_news"] = df["no_news"].astype(int)

    print("合并新闻后:", df.shape)

    # =========================================================
    # 6. 限定主实验年份：2010–2023
    # =========================================================
    df = df[df["年份"].between(2010, 2023)].copy()

    # 再保险：按 股票代码 + 年份 去重
    df = collapse_duplicate_keys(df, ["股票代码", "年份"])

    # =========================================================
    # 7. 输出最终企业-年份数据集
    # =========================================================
    out_path = PROCESSED_DIR / "firm_year_dataset.csv"
    save_csv(df, out_path)

    summary = pd.DataFrame({
        "项目": [
            "样本行数",
            "字段数",
            "公司数量",
            "最小年份",
            "最大年份",
            "正样本数",
            "负样本数",
            "正样本比例",
            "annual_tone_missing数量",
            "mda_missing数量",
            "no_news数量",
        ],
        "数值": [
            len(df),
            df.shape[1],
            df["股票代码"].nunique(),
            df["年份"].min(),
            df["年份"].max(),
            int((df["risk_label_next_year"] == 1).sum()),
            int((df["risk_label_next_year"] == 0).sum()),
            float(df["risk_label_next_year"].mean()),
            int(df["annual_tone_missing"].sum()) if "annual_tone_missing" in df.columns else None,
            int(df["mda_missing"].sum()) if "mda_missing" in df.columns else None,
            int(df["no_news"].sum()) if "no_news" in df.columns else None,
        ]
    })

    save_csv(summary, REPORT_DIR / "firm_year_dataset_summary.csv")

    print()
    print("已输出:", out_path)
    print("已输出:", REPORT_DIR / "firm_year_dataset_summary.csv")
    print()
    print("标签分布:")
    print(df["risk_label_next_year"].value_counts(dropna=False))
    print()
    print("正样本比例:", round(df["risk_label_next_year"].mean(), 4))


if __name__ == "__main__":
    main()