from pathlib import Path
import re
import pandas as pd
import numpy as np

from utils import RAW_DIR, PROCESSED_DIR, REPORT_DIR, read_csv_auto, read_text_auto, save_csv, normalize_code_column, parse_year_from_date, safe_divide


def load_mda_csvs():
    rows = []
    mda_dir = RAW_DIR / "MD&A"
    for f in sorted(mda_dir.glob("*/管理层讨论与分析_*.csv")):
        df = read_csv_auto(f)
        df = normalize_code_column(df)
        if "会计年度" in df.columns:
            df["年份"] = pd.to_numeric(df["会计年度"], errors="coerce")
        elif "经营分析时间" in df.columns:
            df["年份"] = df["经营分析时间"].map(parse_year_from_date)
        df["来源CSV"] = str(f.relative_to(RAW_DIR))
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    # if multiple records per code-year, keep the one with latest analysis time, preferably annual date
    if "经营分析时间" in df.columns:
        annual_mask = df["经营分析时间"].astype(str).str.contains("12-31|12/31", regex=True, na=False)
        df["_annual_priority"] = annual_mask.astype(int)
    else:
        df["_annual_priority"] = 0
    df = df.sort_values(["股票代码", "年份", "_annual_priority"], ascending=[True, True, False])
    df = df.drop_duplicates(subset=["股票代码", "年份"], keep="first")
    return df


def load_mda_txt_index():
    rows = []
    text_root = RAW_DIR / "MD&A"
    for f in sorted(text_root.glob("*/文本/*.txt")):
        m = re.search(r"(\d{6})_(\d{4})[-/](\d{2})[-/](\d{2})\.txt$", f.name)
        if not m:
            continue
        code, year, month, day = m.groups()
        is_annual = int(month == "12" and day == "31")
        try:
            text = read_text_auto(f)
        except Exception:
            text = ""
        rows.append({
            "股票代码": code,
            "年份": int(year),
            "经营分析日期": f"{year}-{month}-{day}",
            "是否年度文本": is_annual,
            "MD&A文本路径": str(f.relative_to(RAW_DIR)),
            "MD&A文本字数_txt": len(text),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df["是否年度文本"] == 1].copy()
    return df.drop_duplicates(subset=["股票代码", "年份"], keep="last")


def main():
    df = load_mda_csvs()
    txt = load_mda_txt_index()
    if df.empty and txt.empty:
        raise RuntimeError("没有找到 MD&A 数据。请检查 data/raw/MD&A 目录。")
    if not df.empty:
        # derive features from csv stats
        for c in ["正面词汇数量", "负面词汇数量", "句子数量", "文字数量", "词汇数量"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if "词汇数量" in df.columns:
            if "正面词汇数量" in df.columns:
                df["MD&A正面词占比"] = safe_divide(df["正面词汇数量"], df["词汇数量"])
            if "负面词汇数量" in df.columns:
                df["MD&A负面词占比"] = safe_divide(df["负面词汇数量"], df["词汇数量"])
        if "正面词汇数量" in df.columns and "负面词汇数量" in df.columns:
            denom = df["正面词汇数量"] + df["负面词汇数量"]
            df["MD&A语气"] = safe_divide(df["正面词汇数量"] - df["负面词汇数量"], denom)
        if "文字数量" in df.columns and "句子数量" in df.columns:
            df["MD&A平均句长"] = safe_divide(df["文字数量"], df["句子数量"])
    else:
        df = txt[["股票代码", "年份"]].copy()

    out = df.merge(txt, on=["股票代码", "年份"], how="left") if not txt.empty else df
    out["mda_missing"] = out["股票代码"].isna().astype(int)
    save_csv(out, PROCESSED_DIR / "mda_features.csv")
    save_csv(txt, PROCESSED_DIR / "mda_text_index.csv")
    print("已输出:", PROCESSED_DIR / "mda_features.csv")
    print("MD&A样本数:", len(out), "有年度txt:", out.get("MD&A文本路径", pd.Series(dtype=str)).notna().sum())


if __name__ == "__main__":
    main()
