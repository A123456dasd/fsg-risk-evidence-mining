import pandas as pd

from utils import (
    RAW_DIR, PROCESSED_DIR, REPORT_DIR, read_csv_auto, save_csv,
    normalize_code_column, add_year_from_date, is_year_end, mark_financial_industry,
    drop_duplicate_columns
)


def prepare_firm_basic():
    df = read_csv_auto(RAW_DIR / "firm_basic_info.csv")
    df = normalize_code_column(df)
    if "统计截止日期" in df.columns:
        df = add_year_from_date(df, "统计截止日期")
        df = df[df["统计截止日期"].map(is_year_end)]
    keep = [c for c in ["股票代码", "股票简称", "中文全称", "年份", "统计截止日期", "行业代码", "行业名称", "行业代码C", "行业名称C", "行业代码D", "行业名称D", "首次上市日期", "上市状态", "所属省份", "所属城市", "注册资本", "注册资本（元）", "主营业务"] if c in df.columns]
    df = df[keep].drop_duplicates(subset=["股票代码", "年份"], keep="last")
    df["是否金融行业"] = mark_financial_industry(df).astype(int)
    return df


def prepare_financial(path, name):
    df = read_csv_auto(path)
    df = normalize_code_column(df)
    if "统计截止日期" not in df.columns:
        raise ValueError(f"{name} 缺少 统计截止日期 字段")
    df = df[df["统计截止日期"].map(is_year_end)].copy()
    df = add_year_from_date(df, "统计截止日期")
    df = df.drop_duplicates(subset=["股票代码", "年份"], keep="last")
    # 删除容易重复的公司字段，行业信息用 firm_basic 为准
    drop_cols = [c for c in ["股票简称", "证券简称", "行业代码", "行业名称"] if c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")
    return df


def main():
    firm = prepare_firm_basic()
    ind = prepare_financial(RAW_DIR / "annual_financial_indicators.csv", "annual_financial_indicators")
    stmt = prepare_financial(RAW_DIR / "annual_financial_statements.csv", "annual_financial_statements")

    panel = firm.merge(ind, on=["股票代码", "年份"], how="left", suffixes=("", "_指标"))
    panel = panel.merge(stmt, on=["股票代码", "年份"], how="left", suffixes=("", "_报表"))
    panel = drop_duplicate_columns(panel)

    save_csv(panel, PROCESSED_DIR / "financial_panel_all_industries.csv")

    nonfin = panel[panel["是否金融行业"].fillna(0).astype(int) == 0].copy()
    save_csv(nonfin, PROCESSED_DIR / "financial_panel.csv")

    # missing rate after annual filtering and non-financial filtering
    miss = nonfin.isna().mean().reset_index()
    miss.columns = ["字段名", "缺失率"]
    miss = miss.sort_values("缺失率", ascending=False)
    save_csv(miss, REPORT_DIR / "financial_panel_missing_rate_after_filter.csv")

    print("已输出:", PROCESSED_DIR / "financial_panel.csv")
    print("行数:", len(nonfin), "公司数:", nonfin["股票代码"].nunique(), "年份:", sorted(nonfin["年份"].dropna().unique())[:3], "...")


if __name__ == "__main__":
    main()
