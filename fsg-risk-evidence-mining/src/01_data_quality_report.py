from pathlib import Path
import pandas as pd

from utils import RAW_DIR, REPORT_DIR, read_csv_auto, save_csv, missing_report, normalize_code_column, add_year_from_date


def profile_file(path: Path, name: str, date_col: str | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame([{"表名": name, "字段名": "文件不存在", "行数": 0, "缺失数": 0, "缺失率": 1.0, "非空样例": str(path)}])
    df = read_csv_auto(path)
    df = normalize_code_column(df)
    if date_col and date_col in df.columns:
        df = add_year_from_date(df, date_col)
    rep = missing_report(df, name)
    return rep


def main():
    reports = []
    reports.append(profile_file(RAW_DIR / "firm_basic_info.csv", "firm_basic_info", "统计截止日期"))
    reports.append(profile_file(RAW_DIR / "annual_financial_indicators.csv", "annual_financial_indicators", "统计截止日期"))
    reports.append(profile_file(RAW_DIR / "annual_financial_statements.csv", "annual_financial_statements", "统计截止日期"))
    reports.append(profile_file(RAW_DIR / "specially_processed&modified_files.csv", "specially_processed_modified_files", "执行日期"))
    reports.append(profile_file(RAW_DIR / "annual_report_tone.csv", "annual_report_tone", None))

    # MD&A yearly csv summary
    mda_dir = RAW_DIR / "MD&A"
    if mda_dir.exists():
        for f in sorted(mda_dir.glob("*/管理层讨论与分析_*.csv")):
            reports.append(profile_file(f, f"MD&A/{f.parent.name}/{f.name}", "经营分析时间"))

    # News csv summary
    news_dir = RAW_DIR / "财经新闻"
    if news_dir.exists():
        for f in sorted(news_dir.glob("**/*.csv")):
            reports.append(profile_file(f, f"财经新闻/{f.parent.name}/{f.name}", "报道时间"))

    out = pd.concat(reports, ignore_index=True)
    save_csv(out, REPORT_DIR / "data_quality_missing_report.csv")

    summary = out.groupby("表名", as_index=False).agg(
        字段数=("字段名", "count"),
        平均缺失率=("缺失率", "mean"),
        最高缺失率=("缺失率", "max"),
    )
    save_csv(summary, REPORT_DIR / "data_quality_table_summary.csv")
    print("已输出:")
    print(REPORT_DIR / "data_quality_missing_report.csv")
    print(REPORT_DIR / "data_quality_table_summary.csv")


if __name__ == "__main__":
    main()
