from pathlib import Path
import pandas as pd
import numpy as np

from utils import RAW_DIR, PROCESSED_DIR, read_csv_auto, save_csv, normalize_code_column, parse_year_from_date

COMMON_COLUMNS = [
    "股票代码", "公司简称", "行业名称", "行业代码", "新闻ID", "报道时间", "报道媒体",
    "报道媒体所在地区", "来源媒体", "新闻情感", "是否原创", "采集网址", "正文句子数",
    "标题是否提及", "正文提及句子数", "正文提及次数", "提及全部公司数",
    "提及全部公司句子数", "全部公司提及次数", "新闻来源类型"
]

NUMERIC_COLS = ["新闻情感", "是否原创", "正文句子数", "标题是否提及", "正文提及句子数", "正文提及次数", "提及全部公司数", "提及全部公司句子数", "全部公司提及次数"]


def load_one_news_file(path: Path, source_type: str) -> pd.DataFrame:
    df = read_csv_auto(path)
    df = normalize_code_column(df)
    df["新闻来源类型"] = source_type
    for c in COMMON_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[COMMON_COLUMNS]
    df["年份"] = df["报道时间"].map(parse_year_from_date)
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_all_news():
    rows = []
    online_dir = RAW_DIR / "财经新闻" / "网络财经新闻"
    newspaper_dir = RAW_DIR / "财经新闻" / "报刊财经新闻"
    for f in sorted(online_dir.glob("*.csv")):
        rows.append(load_one_news_file(f, "网络财经新闻"))
    for f in sorted(newspaper_dir.glob("*.csv")):
        rows.append(load_one_news_file(f, "报刊财经新闻"))
    if not rows:
        return pd.DataFrame(columns=COMMON_COLUMNS + ["年份"])
    news = pd.concat(rows, ignore_index=True)
    news = news[news["股票代码"].notna() & news["年份"].notna()].copy()
    # 同一来源内按新闻ID去重；没有新闻ID的保留
    with_id = news[news["新闻ID"].notna()].drop_duplicates(subset=["新闻来源类型", "新闻ID", "股票代码"], keep="first")
    no_id = news[news["新闻ID"].isna()]
    news = pd.concat([with_id, no_id], ignore_index=True)
    return news


def aggregate_news(news: pd.DataFrame) -> pd.DataFrame:
    if news.empty:
        return pd.DataFrame(columns=["股票代码", "年份"])
    news["is_online"] = (news["新闻来源类型"] == "网络财经新闻").astype(int)
    news["is_newspaper"] = (news["新闻来源类型"] == "报刊财经新闻").astype(int)
    news["is_positive"] = (news["新闻情感"] == 1).astype(int)
    news["is_neutral"] = (news["新闻情感"] == 0).astype(int)
    news["is_negative"] = (news["新闻情感"] == -1).astype(int)
    news["online_negative"] = ((news["新闻来源类型"] == "网络财经新闻") & (news["新闻情感"] == -1)).astype(int)
    news["newspaper_negative"] = ((news["新闻来源类型"] == "报刊财经新闻") & (news["新闻情感"] == -1)).astype(int)

    g = news.groupby(["股票代码", "年份"], as_index=False).agg(
        新闻总数=("新闻ID", "count"),
        网络新闻数=("is_online", "sum"),
        报刊新闻数=("is_newspaper", "sum"),
        正面新闻数=("is_positive", "sum"),
        中性新闻数=("is_neutral", "sum"),
        负面新闻数=("is_negative", "sum"),
        平均新闻情感=("新闻情感", "mean"),
        原创新闻占比=("是否原创", "mean"),
        标题提及比例=("标题是否提及", "mean"),
        正文提及句子数总和=("正文提及句子数", "sum"),
        正文提及次数总和=("正文提及次数", "sum"),
        正文句子数均值=("正文句子数", "mean"),
        涉及媒体数量=("报道媒体", "nunique"),
        平均每篇新闻提及公司数=("提及全部公司数", "mean"),
        网络负面新闻数=("online_negative", "sum"),
        报刊负面新闻数=("newspaper_negative", "sum"),
    )
    g["负面新闻占比"] = g["负面新闻数"] / g["新闻总数"].replace(0, np.nan)
    g["no_news"] = 0
    return g


def main():
    news = load_all_news()
    save_csv(news, PROCESSED_DIR / "external_news_raw_merged.csv")
    feat = aggregate_news(news)
    save_csv(feat, PROCESSED_DIR / "news_features.csv")
    print("已输出:", PROCESSED_DIR / "news_features.csv")
    print("新闻明细行数:", len(news), "聚合样本数:", len(feat))


if __name__ == "__main__":
    main()
