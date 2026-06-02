"""
导出最终论文案例分析表。

输入：
1. outputs/reports/case_candidate_all_test_predictions.csv
2. outputs/reports/case_candidates_top_mda_paragraphs.csv

输出：
1. outputs/reports/final_case_summary.csv
2. outputs/reports/final_case_mda_evidence.csv
3. outputs/reports/final_case_summary_for_paper.md

默认案例：
1. 002740 爱迪尔，2021 -> 2022 ST
2. 600898 国美通讯，2022 -> 2023 ST
3. 002157 正邦科技，2022 -> 2023 *ST

说明：
本版本会对 MD&A 段落按“股票代码 + 年份 + 段落文本预览”去重，
并且每家公司只保留财务引导段落得分最高的 3 条 MD&A 证据。
"""

import warnings

import pandas as pd

from utils import (
    REPORT_DIR,
    read_csv_auto,
    save_csv,
    normalize_code_column,
)

warnings.filterwarnings("ignore")


ALL_PRED_PATH = REPORT_DIR / "case_candidate_all_test_predictions.csv"
TOP_MDA_PATH = REPORT_DIR / "case_candidates_top_mda_paragraphs.csv"

OUT_CASE_SUMMARY_PATH = REPORT_DIR / "final_case_summary.csv"
OUT_MDA_EVIDENCE_PATH = REPORT_DIR / "final_case_mda_evidence.csv"
OUT_MARKDOWN_PATH = REPORT_DIR / "final_case_summary_for_paper.md"


SELECTED_CASES = [
    {
        "股票代码": "002740",
        "年份": 2021,
        "案例名称": "爱迪尔：高风险预测正确案例",
        "案例用途": "展示模型能够提前识别下一年 ST 风险，且财务、MD&A 与新闻证据链完整。",
    },
    {
        "股票代码": "600898",
        "年份": 2022,
        "案例名称": "国美通讯：多源证据相对财务 only 显著增益案例",
        "案例用途": "展示单靠财务模型识别不足时，多源证据能够显著提升风险概率。",
    },
    {
        "股票代码": "002157",
        "年份": 2022,
        "案例名称": "正邦科技：内部披露与外部新闻共同预警案例",
        "案例用途": "展示 MD&A 风险披露与新闻舆情共同指向企业风险。",
    },
]


SUMMARY_COLUMNS = [
    "案例名称",
    "案例用途",
    "股票代码",
    "股票简称",
    "行业名称",
    "年份",
    "事件年份",
    "risk_label_next_year",
    "pred_prob_financial_only",
    "pred_prob_all_multi_source",
    "pred_prob_gain",
    "risk_rank_all_multi_source",
    "risk_percentile_all_multi_source",
    "财务弱项标签",
    "变动前的证券简称",
    "变动后的证券简称",
    "变动类型",
    "变动原因",
    "资产负债率",
    "流动比率",
    "速动比率",
    "现金比率",
    "总资产净利润率(ROA)A",
    "净资产收益率（ROE）A",
    "净利润",
    "营业收入",
    "经营活动产生的现金流量净额",
    "MD&A语气",
    "MD&A负面词占比",
    "新闻总数",
    "负面新闻数",
    "负面新闻占比",
    "平均新闻情感",
    "正文提及次数总和",
    "正文提及句子数总和",
    "fg_mda_top10_财务引导段落得分_mean",
    "fg_mda_top10_财务引导段落得分_max",
    "fg_mda_top10_财务弱项匹配得分_mean",
    "fg_mda_top10_风险词数量_sum",
    "fg_mda_top10_文本风险类别命中总数_sum",
    "fg_mda_no_top_paragraph",
]


MDA_EVIDENCE_COLUMNS = [
    "案例名称",
    "案例用途",
    "股票代码",
    "年份",
    "展示序号",
    "rank",
    "段落编号",
    "财务引导段落得分",
    "通用风险得分",
    "财务弱项匹配得分",
    "风险词数量",
    "风险词密度",
    "文本风险类别命中总数",
    "偿债风险_文本命中数",
    "盈利风险_文本命中数",
    "现金流风险_文本命中数",
    "经营风险_文本命中数",
    "诉讼担保风险_文本命中数",
    "不确定性风险_文本命中数",
    "段落文本预览",
]


def prepare_key(df: pd.DataFrame) -> pd.DataFrame:
    """统一股票代码和年份。"""
    df = normalize_code_column(df)

    if "年份" not in df.columns:
        raise ValueError("数据中缺少“年份”字段。")

    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df = df.dropna(subset=["股票代码", "年份"]).copy()
    df["年份"] = df["年份"].astype(int)

    return df


def build_selected_case_key_table() -> pd.DataFrame:
    """构造选定案例键表。"""
    selected = pd.DataFrame(SELECTED_CASES)
    selected = prepare_key(selected)
    return selected


def select_existing_columns(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """筛选实际存在的字段。"""
    return [col for col in cols if col in df.columns]


def format_probability(value) -> str:
    """格式化概率。"""
    try:
        return f"{float(value):.4f}"
    except Exception:
        return ""


def format_number(value) -> str:
    """格式化数值。"""
    try:
        return f"{float(value):,.4f}"
    except Exception:
        return ""


def export_markdown(case_summary: pd.DataFrame, mda_evidence: pd.DataFrame) -> None:
    """导出适合论文初稿查看的 Markdown 摘要。"""
    lines = []

    lines.append("# Final Case Summary")
    lines.append("")

    for _, row in case_summary.iterrows():
        code = row.get("股票代码", "")
        year = row.get("年份", "")
        case_name = row.get("案例名称", "")
        company = row.get("股票简称", "")
        event_year = row.get("事件年份", "")
        change_name = row.get("变动后的证券简称", "")
        reason = row.get("变动原因", "")

        lines.append(f"## {case_name}")
        lines.append("")
        lines.append(f"- 股票代码：{code}")
        lines.append(f"- 公司简称：{company}")
        lines.append(f"- 特征年份：{year}")
        lines.append(f"- 事件年份：{event_year}")
        lines.append(f"- 变动后简称：{change_name}")
        lines.append(f"- 变动原因：{reason}")
        lines.append(f"- 财务 only 预测概率：{format_probability(row.get('pred_prob_financial_only'))}")
        lines.append(f"- 全部多源预测概率：{format_probability(row.get('pred_prob_all_multi_source'))}")
        lines.append(f"- 多源增益：{format_probability(row.get('pred_prob_gain'))}")
        lines.append(f"- 多源风险排名：{row.get('risk_rank_all_multi_source', '')}")
        lines.append(f"- 财务弱项：{row.get('财务弱项标签', '')}")
        lines.append(f"- 新闻总数：{format_number(row.get('新闻总数'))}")
        lines.append(f"- 负面新闻数：{format_number(row.get('负面新闻数'))}")
        lines.append(f"- 负面新闻占比：{format_probability(row.get('负面新闻占比'))}")
        lines.append("")
        lines.append("### Top MD&A Evidence")
        lines.append("")

        sub = mda_evidence[
            (mda_evidence["股票代码"] == code)
            & (mda_evidence["年份"] == year)
        ].copy()

        if "展示序号" in sub.columns:
            sub = sub.sort_values("展示序号")
        elif "rank" in sub.columns:
            sub = sub.sort_values("rank")

        sub = sub.head(3)

        if sub.empty:
            lines.append("未找到对应的 Top-k MD&A 段落。")
            lines.append("")
            continue

        for _, paragraph_row in sub.iterrows():
            display_rank = paragraph_row.get("展示序号", paragraph_row.get("rank", ""))
            paragraph = str(paragraph_row.get("段落文本预览", "")).replace("\n", " ").strip()
            score = format_number(paragraph_row.get("财务引导段落得分"))
            match_score = format_number(paragraph_row.get("财务弱项匹配得分"))
            risk_count = format_number(paragraph_row.get("风险词数量"))

            try:
                display_rank = int(float(display_rank))
            except Exception:
                pass

            lines.append(
                f"{display_rank}. "
                f"财务引导得分={score}，"
                f"财务弱项匹配得分={match_score}，"
                f"风险词数量={risk_count}。"
            )
            lines.append("")
            lines.append(f"> {paragraph}")
            lines.append("")

    OUT_MARKDOWN_PATH.write_text("\n".join(lines), encoding="utf-8-sig")


def clean_mda_evidence(top_mda: pd.DataFrame, selected_keys: pd.DataFrame) -> pd.DataFrame:
    """
    合并并清理最终案例的 MD&A 证据段落。

    处理逻辑：
    1. 按股票代码 + 年份合并选定案例；
    2. 对同一公司同一年相同段落文本去重；
    3. 每个案例保留财务引导段落得分最高的 3 条证据；
    4. 重新生成展示序号。
    """
    mda_evidence = top_mda.merge(
        selected_keys,
        on=["股票代码", "年份"],
        how="inner",
    )

    if mda_evidence.empty:
        return mda_evidence

    if "rank" in mda_evidence.columns:
        mda_evidence["rank"] = pd.to_numeric(mda_evidence["rank"], errors="coerce")

    if "财务引导段落得分" in mda_evidence.columns:
        mda_evidence["财务引导段落得分"] = pd.to_numeric(
            mda_evidence["财务引导段落得分"],
            errors="coerce",
        )

    if "段落文本预览" in mda_evidence.columns:
        mda_evidence["段落文本预览"] = (
            mda_evidence["段落文本预览"]
            .fillna("")
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    # 同一公司-年份下，相同段落文本只保留一次
    dedup_cols = [
        col for col in ["股票代码", "年份", "段落文本预览"]
        if col in mda_evidence.columns
    ]

    if dedup_cols:
        mda_evidence = mda_evidence.drop_duplicates(subset=dedup_cols).copy()

    # 排序：优先按财务引导段落得分降序；如果不存在得分，则按原 rank 升序
    sort_cols = ["案例名称"]
    ascending = [True]

    if "财务引导段落得分" in mda_evidence.columns:
        sort_cols.append("财务引导段落得分")
        ascending.append(False)
    elif "rank" in mda_evidence.columns:
        sort_cols.append("rank")
        ascending.append(True)

    mda_evidence = mda_evidence.sort_values(sort_cols, ascending=ascending)

    # 每个案例只保留 3 条不重复 MD&A 证据
    mda_evidence = (
        mda_evidence
        .groupby(["股票代码", "年份"], as_index=False)
        .head(3)
        .copy()
    )

    # 重新生成展示序号
    mda_evidence["展示序号"] = (
        mda_evidence
        .groupby(["股票代码", "年份"])
        .cumcount()
        + 1
    )

    mda_cols = select_existing_columns(mda_evidence, MDA_EVIDENCE_COLUMNS)
    mda_evidence = mda_evidence[mda_cols].copy()

    return mda_evidence


def main() -> None:
    if not ALL_PRED_PATH.exists():
        raise RuntimeError(
            f"没有找到 {ALL_PRED_PATH}，请先运行 src/13_export_case_candidates.py"
        )

    if not TOP_MDA_PATH.exists():
        raise RuntimeError(
            f"没有找到 {TOP_MDA_PATH}，请先运行 src/13_export_case_candidates.py"
        )

    selected = build_selected_case_key_table()

    all_pred = read_csv_auto(ALL_PRED_PATH)
    all_pred = prepare_key(all_pred)

    top_mda = read_csv_auto(TOP_MDA_PATH)
    top_mda = prepare_key(top_mda)

    # =========================================================
    # 1. 导出最终案例汇总表
    # =========================================================
    case_summary = selected.merge(
        all_pred,
        on=["股票代码", "年份"],
        how="left",
    )

    missing_cases = case_summary[case_summary["pred_prob_all_multi_source"].isna()]

    if not missing_cases.empty:
        print("警告：以下案例没有在预测结果中匹配到：")
        print(missing_cases[["股票代码", "年份", "案例名称"]])

    summary_cols = select_existing_columns(case_summary, SUMMARY_COLUMNS)
    case_summary = case_summary[summary_cols].copy()

    save_csv(case_summary, OUT_CASE_SUMMARY_PATH)

    # =========================================================
    # 2. 导出最终案例 MD&A 证据段落，去重后每个案例保留 3 条
    # =========================================================
    selected_keys = selected[["股票代码", "年份", "案例名称", "案例用途"]].copy()
    mda_evidence = clean_mda_evidence(top_mda, selected_keys)

    save_csv(mda_evidence, OUT_MDA_EVIDENCE_PATH)

    # =========================================================
    # 3. 导出 Markdown 阅读版
    # =========================================================
    export_markdown(case_summary, mda_evidence)

    print("已输出:")
    print(OUT_CASE_SUMMARY_PATH)
    print(OUT_MDA_EVIDENCE_PATH)
    print(OUT_MARKDOWN_PATH)

    print()
    print("最终案例数量:", len(case_summary))
    print("最终案例 MD&A 段落数量:", len(mda_evidence))

    if not mda_evidence.empty:
        print()
        print("每个案例 MD&A 段落数量:")
        print(
            mda_evidence
            .groupby(["股票代码", "年份"])
            .size()
            .reset_index(name="段落数")
        )


if __name__ == "__main__":
    main()