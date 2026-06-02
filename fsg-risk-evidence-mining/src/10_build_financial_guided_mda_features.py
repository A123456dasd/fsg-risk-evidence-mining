"""
构造财务状态引导的 MD&A Top-k 风险证据特征。

输入：
1. data/processed/firm_year_dataset_v2.csv
2. data/processed/mda_evidence_candidates.csv

输出：
1. data/processed/mda_financial_guided_evidence_features.csv
2. data/processed/mda_financial_guided_top_paragraphs.csv
3. outputs/reports/mda_financial_guided_summary.csv
"""

import re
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


# =========================
# 基础设置
# =========================

TRAIN_START = 2010
TRAIN_END = 2020

TOP_N_KEEP = 10
CHUNK_SIZE = 200_000

BASE_DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v2.csv"
MDA_CANDIDATE_PATH = PROCESSED_DIR / "mda_evidence_candidates.csv"

OUT_FEATURE_PATH = PROCESSED_DIR / "mda_financial_guided_evidence_features.csv"
OUT_TOP_PARAGRAPH_PATH = PROCESSED_DIR / "mda_financial_guided_top_paragraphs.csv"
OUT_SUMMARY_PATH = REPORT_DIR / "mda_financial_guided_summary.csv"


# =========================
# 风险词典
# =========================

RISK_TERMS = {
    "偿债风险": [
        "债务", "负债", "偿债", "借款", "贷款", "融资", "流动性",
        "资金压力", "资金紧张", "逾期", "兑付", "本金", "利息",
        "授信", "债券", "短期借款", "长期借款", "资金链", "到期债务",
    ],
    "盈利风险": [
        "亏损", "利润下滑", "利润下降", "盈利下降", "盈利能力",
        "收入下降", "营业收入下降", "毛利率下降", "成本上升",
        "费用上升", "净利润下降", "经营亏损", "业绩下滑",
        "业绩亏损", "利润减少",
    ],
    "现金流风险": [
        "现金流", "经营现金流", "现金流量", "回款", "资金周转",
        "应收账款", "坏账", "账款回收", "收款", "应收款",
        "货款回收", "资金回笼", "现金流压力",
    ],
    "经营风险": [
        "存货", "库存", "周转", "产能", "停产", "销售下滑",
        "订单下降", "市场需求下降", "经营压力", "主营业务",
        "客户流失", "供应链", "经营困难", "市场竞争", "需求不足",
    ],
    "诉讼担保风险": [
        "诉讼", "仲裁", "处罚", "监管", "违规", "立案", "调查",
        "冻结", "查封", "担保", "连带责任", "纠纷", "诉讼风险",
        "行政处罚", "司法", "执行",
    ],
    "不确定性风险": [
        "风险", "不确定", "可能", "预计", "压力", "挑战", "波动",
        "下降", "下滑", "减少", "恶化", "困难", "影响", "不利",
        "不稳定", "复杂",
    ],
}


# =========================
# 财务弱项规则
# =========================

FINANCIAL_RULES = {
    "偿债风险": {
        "low": [
            "流动比率",
            "速动比率",
            "现金比率",
            "利息保障倍数",
            "经营活动产生的现金流量净额／流动负债",
            "经营活动产生的现金流量净额／负债合计",
            "经营活动产生的现金流量净额／带息债务",
        ],
        "high": [
            "资产负债率",
            "长期借款与总资产比",
            "权益乘数",
            "短期借款",
            "长期借款",
            "一年内到期的非流动负债",
            "流动负债合计",
            "非流动负债合计",
            "负债合计",
        ],
    },
    "盈利风险": {
        "low": [
            "总资产净利润率",
            "ROA",
            "净资产收益率",
            "ROE",
            "营业毛利率",
            "营业利润率",
            "营业净利率",
            "净利润与利润总额比",
            "营业利润",
            "利润总额",
            "净利润",
            "归属于母公司所有者的净利润",
            "基本每股收益",
        ],
        "high": [
            "总营业成本率",
            "销售费用率",
            "管理费用率",
            "财务费用率",
            "营业总成本",
            "营业成本",
            "销售费用",
            "管理费用",
            "财务费用",
            "资产减值损失",
        ],
    },
    "现金流风险": {
        "low": [
            "净利润现金净含量",
            "营业收入现金含量",
            "营业收入现金净含量",
            "营业利润现金净含量",
            "公司自由现金流",
            "股权自由现金流",
            "全部现金回收率",
            "营运指数",
            "现金适合比率",
            "现金再投资比率",
            "企业自由现金流",
            "经营活动产生的现金流量净额",
            "投资活动产生的现金流量净额",
            "筹资活动产生的现金流量净额",
            "现金及现金等价物净增加额",
            "期末现金及现金等价物余额",
        ],
        "high": [
            "经营活动现金流出小计",
            "筹资活动现金流出小计",
        ],
    },
    "经营风险": {
        "low": [
            "应收账款周转率",
            "存货周转率",
            "应付账款周转率",
            "营运资金(资本)周转率",
            "流动资产周转率",
            "固定资产周转率",
            "总资产周转率",
        ],
        "high": [
            "应收账款与收入比",
            "应收账款周转天数",
            "存货与收入比",
            "存货周转天数",
            "营业周期",
        ],
    },
}


# =========================
# 工具函数
# =========================

def make_regex(terms: list[str]) -> str:
    """根据风险词列表生成正则表达式。"""
    terms = sorted(set(terms), key=len, reverse=True)
    return "|".join(re.escape(term) for term in terms)


RISK_PATTERNS = {
    risk_type: make_regex(terms)
    for risk_type, terms in RISK_TERMS.items()
}


def safe_numeric(series: pd.Series) -> pd.Series:
    """安全转数值，并将 inf 替换为 NaN。"""
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def find_existing_cols(df: pd.DataFrame, keywords: list[str]) -> list[str]:
    """
    根据关键词模糊匹配字段名。
    例如关键词 ROA 可以匹配 总资产净利润率(ROA)A。
    """
    matched_cols = []

    for col in df.columns:
        for keyword in keywords:
            if keyword in col:
                matched_cols.append(col)
                break

    return list(dict.fromkeys(matched_cols))


def get_col_by_candidates(
    df: pd.DataFrame,
    candidates: list[str],
    required: bool = True,
) -> str | None:
    """从候选字段名中找到实际存在的字段。"""
    for col in candidates:
        if col in df.columns:
            return col

    if required:
        raise ValueError(f"找不到候选字段：{candidates}")

    return None


def build_financial_weakness_table() -> pd.DataFrame:
    """
    根据 firm_year_dataset_v2.csv 构造企业-年份财务弱项表。

    输出包括：
    - 股票代码
    - 年份
    - 各类风险的财务弱项得分
    - 各类风险的财务弱项标记
    - 总体财务弱项数量
    - 总体财务弱项强度
    """
    df = read_csv_auto(BASE_DATASET_PATH)
    df = normalize_code_column(df)

    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df = df.dropna(subset=["股票代码", "年份"]).copy()
    df["年份"] = df["年份"].astype(int)

    train_mask = df["年份"].between(TRAIN_START, TRAIN_END)

    output = df[["股票代码", "年份"]].copy()

    for risk_type, rules in FINANCIAL_RULES.items():
        weakness_parts = []

        low_cols = find_existing_cols(df, rules.get("low", []))
        for col in low_cols:
            values = safe_numeric(df[col])
            threshold = values[train_mask].quantile(0.30)

            if pd.notna(threshold):
                weakness_parts.append((values <= threshold).astype(int))

        high_cols = find_existing_cols(df, rules.get("high", []))
        for col in high_cols:
            values = safe_numeric(df[col])
            threshold = values[train_mask].quantile(0.70)

            if pd.notna(threshold):
                weakness_parts.append((values >= threshold).astype(int))

        if weakness_parts:
            weakness_score = pd.concat(weakness_parts, axis=1).mean(axis=1)
        else:
            weakness_score = pd.Series(0, index=df.index)

        output[f"{risk_type}_财务弱项得分"] = weakness_score
        output[f"{risk_type}_财务弱项"] = (weakness_score > 0).astype(int)

    weakness_cols = [col for col in output.columns if col.endswith("_财务弱项")]
    weakness_score_cols = [col for col in output.columns if col.endswith("_财务弱项得分")]

    output["总体财务弱项数量"] = output[weakness_cols].sum(axis=1)
    output["总体财务弱项强度"] = output[weakness_score_cols].mean(axis=1)

    return output


def standardize_candidate_columns(chunk: pd.DataFrame) -> pd.DataFrame:
    """统一 mda_evidence_candidates.csv 的字段名。"""
    chunk = normalize_code_column(chunk)

    if "年份" not in chunk.columns:
        raise ValueError("mda_evidence_candidates.csv 中没有“年份”字段。")

    chunk["年份"] = pd.to_numeric(chunk["年份"], errors="coerce")
    chunk = chunk.dropna(subset=["股票代码", "年份"]).copy()
    chunk["年份"] = chunk["年份"].astype(int)

    paragraph_col = get_col_by_candidates(
        chunk,
        ["段落文本", "paragraph_text", "文本", "MD&A段落文本"],
        required=True,
    )

    para_id_col = get_col_by_candidates(
        chunk,
        ["段落编号", "paragraph_id"],
        required=False,
    )

    length_col = get_col_by_candidates(
        chunk,
        ["段落长度", "paragraph_length", "文本长度"],
        required=False,
    )

    risk_count_col = get_col_by_candidates(
        chunk,
        ["风险词数量", "风险词数", "risk_word_count", "risk_count"],
        required=False,
    )

    risk_density_col = get_col_by_candidates(
        chunk,
        ["风险词密度", "risk_density"],
        required=False,
    )

    if para_id_col is None:
        chunk["段落编号"] = np.arange(len(chunk))
        para_id_col = "段落编号"

    if length_col is None:
        chunk["段落长度"] = chunk[paragraph_col].astype(str).str.len()
        length_col = "段落长度"

    if risk_count_col is None:
        chunk["风险词数量"] = 0
        risk_count_col = "风险词数量"

    if risk_density_col is None:
        chunk["风险词密度"] = 0
        risk_density_col = "风险词密度"

    rename_map = {
        paragraph_col: "段落文本",
        para_id_col: "段落编号",
        length_col: "段落长度",
        risk_count_col: "风险词数量",
        risk_density_col: "风险词密度",
    }

    chunk = chunk.rename(columns=rename_map)

    keep_cols = [
        "股票代码",
        "年份",
        "段落编号",
        "段落文本",
        "段落长度",
        "风险词数量",
        "风险词密度",
    ]

    chunk = chunk[keep_cols].copy()

    chunk["段落文本"] = chunk["段落文本"].fillna("").astype(str)
    chunk["段落长度"] = safe_numeric(chunk["段落长度"]).fillna(chunk["段落文本"].str.len())
    chunk["风险词数量"] = safe_numeric(chunk["风险词数量"]).fillna(0)
    chunk["风险词密度"] = safe_numeric(chunk["风险词密度"]).fillna(0)

    return chunk


def count_risk_terms(chunk: pd.DataFrame) -> pd.DataFrame:
    """统计每个段落在各类风险词典中的命中次数。"""
    text = chunk["段落文本"].fillna("").astype(str)

    for risk_type, pattern in RISK_PATTERNS.items():
        col = f"{risk_type}_文本命中数"
        chunk[col] = text.str.count(pattern) if pattern else 0

    risk_count_cols = [
        f"{risk_type}_文本命中数"
        for risk_type in RISK_TERMS
    ]

    chunk["文本风险类别命中总数"] = chunk[risk_count_cols].sum(axis=1)

    chunk["风险词数量"] = np.maximum(
        safe_numeric(chunk["风险词数量"]).fillna(0),
        chunk["文本风险类别命中总数"],
    )

    chunk["风险词密度"] = np.where(
        chunk["段落长度"] > 0,
        chunk["风险词数量"] / chunk["段落长度"],
        0,
    )

    return chunk


def score_paragraphs(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    财务状态引导的段落打分。

    分数由三部分组成：
    1. 通用风险强度；
    2. 财务弱项与文本风险类别的匹配；
    3. 文本风险类别命中总数。
    """
    chunk["通用风险得分"] = (
        0.60 * np.log1p(chunk["风险词数量"])
        + 8.00 * chunk["风险词密度"]
        + 0.05 * np.log1p(chunk["段落长度"])
    )

    match_score = np.zeros(len(chunk), dtype=float)

    for risk_type in FINANCIAL_RULES:
        text_col = f"{risk_type}_文本命中数"
        weak_col = f"{risk_type}_财务弱项"
        weak_score_col = f"{risk_type}_财务弱项得分"

        if text_col not in chunk.columns or weak_col not in chunk.columns:
            continue

        text_hit = np.log1p(chunk[text_col].fillna(0))
        weak = chunk[weak_col].fillna(0)

        if weak_score_col in chunk.columns:
            weak_score = chunk[weak_score_col].fillna(0)
        else:
            weak_score = weak

        match_score += text_hit * (0.5 + weak + weak_score)

    chunk["财务弱项匹配得分"] = match_score

    chunk["财务引导段落得分"] = (
        chunk["通用风险得分"]
        + 2.00 * chunk["财务弱项匹配得分"]
        + 0.20 * np.log1p(chunk["文本风险类别命中总数"])
    )

    return chunk


def aggregate_topk_features(top_df: pd.DataFrame, base_keys: pd.DataFrame) -> pd.DataFrame:
    """从 Top-10 段落中聚合 Top-3、Top-5、Top-10 特征。"""
    feature_frames = []

    for top_k in [3, 5, 10]:
        sub = top_df[top_df["rank"] <= top_k].copy()

        if sub.empty:
            continue

        group_cols = ["股票代码", "年份"]

        agg_dict = {
            "财务引导段落得分": ["mean", "max", "sum"],
            "通用风险得分": ["mean", "max"],
            "财务弱项匹配得分": ["mean", "max", "sum"],
            "风险词数量": ["mean", "max", "sum"],
            "风险词密度": ["mean", "max"],
            "段落长度": ["mean", "max"],
            "文本风险类别命中总数": ["mean", "max", "sum"],
        }

        for risk_type in RISK_TERMS:
            col = f"{risk_type}_文本命中数"
            if col in sub.columns:
                agg_dict[col] = ["mean", "max", "sum"]

        agg = sub.groupby(group_cols).agg(agg_dict)

        agg.columns = [
            f"fg_mda_top{top_k}_{col}_{stat}"
            for col, stat in agg.columns
        ]

        agg = agg.reset_index()

        count_df = (
            sub.groupby(group_cols)
            .size()
            .reset_index(name=f"fg_mda_top{top_k}_段落数")
        )

        agg = agg.merge(count_df, on=group_cols, how="left")
        feature_frames.append(agg)

    features = base_keys.copy()

    for frame in feature_frames:
        features = features.merge(frame, on=["股票代码", "年份"], how="left")

    feature_cols = [
        col for col in features.columns
        if col not in ["股票代码", "年份"]
    ]

    features[feature_cols] = features[feature_cols].fillna(0)

    return features


def main() -> None:
    if not BASE_DATASET_PATH.exists():
        raise RuntimeError(f"没有找到 {BASE_DATASET_PATH}，请先生成 firm_year_dataset_v2.csv")

    if not MDA_CANDIDATE_PATH.exists():
        raise RuntimeError(f"没有找到 {MDA_CANDIDATE_PATH}，请先运行 07_build_mda_evidence_candidates.py")

    print("构造财务弱项表...")
    weakness = build_financial_weakness_table()

    base_keys = weakness[["股票代码", "年份"]].drop_duplicates().copy()
    weakness = weakness.drop_duplicates(["股票代码", "年份"]).copy()

    print("财务弱项表:", weakness.shape)
    print("企业-年份键数量:", len(base_keys))

    top_chunks = []

    print()
    print("开始分块处理 MD&A 候选段落...")

    reader = pd.read_csv(
        MDA_CANDIDATE_PATH,
        encoding="utf-8-sig",
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    total_rows = 0
    kept_rows = 0

    for chunk_id, chunk in enumerate(reader, start=1):
        total_rows += len(chunk)

        chunk = standardize_candidate_columns(chunk)
        chunk = chunk[chunk["年份"].between(2010, 2023)].copy()

        chunk = chunk.merge(
            weakness,
            on=["股票代码", "年份"],
            how="inner",
        )

        if chunk.empty:
            print(f"chunk {chunk_id}: 无匹配样本，跳过")
            continue

        chunk = count_risk_terms(chunk)
        chunk = score_paragraphs(chunk)

        keep_cols = [
            "股票代码",
            "年份",
            "段落编号",
            "段落文本",
            "段落长度",
            "风险词数量",
            "风险词密度",
            "通用风险得分",
            "财务弱项匹配得分",
            "财务引导段落得分",
            "文本风险类别命中总数",
        ]

        for risk_type in RISK_TERMS:
            keep_cols.append(f"{risk_type}_文本命中数")

        keep_cols = [col for col in keep_cols if col in chunk.columns]

        sub = (
            chunk[keep_cols]
            .sort_values(
                ["股票代码", "年份", "财务引导段落得分"],
                ascending=[True, True, False],
            )
            .groupby(["股票代码", "年份"], as_index=False)
            .head(TOP_N_KEEP)
            .copy()
        )

        sub["段落文本预览"] = sub["段落文本"].astype(str).str.slice(0, 300)
        sub = sub.drop(columns=["段落文本"], errors="ignore")

        top_chunks.append(sub)

        kept_rows += len(sub)

        print(
            f"chunk {chunk_id}: "
            f"原始累计 {total_rows:,} 行，"
            f"当前保留 {len(sub):,} 行，"
            f"累计候选Top行 {kept_rows:,}"
        )

    if not top_chunks:
        raise RuntimeError(
            "没有生成任何 Top-k 段落。请检查 mda_evidence_candidates.csv "
            "和 firm_year_dataset_v2.csv 的股票代码/年份是否匹配。"
        )

    print()
    print("合并各 chunk 的 Top 段落...")

    top_all = pd.concat(top_chunks, ignore_index=True)

    top_all = top_all.sort_values(
        ["股票代码", "年份", "财务引导段落得分"],
        ascending=[True, True, False],
    )

    top_all["rank"] = (
        top_all.groupby(["股票代码", "年份"])
        .cumcount()
        + 1
    )

    top_all = top_all[top_all["rank"] <= TOP_N_KEEP].copy()

    print("最终 Top 段落:", top_all.shape)

    save_csv(top_all, OUT_TOP_PARAGRAPH_PATH)

    print("聚合 Top-k 特征...")

    features = aggregate_topk_features(top_all, base_keys)
    save_csv(features, OUT_FEATURE_PATH)

    feature_cols = [
        col for col in features.columns
        if col not in ["股票代码", "年份"]
    ]

    top_key_count = top_all[["股票代码", "年份"]].drop_duplicates().shape[0]

    summary = pd.DataFrame({
        "项目": [
            "输入候选段落总数",
            "最终Top段落数",
            "生成特征样本数",
            "生成特征字段数",
            "有Top段落的企业-年份数",
            "无Top段落的企业-年份数",
            "TopN",
        ],
        "数值": [
            total_rows,
            len(top_all),
            len(features),
            len(feature_cols),
            top_key_count,
            len(base_keys) - top_key_count,
            TOP_N_KEEP,
        ],
    })

    save_csv(summary, OUT_SUMMARY_PATH)

    print()
    print("已输出:", OUT_FEATURE_PATH)
    print("已输出:", OUT_TOP_PARAGRAPH_PATH)
    print("已输出:", OUT_SUMMARY_PATH)

    print()
    print("摘要:")
    print(summary)


if __name__ == "__main__":
    main()