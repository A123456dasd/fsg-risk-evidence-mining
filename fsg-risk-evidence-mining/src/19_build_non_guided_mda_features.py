"""
构造非财务引导 MD&A Top-k 对照特征。

目的：
为验证“财务状态引导 MD&A 证据抽取”的有效性，构造两个对照：
1. Risk-word-only Top-k：只按通用风险词得分选段落，不使用财务弱项；
2. Random Top-k：确定性随机选段落，不使用财务弱项和风险词引导。

输入：
1. data/processed/firm_year_dataset_v2.csv
2. data/processed/mda_evidence_candidates.csv

输出：
1. data/processed/non_guided_mda_evidence_features.csv
2. data/processed/non_guided_mda_top_paragraphs.csv
3. outputs/reports/non_guided_mda_summary.csv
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


BASE_DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v2.csv"
MDA_CANDIDATE_PATH = PROCESSED_DIR / "mda_evidence_candidates.csv"

OUT_FEATURE_PATH = PROCESSED_DIR / "non_guided_mda_evidence_features.csv"
OUT_TOP_PARAGRAPH_PATH = PROCESSED_DIR / "non_guided_mda_top_paragraphs.csv"
OUT_SUMMARY_PATH = REPORT_DIR / "non_guided_mda_summary.csv"

TOP_N_KEEP = 10
CHUNK_SIZE = 200_000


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


def make_regex(terms: list[str]) -> str:
    """根据风险词列表生成正则表达式。"""
    terms = sorted(set(terms), key=len, reverse=True)
    return "|".join(re.escape(term) for term in terms)


RISK_PATTERNS = {
    risk_type: make_regex(terms)
    for risk_type, terms in RISK_TERMS.items()
}


def safe_numeric(series: pd.Series) -> pd.Series:
    """安全转数值。"""
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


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


def load_base_keys() -> pd.DataFrame:
    """读取 V2 主数据中的企业-年份键。"""
    if not BASE_DATASET_PATH.exists():
        raise RuntimeError(f"没有找到 {BASE_DATASET_PATH}")

    base = read_csv_auto(BASE_DATASET_PATH)
    base = normalize_code_column(base)

    if "年份" not in base.columns:
        raise ValueError("firm_year_dataset_v2.csv 中没有“年份”字段。")

    base["年份"] = pd.to_numeric(base["年份"], errors="coerce")
    base = base.dropna(subset=["股票代码", "年份"]).copy()
    base["年份"] = base["年份"].astype(int)

    base = base[base["年份"].between(2010, 2023)].copy()

    return base[["股票代码", "年份"]].drop_duplicates().copy()


def standardize_candidate_columns(chunk: pd.DataFrame) -> pd.DataFrame:
    """统一 mda_evidence_candidates.csv 字段名。"""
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
    """统计每个段落的风险词命中数。"""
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
        chunk["风险词数量"].fillna(0),
        chunk["文本风险类别命中总数"],
    )

    chunk["风险词密度"] = np.where(
        chunk["段落长度"] > 0,
        chunk["风险词数量"] / chunk["段落长度"],
        0,
    )

    return chunk


def add_non_guided_scores(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    构造两个非财务引导分数：
    1. 风险词 Top-k 分数；
    2. 确定性随机分数。
    """
    chunk["ng_risk_only_score"] = (
        0.60 * np.log1p(chunk["风险词数量"])
        + 8.00 * chunk["风险词密度"]
        + 0.05 * np.log1p(chunk["段落长度"])
        + 0.20 * np.log1p(chunk["文本风险类别命中总数"])
    )

    # 确定性随机分数：用 股票代码 + 年份 + 段落编号 生成稳定 hash
    hash_input = (
        chunk["股票代码"].astype(str)
        + "_"
        + chunk["年份"].astype(str)
        + "_"
        + chunk["段落编号"].astype(str)
    )

    hashed = pd.util.hash_pandas_object(hash_input, index=False).astype("uint64")
    chunk["ng_random_score"] = hashed / np.iinfo("uint64").max

    return chunk


def take_topn_in_chunk(
    chunk: pd.DataFrame,
    score_col: str,
    mode_name: str,
) -> pd.DataFrame:
    """每个 chunk 内按 score_col 选每个企业-年份 TopN。"""
    keep_cols = [
        "股票代码",
        "年份",
        "段落编号",
        "段落文本",
        "段落长度",
        "风险词数量",
        "风险词密度",
        "文本风险类别命中总数",
        "ng_risk_only_score",
        "ng_random_score",
    ]

    for risk_type in RISK_TERMS:
        keep_cols.append(f"{risk_type}_文本命中数")

    keep_cols = [col for col in keep_cols if col in chunk.columns]

    sub = (
        chunk[keep_cols]
        .sort_values(
            ["股票代码", "年份", score_col],
            ascending=[True, True, False],
        )
        .groupby(["股票代码", "年份"], as_index=False)
        .head(TOP_N_KEEP)
        .copy()
    )

    sub["对照模式"] = mode_name
    sub["用于排序的分数"] = sub[score_col]

    sub["段落文本预览"] = sub["段落文本"].astype(str).str.slice(0, 300)
    sub = sub.drop(columns=["段落文本"], errors="ignore")

    return sub


def finalize_top_paragraphs(top_all: pd.DataFrame) -> pd.DataFrame:
    """跨 chunk 再次选每个企业-年份-模式 TopN。"""
    top_all = top_all.sort_values(
        ["对照模式", "股票代码", "年份", "用于排序的分数"],
        ascending=[True, True, True, False],
    )

    top_all["rank"] = (
        top_all
        .groupby(["对照模式", "股票代码", "年份"])
        .cumcount()
        + 1
    )

    top_all = top_all[top_all["rank"] <= TOP_N_KEEP].copy()

    return top_all


def aggregate_mode_features(
    top_df: pd.DataFrame,
    base_keys: pd.DataFrame,
    mode_name: str,
    prefix: str,
) -> pd.DataFrame:
    """聚合某一种对照模式的 Top-k 特征。"""
    mode_df = top_df[top_df["对照模式"] == mode_name].copy()

    feature_frames = []

    for top_k in [3, 5, 10]:
        sub = mode_df[mode_df["rank"] <= top_k].copy()

        if sub.empty:
            continue

        group_cols = ["股票代码", "年份"]

        agg_dict = {
            "用于排序的分数": ["mean", "max", "sum"],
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
            f"{prefix}_top{top_k}_{col}_{stat}"
            for col, stat in agg.columns
        ]

        agg = agg.reset_index()

        count_df = (
            sub.groupby(group_cols)
            .size()
            .reset_index(name=f"{prefix}_top{top_k}_段落数")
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
    if not MDA_CANDIDATE_PATH.exists():
        raise RuntimeError(f"没有找到 {MDA_CANDIDATE_PATH}，请先运行 07 脚本。")

    print("读取企业-年份键...")
    base_keys = load_base_keys()
    print("企业-年份键数量:", len(base_keys))

    top_chunks = []

    reader = pd.read_csv(
        MDA_CANDIDATE_PATH,
        encoding="utf-8-sig",
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    total_rows = 0
    kept_rows = 0

    print()
    print("开始分块处理 MD&A 候选段落...")

    for chunk_id, chunk in enumerate(reader, start=1):
        total_rows += len(chunk)

        chunk = standardize_candidate_columns(chunk)
        chunk = chunk[chunk["年份"].between(2010, 2023)].copy()

        chunk = chunk.merge(
            base_keys,
            on=["股票代码", "年份"],
            how="inner",
        )

        if chunk.empty:
            print(f"chunk {chunk_id}: 无匹配样本，跳过")
            continue

        chunk = count_risk_terms(chunk)
        chunk = add_non_guided_scores(chunk)

        risk_top = take_topn_in_chunk(
            chunk=chunk,
            score_col="ng_risk_only_score",
            mode_name="risk_word_only",
        )

        random_top = take_topn_in_chunk(
            chunk=chunk,
            score_col="ng_random_score",
            mode_name="random",
        )

        sub = pd.concat([risk_top, random_top], ignore_index=True)

        top_chunks.append(sub)
        kept_rows += len(sub)

        print(
            f"chunk {chunk_id}: "
            f"原始累计 {total_rows:,} 行，"
            f"当前保留 {len(sub):,} 行，"
            f"累计候选Top行 {kept_rows:,}"
        )

    if not top_chunks:
        raise RuntimeError("没有生成任何非财务引导 Top-k 段落。")

    print()
    print("合并 chunk 结果并二次取 Top-k...")

    top_all = pd.concat(top_chunks, ignore_index=True)
    top_all = finalize_top_paragraphs(top_all)

    print("最终非财务引导 Top 段落:", top_all.shape)

    save_csv(top_all, OUT_TOP_PARAGRAPH_PATH)

    print("聚合 risk-word-only 特征...")
    risk_features = aggregate_mode_features(
        top_df=top_all,
        base_keys=base_keys,
        mode_name="risk_word_only",
        prefix="ng_risk_mda",
    )

    print("聚合 random 特征...")
    random_features = aggregate_mode_features(
        top_df=top_all,
        base_keys=base_keys,
        mode_name="random",
        prefix="ng_random_mda",
    )

    features = risk_features.merge(
        random_features,
        on=["股票代码", "年份"],
        how="left",
    )

    feature_cols = [
        col for col in features.columns
        if col not in ["股票代码", "年份"]
    ]

    features[feature_cols] = features[feature_cols].fillna(0)

    save_csv(features, OUT_FEATURE_PATH)

    risk_key_count = (
        top_all[top_all["对照模式"] == "risk_word_only"][["股票代码", "年份"]]
        .drop_duplicates()
        .shape[0]
    )

    random_key_count = (
        top_all[top_all["对照模式"] == "random"][["股票代码", "年份"]]
        .drop_duplicates()
        .shape[0]
    )

    summary = pd.DataFrame({
        "项目": [
            "输入候选段落总数",
            "最终Top段落总数",
            "生成特征样本数",
            "生成特征字段数",
            "risk-word-only有Top段落企业-年份数",
            "random有Top段落企业-年份数",
            "企业-年份键总数",
            "TopN",
        ],
        "数值": [
            total_rows,
            len(top_all),
            len(features),
            len(feature_cols),
            risk_key_count,
            random_key_count,
            len(base_keys),
            TOP_N_KEEP,
        ],
    })

    save_csv(summary, OUT_SUMMARY_PATH)

    print()
    print("已输出:")
    print(OUT_FEATURE_PATH)
    print(OUT_TOP_PARAGRAPH_PATH)
    print(OUT_SUMMARY_PATH)

    print()
    print("摘要:")
    print(summary)


if __name__ == "__main__":
    main()