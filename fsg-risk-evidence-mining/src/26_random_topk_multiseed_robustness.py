"""
Random Top-k 多随机种子稳健性检验。

目的：
验证 financial-state-guided MD&A Top-k 不是因为单次 random Top-k 偶然较弱而取得优势。

做法：
1. 使用不同 seed 重新生成 random MD&A Top-k 段落；
2. 每个 seed 聚合 random Top-k 特征；
3. 每个 seed 在相同时间划分下训练 HistGradientBoosting；
4. 汇总 random Top-k 的 mean ± std；
5. 与 financial-state-guided MD&A Top-k 结果进行对比。

输入：
1. data/processed/firm_year_dataset_v3.csv
2. data/processed/mda_evidence_candidates.csv

输出：
1. outputs/reports/random_topk_multiseed_results.csv
2. outputs/reports/random_topk_multiseed_summary.csv
3. outputs/reports/random_topk_vs_guided_multiseed_delta.csv
4. outputs/reports/random_topk_vs_guided_multiseed_delta_summary.csv
5. outputs/reports/random_topk_multiseed_robustness_summary.md
"""

import re
import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

from utils import (
    PROCESSED_DIR,
    REPORT_DIR,
    read_csv_auto,
    save_csv,
    normalize_code_column,
)

warnings.filterwarnings("ignore")


# ============================================================
# 路径与实验参数
# ============================================================

TARGET_COL = "risk_label_next_year"

BASE_DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v3.csv"
MDA_CANDIDATE_PATH = PROCESSED_DIR / "mda_evidence_candidates.csv"

OUT_RESULT_PATH = REPORT_DIR / "random_topk_multiseed_results.csv"
OUT_SUMMARY_PATH = REPORT_DIR / "random_topk_multiseed_summary.csv"
OUT_DELTA_PATH = REPORT_DIR / "random_topk_vs_guided_multiseed_delta.csv"
OUT_DELTA_SUMMARY_PATH = REPORT_DIR / "random_topk_vs_guided_multiseed_delta_summary.csv"
OUT_MARKDOWN_PATH = REPORT_DIR / "random_topk_multiseed_robustness_summary.md"

TRAIN_START = 2010
TRAIN_END = 2020
TEST_START = 2021
TEST_END = 2023

TOP_N_KEEP = 10
CHUNK_SIZE = 200_000

RANDOM_SEEDS = list(range(1, 11))

RANDOM_PREFIX = "ms_random_mda"


# ============================================================
# 风险词表：与 19_build_non_guided_mda_features.py 保持一致
# ============================================================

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


# ============================================================
# 基础工具函数
# ============================================================

def make_unique_columns(columns: list[str]) -> list[str]:
    """防止重复列名。"""
    seen = {}
    new_cols = []

    for col in columns:
        if col not in seen:
            seen[col] = 0
            new_cols.append(col)
        else:
            seen[col] += 1
            new_cols.append(f"{col}_{seen[col]}")

    return new_cols


def safe_numeric(series: pd.Series) -> pd.Series:
    """安全转数值。"""
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def is_numeric_usable(df: pd.DataFrame, col: str) -> bool:
    """判断列是否可作为数值特征。"""
    if col not in df.columns:
        return False

    return safe_numeric(df[col]).notna().sum() > 0


def to_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """将指定列转成数值型 DataFrame。"""
    out = df[cols].copy()

    for col in out.columns:
        out[col] = safe_numeric(out[col])

    return out


def deduplicate_keep_order(cols: list[str]) -> list[str]:
    """保留顺序去重。"""
    seen = set()
    result = []

    for col in cols:
        if col not in seen:
            result.append(col)
            seen.add(col)

    return result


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


def prepare_base_dataset() -> pd.DataFrame:
    """读取并整理 V3 主数据。"""
    if not BASE_DATASET_PATH.exists():
        raise RuntimeError(f"没有找到 {BASE_DATASET_PATH}")

    df = read_csv_auto(BASE_DATASET_PATH)
    df.columns = make_unique_columns(df.columns)
    df = normalize_code_column(df)

    if "年份" not in df.columns:
        raise ValueError("firm_year_dataset_v3.csv 中没有“年份”字段。")

    if TARGET_COL not in df.columns:
        raise ValueError(f"firm_year_dataset_v3.csv 中没有标签字段：{TARGET_COL}")

    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    df = df.dropna(subset=["股票代码", "年份", TARGET_COL]).copy()
    df["年份"] = df["年份"].astype(int)
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    df = df[df["年份"].between(2010, 2023)].copy()

    return df


def get_base_keys(base_df: pd.DataFrame) -> pd.DataFrame:
    """获取企业-年份键。"""
    return base_df[["股票代码", "年份"]].drop_duplicates().copy()


# ============================================================
# MD&A 候选段落处理
# ============================================================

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
    chunk["段落长度"] = safe_numeric(chunk["段落长度"]).fillna(
        chunk["段落文本"].str.len()
    )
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


def add_seeded_random_score(chunk: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    加入带 seed 的 random Top-k 分数。

    与原 19 脚本不同：
    原逻辑只使用 股票代码 + 年份 + 段落编号；
    这里额外加入 seed，使不同 seed 生成不同 random 排序。
    """
    hash_input = (
        str(seed)
        + "_"
        + chunk["股票代码"].astype(str)
        + "_"
        + chunk["年份"].astype(str)
        + "_"
        + chunk["段落编号"].astype(str)
    )

    hashed = pd.util.hash_pandas_object(hash_input, index=False).astype("uint64")
    chunk["ms_random_score"] = hashed / np.iinfo(np.uint64).max

    return chunk


def take_topn_in_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """每个 chunk 内按 seeded random score 选每个企业-年份 TopN。"""
    keep_cols = [
        "股票代码",
        "年份",
        "段落编号",
        "段落长度",
        "风险词数量",
        "风险词密度",
        "文本风险类别命中总数",
        "ms_random_score",
    ]

    for risk_type in RISK_TERMS:
        keep_cols.append(f"{risk_type}_文本命中数")

    keep_cols = [col for col in keep_cols if col in chunk.columns]

    sub = (
        chunk[keep_cols]
        .sort_values(
            ["股票代码", "年份", "ms_random_score"],
            ascending=[True, True, False],
        )
        .groupby(["股票代码", "年份"], as_index=False)
        .head(TOP_N_KEEP)
        .copy()
    )

    sub["用于排序的分数"] = sub["ms_random_score"]

    return sub


def finalize_top_paragraphs(top_all: pd.DataFrame) -> pd.DataFrame:
    """跨 chunk 再次选每个企业-年份 TopN。"""
    top_all = top_all.sort_values(
        ["股票代码", "年份", "用于排序的分数"],
        ascending=[True, True, False],
    )

    top_all["rank"] = (
        top_all
        .groupby(["股票代码", "年份"])
        .cumcount()
        + 1
    )

    top_all = top_all[top_all["rank"] <= TOP_N_KEEP].copy()

    return top_all


def aggregate_random_features(
    top_df: pd.DataFrame,
    base_keys: pd.DataFrame,
) -> pd.DataFrame:
    """聚合 seeded random Top-k 特征。"""
    feature_frames = []

    for top_k in [3, 5, 10]:
        sub = top_df[top_df["rank"] <= top_k].copy()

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
            f"{RANDOM_PREFIX}_top{top_k}_{col}_{stat}"
            for col, stat in agg.columns
        ]

        agg = agg.reset_index()

        count_df = (
            sub.groupby(group_cols)
            .size()
            .reset_index(name=f"{RANDOM_PREFIX}_top{top_k}_段落数")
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


def build_random_features_for_seed(
    seed: int,
    base_keys: pd.DataFrame,
) -> pd.DataFrame:
    """针对一个 seed 生成 random Top-k 特征。"""
    if not MDA_CANDIDATE_PATH.exists():
        raise RuntimeError(f"没有找到 {MDA_CANDIDATE_PATH}")

    top_chunks = []
    total_rows = 0
    kept_rows = 0

    reader = pd.read_csv(
        MDA_CANDIDATE_PATH,
        encoding="utf-8-sig",
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    print()
    print(f"开始生成 seed={seed} 的 random Top-k 特征...")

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
            print(f"seed={seed}, chunk {chunk_id}: 无匹配样本，跳过")
            continue

        chunk = count_risk_terms(chunk)
        chunk = add_seeded_random_score(chunk, seed=seed)

        top_sub = take_topn_in_chunk(chunk)
        top_chunks.append(top_sub)

        kept_rows += len(top_sub)

        print(
            f"seed={seed}, chunk {chunk_id}: "
            f"原始累计 {total_rows:,} 行，"
            f"当前保留 {len(top_sub):,} 行，"
            f"累计候选Top行 {kept_rows:,}"
        )

    if not top_chunks:
        raise RuntimeError(f"seed={seed} 没有生成任何 random Top-k 段落。")

    top_all = pd.concat(top_chunks, ignore_index=True)
    top_all = finalize_top_paragraphs(top_all)

    print(f"seed={seed} 最终 Top 段落: {top_all.shape}")

    features = aggregate_random_features(
        top_df=top_all,
        base_keys=base_keys,
    )

    return features


# ============================================================
# 特征组拆分与模型评估
# ============================================================

def get_candidate_numeric_cols(df: pd.DataFrame) -> list[str]:
    """获取候选数值特征列。"""
    exclude_cols = {
        TARGET_COL,
        "股票代码",
        "证券代码",
        "年份",
        "统计截止日期",
        "会计年度",
        "执行日期",
        "变动公布日期",
        "事件年份",
    }

    exclude_keywords = [
        "简称",
        "名称",
        "中文全称",
        "主营业务",
        "统一社会信用代码",
        "路径",
        "文本",
        "公告内容",
        "变动原因",
        "行业代码C",
        "行业名称C",
        "行业代码D",
        "行业名称D",
        "_non_guided_mda_key_matched",
    ]

    candidate_cols = []

    for col in df.columns:
        if col in exclude_cols:
            continue

        if any(keyword in col for keyword in exclude_keywords):
            continue

        if is_numeric_usable(df, col):
            candidate_cols.append(col)

    return candidate_cols


def split_feature_groups(df: pd.DataFrame) -> dict:
    """拆分多随机种子稳健性实验所需特征组。"""
    candidate_cols = get_candidate_numeric_cols(df)

    tone_keywords = [
        "年报",
        "LM",
        "台大",
        "TONE",
        "Tone",
        "tone",
        "annual_tone",
    ]

    news_keywords = [
        "新闻",
        "网络",
        "报刊",
        "情感",
        "原创",
        "标题提及",
        "正文提及",
        "媒体",
        "no_news",
    ]

    original_mda_keywords = [
        "MD&A",
        "MDA",
        "mda",
        "正面词汇",
        "负面词汇",
        "文字数量",
        "词汇数量",
        "句子数量",
        "经营分析",
    ]

    guided_mda_cols = [
        col for col in candidate_cols
        if (
            col.startswith("fg_mda_")
            or col.startswith("_fg_mda")
            or "财务引导" in col
        )
    ]

    random_mda_cols = [
        col for col in candidate_cols
        if col.startswith(f"{RANDOM_PREFIX}_")
    ]

    all_topk_cols = set(guided_mda_cols + random_mda_cols)

    tone_cols = [
        col for col in candidate_cols
        if any(keyword in col for keyword in tone_keywords)
        and col not in all_topk_cols
    ]

    news_cols = [
        col for col in candidate_cols
        if any(keyword in col for keyword in news_keywords)
        and col not in all_topk_cols
    ]

    original_mda_cols = [
        col for col in candidate_cols
        if any(keyword in col for keyword in original_mda_keywords)
        and col not in all_topk_cols
        and col not in tone_cols
        and col not in news_cols
    ]

    used_cols = set(
        tone_cols
        + news_cols
        + original_mda_cols
        + guided_mda_cols
        + random_mda_cols
    )

    financial_cols = [
        col for col in candidate_cols
        if col not in used_cols
    ]

    groups = {
        "财务 only": financial_cols,

        "财务 + random MD&A Top-k": (
            financial_cols + random_mda_cols
        ),

        "财务 + random MD&A Top-k + 新闻舆情": (
            financial_cols + random_mda_cols + news_cols
        ),

        "财务 + financial-state-guided MD&A Top-k": (
            financial_cols + guided_mda_cols
        ),

        "财务 + financial-state-guided MD&A Top-k + 新闻舆情": (
            financial_cols + guided_mda_cols + news_cols
        ),
    }

    groups = {
        name: deduplicate_keep_order(cols)
        for name, cols in groups.items()
        if len(cols) > 0
    }

    return groups


def build_hgb_model() -> Pipeline:
    """构造 HGB 主模型。"""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=42,
        )),
    ])


def topk_recall(y_true: np.ndarray, y_prob: np.ndarray, top_ratio: float) -> float:
    """计算 Top-k Recall。"""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    positives = y_true.sum()

    if positives == 0:
        return np.nan

    k = max(1, int(len(y_true) * top_ratio))
    top_idx = np.argsort(-y_prob)[:k]

    return float(y_true[top_idx].sum() / positives)


def evaluate_model(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """计算评估指标。"""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    y_pred = (y_prob >= 0.5).astype(int)

    result = {}

    if len(np.unique(y_true)) >= 2:
        result["AUC"] = roc_auc_score(y_true, y_prob)
        result["PR_AUC"] = average_precision_score(y_true, y_prob)
    else:
        result["AUC"] = np.nan
        result["PR_AUC"] = np.nan

    result["Precision"] = precision_score(y_true, y_pred, zero_division=0)
    result["Recall"] = recall_score(y_true, y_pred, zero_division=0)
    result["F1"] = f1_score(y_true, y_pred, zero_division=0)
    result["Top5%Recall"] = topk_recall(y_true, y_prob, top_ratio=0.05)
    result["Top10%Recall"] = topk_recall(y_true, y_prob, top_ratio=0.10)

    return result


def train_feature_group(
    df: pd.DataFrame,
    group_name: str,
    cols: list[str],
    seed: int | str,
) -> dict:
    """训练并评估一个特征组。"""
    train_df = df[df["年份"].between(TRAIN_START, TRAIN_END)].copy()
    test_df = df[df["年份"].between(TEST_START, TEST_END)].copy()

    cols = [col for col in cols if col in df.columns]

    x_train = to_numeric_frame(train_df, cols)
    y_train = train_df[TARGET_COL].values

    x_test = to_numeric_frame(test_df, cols)
    y_test = test_df[TARGET_COL].values

    valid_cols = [
        col for col in x_train.columns
        if x_train[col].notna().sum() > 0
    ]

    if not valid_cols:
        raise RuntimeError(f"特征组为空：{group_name}")

    x_train = x_train[valid_cols]
    x_test = x_test[valid_cols]

    print(f"训练: seed={seed} | {group_name} | 特征数={len(valid_cols)}")

    model = build_hgb_model()
    model.fit(x_train, y_train)
    y_prob = model.predict_proba(x_test)[:, 1]

    metrics = evaluate_model(y_test, y_prob)

    row = {
        "seed": seed,
        "特征组": group_name,
        "模型": "HistGradientBoosting",
        "特征数": len(valid_cols),
        "训练样本数": len(train_df),
        "测试样本数": len(test_df),
        "训练正样本数": int(y_train.sum()),
        "测试正样本数": int(y_test.sum()),
        "测试正样本比例": float(np.mean(y_test)),
        "随机PR_AUC基准": float(np.mean(y_test)),
    }

    row.update(metrics)

    return row


# ============================================================
# 汇总输出
# ============================================================

METRIC_COLS = [
    "AUC",
    "PR_AUC",
    "Top5%Recall",
    "Top10%Recall",
]


def build_multiseed_summary(results: pd.DataFrame) -> pd.DataFrame:
    """汇总各特征组 mean/std/min/max。"""
    rows = []

    for group_name, sub in results.groupby("特征组"):
        for metric in METRIC_COLS:
            values = pd.to_numeric(sub[metric], errors="coerce").dropna()

            rows.append({
                "特征组": group_name,
                "指标": metric,
                "mean": float(values.mean()) if len(values) > 0 else np.nan,
                "std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                "min": float(values.min()) if len(values) > 0 else np.nan,
                "max": float(values.max()) if len(values) > 0 else np.nan,
                "n": int(len(values)),
            })

    return pd.DataFrame(rows)


def build_delta_tables(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """构建 random vs guided 的逐 seed 差值表和汇总表。"""
    guided_no_news = results[
        results["特征组"] == "财务 + financial-state-guided MD&A Top-k"
    ].copy()

    guided_with_news = results[
        results["特征组"] == "财务 + financial-state-guided MD&A Top-k + 新闻舆情"
    ].copy()

    if guided_no_news.empty or guided_with_news.empty:
        raise RuntimeError("没有找到 financial-state-guided 参考结果。")

    guided_no_news_row = guided_no_news.iloc[0]
    guided_with_news_row = guided_with_news.iloc[0]

    random_no_news = results[
        results["特征组"] == "财务 + random MD&A Top-k"
    ].copy()

    random_with_news = results[
        results["特征组"] == "财务 + random MD&A Top-k + 新闻舆情"
    ].copy()

    rows = []

    for _, row in random_no_news.iterrows():
        for metric in METRIC_COLS:
            rows.append({
                "对照场景": "不含新闻舆情",
                "seed": row["seed"],
                "指标": metric,
                "random_value": row[metric],
                "guided_value": guided_no_news_row[metric],
                "guided_minus_random": guided_no_news_row[metric] - row[metric],
            })

    for _, row in random_with_news.iterrows():
        for metric in METRIC_COLS:
            rows.append({
                "对照场景": "含新闻舆情",
                "seed": row["seed"],
                "指标": metric,
                "random_value": row[metric],
                "guided_value": guided_with_news_row[metric],
                "guided_minus_random": guided_with_news_row[metric] - row[metric],
            })

    delta = pd.DataFrame(rows)

    summary_rows = []

    for (scenario, metric), sub in delta.groupby(["对照场景", "指标"]):
        diff = pd.to_numeric(sub["guided_minus_random"], errors="coerce").dropna()

        summary_rows.append({
            "对照场景": scenario,
            "指标": metric,
            "guided_minus_random_mean": float(diff.mean()),
            "guided_minus_random_std": float(diff.std(ddof=1)) if len(diff) > 1 else np.nan,
            "guided_minus_random_min": float(diff.min()),
            "guided_minus_random_max": float(diff.max()),
            "guided优于random的seed数": int((diff > 0).sum()),
            "总seed数": int(len(diff)),
            "guided优于random的比例": float((diff > 0).mean()),
        })

    delta_summary = pd.DataFrame(summary_rows)

    return delta, delta_summary


def df_to_markdown(df: pd.DataFrame) -> str:
    """DataFrame 转 Markdown。"""
    if df is None or df.empty:
        return "（无数据）"

    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def round_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """展示用保留四位小数。"""
    out = df.copy()

    for col in out.columns:
        if col not in ["seed", "特征组", "模型", "指标", "对照场景"]:
            if pd.api.types.is_numeric_dtype(out[col]):
                out[col] = pd.to_numeric(out[col], errors="coerce").round(4)

    return out


def write_markdown_report(
    results: pd.DataFrame,
    summary: pd.DataFrame,
    delta: pd.DataFrame,
    delta_summary: pd.DataFrame,
) -> None:
    """写出 Markdown 稳健性报告。"""
    lines = []

    lines.append("# Random Top-k Multi-seed Robustness Test")
    lines.append("")

    lines.append("## Experimental Setting")
    lines.append("")
    lines.append(f"- Training years: {TRAIN_START}-{TRAIN_END}")
    lines.append(f"- Test years: {TEST_START}-{TEST_END}")
    lines.append(f"- Random seeds: {RANDOM_SEEDS}")
    lines.append(f"- Top-k paragraphs: {TOP_N_KEEP}")
    lines.append("- Model: HistGradientBoosting")
    lines.append("")

    lines.append("## Full Results")
    lines.append("")
    full_show_cols = [
        "seed",
        "特征组",
        "特征数",
        "AUC",
        "PR_AUC",
        "Top5%Recall",
        "Top10%Recall",
    ]
    full_show_cols = [col for col in full_show_cols if col in results.columns]
    lines.append(df_to_markdown(round_for_display(results[full_show_cols])))
    lines.append("")

    lines.append("## Multi-seed Summary")
    lines.append("")
    lines.append(df_to_markdown(round_for_display(summary)))
    lines.append("")

    lines.append("## Guided vs Random Delta Summary")
    lines.append("")
    lines.append(df_to_markdown(round_for_display(delta_summary)))
    lines.append("")

    lines.append("## Suggested Interpretation")
    lines.append("")
    lines.append(
        "If financial-state-guided Top-k consistently achieves higher PR-AUC "
        "and Top5% Recall than random Top-k across seeds, the superiority of "
        "the guided strategy is less likely to be caused by a single weak random seed."
    )
    lines.append("")
    lines.append(
        "For rare-event corporate distress early warning, PR-AUC and Top5% Recall "
        "should be emphasized more than accuracy."
    )

    OUT_MARKDOWN_PATH.write_text("\n".join(lines), encoding="utf-8-sig")


# ============================================================
# 主函数
# ============================================================

def main() -> None:
    base_df = prepare_base_dataset()
    base_keys = get_base_keys(base_df)

    print("V3 数据集规模:", base_df.shape)
    print("年份范围:", base_df["年份"].min(), "-", base_df["年份"].max())
    print("标签分布:")
    print(base_df[TARGET_COL].value_counts())

    train_df = base_df[base_df["年份"].between(TRAIN_START, TRAIN_END)].copy()
    test_df = base_df[base_df["年份"].between(TEST_START, TEST_END)].copy()

    print()
    print("训练集:", train_df.shape)
    print("测试集:", test_df.shape)
    print("训练正样本:", int(train_df[TARGET_COL].sum()))
    print("测试正样本:", int(test_df[TARGET_COL].sum()))

    all_rows = []

    # ========================================================
    # 1. 先训练固定参考组：财务 only 与 financial-state-guided
    # ========================================================
    print()
    print("训练固定参考组...")

    reference_groups = split_feature_groups(base_df)

    for group_name in [
        "财务 only",
        "财务 + financial-state-guided MD&A Top-k",
        "财务 + financial-state-guided MD&A Top-k + 新闻舆情",
    ]:
        if group_name not in reference_groups:
            raise RuntimeError(f"缺少参考特征组：{group_name}")

        row = train_feature_group(
            df=base_df,
            group_name=group_name,
            cols=reference_groups[group_name],
            seed="reference",
        )
        all_rows.append(row)

    # ========================================================
    # 2. 多 seed 生成 random Top-k 并训练
    # ========================================================
    for seed in RANDOM_SEEDS:
        random_features = build_random_features_for_seed(
            seed=seed,
            base_keys=base_keys,
        )

        random_feature_cols = [
            col for col in random_features.columns
            if col not in ["股票代码", "年份"]
        ]

        seed_df = base_df.merge(
            random_features,
            on=["股票代码", "年份"],
            how="left",
        )

        for col in random_feature_cols:
            seed_df[col] = pd.to_numeric(seed_df[col], errors="coerce").fillna(0)

        feature_groups = split_feature_groups(seed_df)

        for group_name in [
            "财务 + random MD&A Top-k",
            "财务 + random MD&A Top-k + 新闻舆情",
        ]:
            if group_name not in feature_groups:
                raise RuntimeError(f"seed={seed} 缺少特征组：{group_name}")

            row = train_feature_group(
                df=seed_df,
                group_name=group_name,
                cols=feature_groups[group_name],
                seed=seed,
            )
            all_rows.append(row)

    # ========================================================
    # 3. 输出结果
    # ========================================================
    results = pd.DataFrame(all_rows)
    save_csv(results, OUT_RESULT_PATH)

    summary = build_multiseed_summary(results)
    save_csv(summary, OUT_SUMMARY_PATH)

    delta, delta_summary = build_delta_tables(results)
    save_csv(delta, OUT_DELTA_PATH)
    save_csv(delta_summary, OUT_DELTA_SUMMARY_PATH)

    write_markdown_report(
        results=results,
        summary=summary,
        delta=delta,
        delta_summary=delta_summary,
    )

    print()
    print("已输出:")
    print(OUT_RESULT_PATH)
    print(OUT_SUMMARY_PATH)
    print(OUT_DELTA_PATH)
    print(OUT_DELTA_SUMMARY_PATH)
    print(OUT_MARKDOWN_PATH)

    print()
    print("Guided vs Random Delta Summary:")
    print(round_for_display(delta_summary))


if __name__ == "__main__":
    main()