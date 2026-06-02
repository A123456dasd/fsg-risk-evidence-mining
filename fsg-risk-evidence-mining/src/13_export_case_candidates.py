"""
自动导出企业财务困境预测案例候选样本。

目的：
1. 从测试集 2021–2023 中筛选适合论文案例分析的公司-年份样本；
2. 比较财务 only 模型和全部多源特征模型的预测概率；
3. 导出真实正样本高风险预测案例、多源增益案例、假阳性案例、漏判案例；
4. 导出候选案例对应的财务状态引导 MD&A Top-k 风险段落。

输入：
1. data/processed/firm_year_dataset_v3.csv
2. data/processed/mda_financial_guided_top_paragraphs.csv
3. data/processed/risk_events_special_treatment.csv

输出：
1. outputs/reports/case_candidate_all_test_predictions.csv
2. outputs/reports/case_candidates_true_positive_high_risk.csv
3. outputs/reports/case_candidates_multisource_gain.csv
4. outputs/reports/case_candidates_false_positive_high_risk.csv
5. outputs/reports/case_candidates_false_negative_low_score.csv
6. outputs/reports/case_candidates_selected_union.csv
7. outputs/reports/case_candidates_top_mda_paragraphs.csv
8. outputs/reports/case_export_summary.csv
"""

import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier

from utils import (
    PROCESSED_DIR,
    REPORT_DIR,
    read_csv_auto,
    save_csv,
    normalize_code_column,
)

warnings.filterwarnings("ignore")


TARGET_COL = "risk_label_next_year"

DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v3.csv"
TOP_PARAGRAPH_PATH = PROCESSED_DIR / "mda_financial_guided_top_paragraphs.csv"
RISK_EVENT_PATH = PROCESSED_DIR / "risk_events_special_treatment.csv"

OUT_ALL_PRED_PATH = REPORT_DIR / "case_candidate_all_test_predictions.csv"
OUT_TRUE_POSITIVE_PATH = REPORT_DIR / "case_candidates_true_positive_high_risk.csv"
OUT_GAIN_PATH = REPORT_DIR / "case_candidates_multisource_gain.csv"
OUT_FALSE_POSITIVE_PATH = REPORT_DIR / "case_candidates_false_positive_high_risk.csv"
OUT_FALSE_NEGATIVE_PATH = REPORT_DIR / "case_candidates_false_negative_low_score.csv"
OUT_SELECTED_UNION_PATH = REPORT_DIR / "case_candidates_selected_union.csv"
OUT_TOP_PARAGRAPH_PATH = REPORT_DIR / "case_candidates_top_mda_paragraphs.csv"
OUT_SUMMARY_PATH = REPORT_DIR / "case_export_summary.csv"

TRAIN_START = 2010
TRAIN_END = 2020
TEST_START = 2021
TEST_END = 2023

TOP_N_TRUE_POSITIVE = 30
TOP_N_GAIN = 30
TOP_N_FALSE_POSITIVE = 20
TOP_N_FALSE_NEGATIVE = 20


FINANCIAL_WEAKNESS_RULES = {
    "偿债压力": {
        "low": ["流动比率", "速动比率", "现金比率", "利息保障倍数"],
        "high": ["资产负债率", "权益乘数", "短期借款", "长期借款", "负债合计"],
    },
    "盈利压力": {
        "low": ["ROA", "ROE", "营业毛利率", "营业利润率", "营业净利率", "净利润"],
        "high": ["总营业成本率", "销售费用率", "管理费用率", "财务费用率", "资产减值损失"],
    },
    "现金流压力": {
        "low": ["经营活动产生的现金流量净额", "净利润现金净含量", "企业自由现金流"],
        "high": ["经营活动现金流出小计", "筹资活动现金流出小计"],
    },
    "经营效率压力": {
        "low": ["应收账款周转率", "存货周转率", "总资产周转率", "流动资产周转率"],
        "high": ["应收账款周转天数", "存货周转天数", "营业周期"],
    },
}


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


def to_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """将指定列转成数值型。"""
    out = df[cols].copy()

    for col in out.columns:
        out[col] = safe_numeric(out[col])

    return out


def is_numeric_usable(df: pd.DataFrame, col: str) -> bool:
    """判断某列是否能作为数值特征。"""
    if col not in df.columns:
        return False

    return safe_numeric(df[col]).notna().sum() > 0


def deduplicate_keep_order(cols: list[str]) -> list[str]:
    """保留顺序去重。"""
    seen = set()
    result = []

    for col in cols:
        if col not in seen:
            result.append(col)
            seen.add(col)

    return result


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
    ]

    cols = []

    for col in df.columns:
        if col in exclude_cols:
            continue

        if any(keyword in col for keyword in exclude_keywords):
            continue

        if is_numeric_usable(df, col):
            cols.append(col)

    return cols


def split_feature_groups(df: pd.DataFrame) -> dict:
    """拆分财务 only 和全部多源特征。"""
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

    mda_keywords = [
        "MD&A",
        "MDA",
        "mda",
        "fg_mda",
        "_fg_mda",
        "财务引导",
        "正面词汇",
        "负面词汇",
        "文字数量",
        "词汇数量",
        "句子数量",
        "经营分析",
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

    non_financial_cols = [
        col for col in candidate_cols
        if (
            any(keyword in col for keyword in tone_keywords)
            or any(keyword in col for keyword in mda_keywords)
            or any(keyword in col for keyword in news_keywords)
        )
    ]

    financial_cols = [
        col for col in candidate_cols
        if col not in non_financial_cols
    ]

    all_multi_source_cols = candidate_cols

    return {
        "financial": deduplicate_keep_order(financial_cols),
        "all_multi_source": deduplicate_keep_order(all_multi_source_cols),
    }


def build_model() -> Pipeline:
    """构建案例导出用的 HGB 模型。"""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=42,
        )),
    ])


def fit_predict_probability(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
) -> np.ndarray:
    """训练模型并返回测试集预测概率。"""
    valid_cols = [
        col for col in cols
        if col in train_df.columns and safe_numeric(train_df[col]).notna().sum() > 0
    ]

    if not valid_cols:
        raise RuntimeError("没有可用特征列。")

    x_train = to_numeric_frame(train_df, valid_cols)
    y_train = train_df[TARGET_COL].values

    x_test = to_numeric_frame(test_df, valid_cols)

    model = build_model()
    model.fit(x_train, y_train)

    return model.predict_proba(x_test)[:, 1]


def find_existing_cols(df: pd.DataFrame, keywords: list[str]) -> list[str]:
    """根据关键词匹配实际字段名。"""
    matched = []

    for col in df.columns:
        for keyword in keywords:
            if keyword in col:
                matched.append(col)
                break

    return list(dict.fromkeys(matched))


def add_financial_weakness_labels(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
) -> pd.DataFrame:
    """根据训练集分位数，为测试样本添加财务弱项标签。"""
    out = df.copy()

    full_df = pd.concat([train_df, df], ignore_index=True)
    train_mask = full_df["年份"].between(TRAIN_START, TRAIN_END)

    weakness_label_list = []

    for idx, row in out.iterrows():
        labels = []

        for weakness_name, rules in FINANCIAL_WEAKNESS_RULES.items():
            weak_hits = 0
            total_rules = 0

            low_cols = find_existing_cols(full_df, rules.get("low", []))
            for col in low_cols:
                values = safe_numeric(full_df[col])
                threshold = values[train_mask].quantile(0.30)

                if pd.isna(threshold):
                    continue

                total_rules += 1
                value = pd.to_numeric(row.get(col), errors="coerce")

                if pd.notna(value) and value <= threshold:
                    weak_hits += 1

            high_cols = find_existing_cols(full_df, rules.get("high", []))
            for col in high_cols:
                values = safe_numeric(full_df[col])
                threshold = values[train_mask].quantile(0.70)

                if pd.isna(threshold):
                    continue

                total_rules += 1
                value = pd.to_numeric(row.get(col), errors="coerce")

                if pd.notna(value) and value >= threshold:
                    weak_hits += 1

            if total_rules > 0 and weak_hits > 0:
                labels.append(f"{weakness_name}({weak_hits}/{total_rules})")

        weakness_label_list.append("；".join(labels) if labels else "未识别明显财务弱项")

    out["财务弱项标签"] = weakness_label_list

    return out


def prepare_risk_events() -> pd.DataFrame:
    """整理真实风险事件信息，用于案例解释。"""
    if not RISK_EVENT_PATH.exists():
        return pd.DataFrame(columns=["股票代码", "年份"])

    events = read_csv_auto(RISK_EVENT_PATH)
    events = normalize_code_column(events)

    if "事件年份" not in events.columns:
        return pd.DataFrame(columns=["股票代码", "年份"])

    events["事件年份"] = pd.to_numeric(events["事件年份"], errors="coerce")
    events = events.dropna(subset=["股票代码", "事件年份"]).copy()
    events["事件年份"] = events["事件年份"].astype(int)

    events["年份"] = events["事件年份"] - 1

    keep_cols = [
        "股票代码",
        "年份",
        "事件年份",
        "变动前的证券简称",
        "变动后的证券简称",
        "变动类型",
        "变动原因",
        "变动公告内容",
    ]

    keep_cols = [col for col in keep_cols if col in events.columns]

    events = events[keep_cols].copy()

    agg_dict = {}

    for col in events.columns:
        if col in ["股票代码", "年份"]:
            continue

        if col == "事件年份":
            agg_dict[col] = "min"
        else:
            agg_dict[col] = lambda x: "；".join(
                str(v) for v in x.dropna().astype(str).unique()[:3]
            )

    events = events.groupby(["股票代码", "年份"], as_index=False).agg(agg_dict)

    return events


def select_existing_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """筛选实际存在的字段。"""
    return [col for col in cols if col in df.columns]


def add_case_type(df: pd.DataFrame, case_type: str) -> pd.DataFrame:
    """添加案例类型。"""
    out = df.copy()
    out["案例类型"] = case_type
    return out


def load_top_paragraphs_for_cases(selected: pd.DataFrame) -> pd.DataFrame:
    """读取候选案例对应的 Top-k MD&A 风险段落。"""
    if not TOP_PARAGRAPH_PATH.exists():
        return pd.DataFrame()

    keys = selected[["股票代码", "年份", "案例类型"]].drop_duplicates().copy()

    top_para = read_csv_auto(TOP_PARAGRAPH_PATH)
    top_para = normalize_code_column(top_para)

    top_para["年份"] = pd.to_numeric(top_para["年份"], errors="coerce")
    top_para = top_para.dropna(subset=["股票代码", "年份"]).copy()
    top_para["年份"] = top_para["年份"].astype(int)

    merged = top_para.merge(keys, on=["股票代码", "年份"], how="inner")

    if "rank" in merged.columns:
        merged = merged.sort_values(["案例类型", "股票代码", "年份", "rank"])

    return merged


def main() -> None:
    if not DATASET_PATH.exists():
        raise RuntimeError(f"没有找到 {DATASET_PATH}，请先生成 firm_year_dataset_v3.csv")

    df = read_csv_auto(DATASET_PATH)
    df.columns = make_unique_columns(df.columns)
    df = normalize_code_column(df)

    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    df = df.dropna(subset=["股票代码", "年份", TARGET_COL]).copy()
    df["年份"] = df["年份"].astype(int)
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    df = df[df["年份"].between(2010, 2023)].copy()

    train_df = df[df["年份"].between(TRAIN_START, TRAIN_END)].copy()
    test_df = df[df["年份"].between(TEST_START, TEST_END)].copy()

    feature_groups = split_feature_groups(df)

    print("训练财务 only 模型...")
    test_df["pred_prob_financial_only"] = fit_predict_probability(
        train_df,
        test_df,
        feature_groups["financial"],
    )

    print("训练全部多源特征模型...")
    test_df["pred_prob_all_multi_source"] = fit_predict_probability(
        train_df,
        test_df,
        feature_groups["all_multi_source"],
    )

    test_df["pred_prob_gain"] = (
        test_df["pred_prob_all_multi_source"]
        - test_df["pred_prob_financial_only"]
    )

    test_df = test_df.sort_values(
        "pred_prob_all_multi_source",
        ascending=False,
    ).copy()

    test_df["risk_rank_all_multi_source"] = np.arange(1, len(test_df) + 1)
    test_df["risk_percentile_all_multi_source"] = (
        test_df["risk_rank_all_multi_source"] / len(test_df)
    )

    train_df_for_weakness = train_df.copy()
    test_df = add_financial_weakness_labels(test_df, train_df_for_weakness)

    events = prepare_risk_events()
    if not events.empty:
        test_df = test_df.merge(events, on=["股票代码", "年份"], how="left")

    evidence_cols = [
        "股票代码",
        "股票简称",
        "行业名称",
        "年份",
        "事件年份",
        TARGET_COL,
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

    evidence_cols = select_existing_cols(test_df, evidence_cols)

    all_predictions = test_df[evidence_cols].copy()
    save_csv(all_predictions, OUT_ALL_PRED_PATH)

    true_positive = test_df[test_df[TARGET_COL] == 1].copy()
    false_positive = test_df[test_df[TARGET_COL] == 0].copy()

    tp_high_risk = (
        true_positive
        .sort_values("pred_prob_all_multi_source", ascending=False)
        .head(TOP_N_TRUE_POSITIVE)
    )
    tp_high_risk = add_case_type(tp_high_risk, "真实正样本_多源模型高风险预测")

    multisource_gain = (
        true_positive
        .sort_values(["pred_prob_gain", "pred_prob_all_multi_source"], ascending=False)
        .head(TOP_N_GAIN)
    )
    multisource_gain = add_case_type(multisource_gain, "真实正样本_多源相对财务only提升明显")

    fp_high_risk = (
        false_positive
        .sort_values("pred_prob_all_multi_source", ascending=False)
        .head(TOP_N_FALSE_POSITIVE)
    )
    fp_high_risk = add_case_type(fp_high_risk, "假阳性_模型认为高风险但未发生ST")

    fn_low_score = (
        true_positive
        .sort_values("pred_prob_all_multi_source", ascending=True)
        .head(TOP_N_FALSE_NEGATIVE)
    )
    fn_low_score = add_case_type(fn_low_score, "漏判_真实风险但模型低分")

    save_csv(tp_high_risk[evidence_cols + ["案例类型"]], OUT_TRUE_POSITIVE_PATH)
    save_csv(multisource_gain[evidence_cols + ["案例类型"]], OUT_GAIN_PATH)
    save_csv(fp_high_risk[evidence_cols + ["案例类型"]], OUT_FALSE_POSITIVE_PATH)
    save_csv(fn_low_score[evidence_cols + ["案例类型"]], OUT_FALSE_NEGATIVE_PATH)

    selected_union = pd.concat(
        [tp_high_risk, multisource_gain, fp_high_risk, fn_low_score],
        ignore_index=True,
    )

    selected_union = selected_union.drop_duplicates(["股票代码", "年份", "案例类型"])

    save_csv(selected_union[evidence_cols + ["案例类型"]], OUT_SELECTED_UNION_PATH)

    top_paragraphs = load_top_paragraphs_for_cases(selected_union)

    if not top_paragraphs.empty:
        save_csv(top_paragraphs, OUT_TOP_PARAGRAPH_PATH)

    summary = pd.DataFrame({
        "项目": [
            "测试集样本数",
            "测试集正样本数",
            "测试集负样本数",
            "财务only特征数",
            "全部多源特征数",
            "导出真实正样本高风险案例数",
            "导出多源提升明显案例数",
            "导出假阳性案例数",
            "导出漏判案例数",
            "导出候选案例去重后行数",
            "导出Top段落行数",
        ],
        "数值": [
            len(test_df),
            int((test_df[TARGET_COL] == 1).sum()),
            int((test_df[TARGET_COL] == 0).sum()),
            len(feature_groups["financial"]),
            len(feature_groups["all_multi_source"]),
            len(tp_high_risk),
            len(multisource_gain),
            len(fp_high_risk),
            len(fn_low_score),
            len(selected_union),
            len(top_paragraphs) if not top_paragraphs.empty else 0,
        ],
    })

    save_csv(summary, OUT_SUMMARY_PATH)

    print()
    print("已输出:")
    print(OUT_ALL_PRED_PATH)
    print(OUT_TRUE_POSITIVE_PATH)
    print(OUT_GAIN_PATH)
    print(OUT_FALSE_POSITIVE_PATH)
    print(OUT_FALSE_NEGATIVE_PATH)
    print(OUT_SELECTED_UNION_PATH)
    print(OUT_TOP_PARAGRAPH_PATH)
    print(OUT_SUMMARY_PATH)

    print()
    print("摘要:")
    print(summary)


if __name__ == "__main__":
    main()