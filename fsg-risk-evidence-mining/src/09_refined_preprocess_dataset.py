import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from utils import (
    PROCESSED_DIR,
    REPORT_DIR,
    read_csv_auto,
    save_csv,
    normalize_code_column,
)


TARGET_COL = "risk_label_next_year"

TRAIN_START = 2010
TRAIN_END = 2020
TEST_START = 2021
TEST_END = 2023

MISSING_INDICATOR_THRESHOLD = 0.20

WINSOR_LOWER_Q = 0.01
WINSOR_UPPER_Q = 0.99


# 必须保留的标识字段
ID_COLS = [
    "股票代码",
    "年份",
    TARGET_COL,
]

# 保留作描述/分组用，但不一定进入模型的元信息字段
KEEP_META_COLS = [
    "股票代码",
    "年份",
    TARGET_COL,
    "股票简称",
    "行业代码",
    "行业名称",
]

# 明确删除：这些字段缺失率高、口径不稳定，或第一版不适合作核心变量
# 注意：这里不再机械删除资产负债率、ROA、ROE、流动比率等核心财务指标
DROP_EXACT_COLS = [
    "租赁负债",
    "信用减值损失",
    "研发费用",
    "其中：利息费用(财务费用)",
    "长期应付款",
    "应付债券",
    "是否金融行业",
    "_annual_priority",
]

# 明显不进入模型的字段关键词
DROP_KEYWORDS = [
    "路径",
    "文本路径",
    "原文",
    "文本内容",
    "公告内容",
    "变动原因",
    "中文全称",
    "主营业务",
    "统一社会信用代码",
    "上市公司ID",
    "证券ID",
    "行业代码C",
    "行业名称C",
    "行业代码D",
    "行业名称D",
    "统计截止日期",
    "会计年度",
    "执行日期",
    "变动公布日期",
    "经营分析时间",
    "经营分析日期",
    "首次上市日期",
]

# 这些缺失模态标记字段必须保留
PROTECTED_FEATURE_COLS = [
    "annual_tone_missing",
    "mda_missing",
    "no_news",
]


def make_unique_columns(columns):
    """防止合并后出现重复列名。"""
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


def is_drop_exact_col(col):
    """
    判断是否属于明确删除字段。
    兼容合并后出现的 字段名_1、字段名_2 等情况。
    """
    for bad in DROP_EXACT_COLS:
        if col == bad or col.startswith(f"{bad}_"):
            return True
    return False


def should_drop_by_keyword(col):
    """是否因为字段名明显不适合建模而删除。"""
    if col in KEEP_META_COLS:
        return False

    if col in PROTECTED_FEATURE_COLS:
        return False

    if is_drop_exact_col(col):
        return True

    return any(k in col for k in DROP_KEYWORDS)


def to_numeric_series(df, col):
    """安全转数值。"""
    return pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)


def is_numeric_usable(df, col):
    """判断某列是否可以作为数值特征。"""
    if col not in df.columns:
        return False

    s = pd.to_numeric(df[col], errors="coerce")
    return s.notna().sum() > 0


def get_candidate_numeric_features(df):
    """获取候选数值特征列。"""
    candidate_cols = []

    for col in df.columns:
        if col in ID_COLS:
            continue

        if col in KEEP_META_COLS:
            continue

        if should_drop_by_keyword(col):
            continue

        if is_numeric_usable(df, col):
            candidate_cols.append(col)

    return candidate_cols


def main():
    input_path = PROCESSED_DIR / "firm_year_dataset.csv"
    output_path = PROCESSED_DIR / "firm_year_dataset_v2.csv"
    feature_report_path = REPORT_DIR / "preprocess_feature_report.csv"
    summary_path = REPORT_DIR / "firm_year_dataset_v2_summary.csv"

    if not input_path.exists():
        raise RuntimeError(f"没有找到 {input_path}，请先运行 06_merge_firm_year_dataset.py")

    df = read_csv_auto(input_path)
    df.columns = make_unique_columns(df.columns)

    df = normalize_code_column(df)

    if "年份" not in df.columns:
        raise ValueError("firm_year_dataset.csv 中没有找到“年份”字段。")

    if TARGET_COL not in df.columns:
        raise ValueError(f"firm_year_dataset.csv 中没有找到标签字段：{TARGET_COL}")

    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    df = df.dropna(subset=["股票代码", "年份", TARGET_COL]).copy()
    df["年份"] = df["年份"].astype(int)
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    # 主实验年份
    df = df[df["年份"].between(2010, 2023)].copy()

    print("原始 firm_year_dataset:", df.shape)
    print("年份范围:", df["年份"].min(), "-", df["年份"].max())
    print("标签分布:")
    print(df[TARGET_COL].value_counts())

    train_mask = df["年份"].between(TRAIN_START, TRAIN_END)
    test_mask = df["年份"].between(TEST_START, TEST_END)

    print()
    print("训练集样本数:", int(train_mask.sum()))
    print("测试集样本数:", int(test_mask.sum()))

    # 明确删除的非建模字段 / 不稳定字段
    cols_to_drop_by_rule = [
        col for col in df.columns
        if should_drop_by_keyword(col)
        and col not in KEEP_META_COLS
        and col not in ID_COLS
        and col not in PROTECTED_FEATURE_COLS
    ]

    df = df.drop(columns=cols_to_drop_by_rule, errors="ignore")

    # 获取候选数值特征
    candidate_features = get_candidate_numeric_features(df)

    # 转为数值
    for col in candidate_features:
        df[col] = to_numeric_series(df, col)

    report_rows = []
    missing_indicator_cols = []
    dropped_all_missing_cols = []

    # 对所有候选数值特征：
    # 不再因为缺失率高就删除核心指标；
    # 只要训练集不是全空，就保留。
    for col in candidate_features:
        train_col = df.loc[train_mask, col]
        missing_rate = train_col.isna().mean()

        row = {
            "字段名": col,
            "训练集缺失率": missing_rate,
            "处理动作": "",
            "是否新增缺失指示变量": 0,
            "训练集中位数": np.nan,
            "缩尾下界P1": np.nan,
            "缩尾上界P99": np.nan,
        }

        if train_col.notna().sum() == 0:
            dropped_all_missing_cols.append(col)
            row["处理动作"] = "删除_训练集全为空"
            report_rows.append(row)
            continue

        if col in PROTECTED_FEATURE_COLS:
            row["处理动作"] = "保留_缺失模态标记字段"
        else:
            if missing_rate >= MISSING_INDICATOR_THRESHOLD:
                indicator_col = f"{col}_missing"
                df[indicator_col] = df[col].isna().astype(int)
                missing_indicator_cols.append(indicator_col)

                row["处理动作"] = "保留_中位数填补_新增缺失指示变量"
                row["是否新增缺失指示变量"] = 1
            else:
                row["处理动作"] = "保留_中位数填补"

        report_rows.append(row)

    # 删除训练集全空字段
    df = df.drop(columns=dropped_all_missing_cols, errors="ignore")

    # 最终数值特征
    final_numeric_features = [
        col for col in candidate_features
        if col in df.columns
    ]

    # 中位数填补 + 缩尾
    for col in final_numeric_features:
        train_col = df.loc[train_mask, col]
        median_value = train_col.median()

        if pd.isna(median_value):
            df = df.drop(columns=[col], errors="ignore")
            continue

        # 用训练集中位数填补所有年份
        df[col] = df[col].fillna(median_value)

        # 用训练集分位数做 1%/99% 缩尾
        q_low = df.loc[train_mask, col].quantile(WINSOR_LOWER_Q)
        q_high = df.loc[train_mask, col].quantile(WINSOR_UPPER_Q)

        if pd.notna(q_low) and pd.notna(q_high) and q_low < q_high:
            df[col] = df[col].clip(lower=q_low, upper=q_high)

        # 更新报告
        for r in report_rows:
            if r["字段名"] == col:
                r["训练集中位数"] = median_value
                r["缩尾下界P1"] = q_low
                r["缩尾上界P99"] = q_high

    # 缺失指示变量处理
    for col in missing_indicator_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)

    # 模态缺失字段处理
    for col in PROTECTED_FEATURE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # 再保险：股票代码统一 6 位字符串
    df = normalize_code_column(df)

    # 输出字段处理报告
    feature_report = pd.DataFrame(report_rows)

    rule_drop_report = pd.DataFrame([
        {
            "字段名": col,
            "训练集缺失率": np.nan,
            "处理动作": "删除_非建模字段或明确不稳定字段",
            "是否新增缺失指示变量": 0,
            "训练集中位数": np.nan,
            "缩尾下界P1": np.nan,
            "缩尾上界P99": np.nan,
        }
        for col in cols_to_drop_by_rule
    ])

    feature_report = pd.concat([feature_report, rule_drop_report], ignore_index=True)
    save_csv(feature_report, feature_report_path)

    # 输出 V2 数据
    save_csv(df, output_path)

    # 输出摘要
    summary = pd.DataFrame({
        "项目": [
            "V2样本行数",
            "V2字段数",
            "公司数量",
            "最小年份",
            "最大年份",
            "训练集年份",
            "测试集年份",
            "正样本数",
            "负样本数",
            "正样本比例",
            "明确删除字段数",
            "训练集全空删除字段数",
            "新增missing指示变量数",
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
            f"{TRAIN_START}-{TRAIN_END}",
            f"{TEST_START}-{TEST_END}",
            int((df[TARGET_COL] == 1).sum()),
            int((df[TARGET_COL] == 0).sum()),
            float(df[TARGET_COL].mean()),
            len(cols_to_drop_by_rule),
            len(dropped_all_missing_cols),
            len(missing_indicator_cols),
            int(df["annual_tone_missing"].sum()) if "annual_tone_missing" in df.columns else None,
            int(df["mda_missing"].sum()) if "mda_missing" in df.columns else None,
            int(df["no_news"].sum()) if "no_news" in df.columns else None,
        ]
    })

    save_csv(summary, summary_path)

    print()
    print("已输出:", output_path)
    print("已输出:", feature_report_path)
    print("已输出:", summary_path)

    print()
    print("V2 数据集规模:", df.shape)
    print("明确删除字段数:", len(cols_to_drop_by_rule))
    print("训练集全空删除字段数:", len(dropped_all_missing_cols))
    print("新增 missing 指示变量数:", len(missing_indicator_cols))

    if cols_to_drop_by_rule:
        print()
        print("明确删除字段:")
        for c in cols_to_drop_by_rule:
            print(" -", c)

    if dropped_all_missing_cols:
        print()
        print("训练集全空删除字段:")
        for c in dropped_all_missing_cols:
            print(" -", c)

    print()
    print("标签分布:")
    print(df[TARGET_COL].value_counts())
    print("正样本比例:", round(df[TARGET_COL].mean(), 4))


if __name__ == "__main__":
    main()