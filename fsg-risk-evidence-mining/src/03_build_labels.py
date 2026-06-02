import re
import pandas as pd

from utils import (
    RAW_DIR,
    PROCESSED_DIR,
    REPORT_DIR,
    read_csv_auto,
    save_csv,
    normalize_code_column,
    parse_year_from_date,
)

# 风险解除/恢复类关键词：这些不作为正样本事件
RESTORE_KEYWORDS = [
    "恢复",
    "撤销",
    "取消",
    "摘帽",
    "去ST",
    "去＊ST",
    "去*ST",
    "终止特别处理",
    "恢复上级状态",
]

# 风险发生类关键词：用于识别进入 ST / *ST / 风险警示等事件
RISK_KEYWORDS = [
    "ST",
    "＊ST",
    "*ST",
    "ＳＴ",
    "特殊处理",
    "退市风险",
    "风险警示",
    "其他风险警示",
]


def is_restore_event(row) -> bool:
    """
    判断是否属于风险解除类事件，例如摘帽、撤销ST、恢复正常等。
    这些事件不能作为风险发生正样本。
    """
    text = " ".join(
        str(row.get(c, ""))
        for c in [
            "变动类型",
            "变动原因",
            "变动公告内容",
            "变动前的证券简称",
            "变动后的证券简称",
        ]
    )
    return any(k in text for k in RESTORE_KEYWORDS)


def is_risk_event(row) -> bool:
    """
    判断是否属于风险发生事件。
    逻辑：
    1. 变动后的简称或相关文本中包含 ST / *ST / 特殊处理 / 风险警示等；
    2. 同时不能是恢复、撤销、摘帽等风险解除事件。
    """
    after_name = str(row.get("变动后的证券简称", ""))
    text = " ".join(
        str(row.get(c, ""))
        for c in [
            "变动类型",
            "变动原因",
            "变动公告内容",
            "变动后的证券简称",
        ]
    )

    contains_risk = (
        any(k in text for k in RISK_KEYWORDS)
        or bool(re.search(r"\*?ST", after_name, flags=re.I))
    )

    return contains_risk and (not is_restore_event(row))


def main():
    # =========================================================
    # 1. 读取特殊处理变动文件
    # =========================================================
    raw_path = RAW_DIR / "specially_processed&modified_files.csv"
    df = read_csv_auto(raw_path)

    # 统一证券代码/股票代码为“股票代码”，并转为 6 位字符串
    df = normalize_code_column(df)

    # =========================================================
    # 2. 选择事件日期字段
    # =========================================================
    if "执行日期" in df.columns:
        date_col = "执行日期"
    elif "变动公布日期" in df.columns:
        date_col = "变动公布日期"
    else:
        raise ValueError("特殊处理变动文件中没有找到“执行日期”或“变动公布日期”字段。")

    df["事件年份"] = df[date_col].map(parse_year_from_date)

    # =========================================================
    # 3. 按规则识别风险发生事件与风险解除事件
    # =========================================================
    df["是否风险发生事件"] = df.apply(is_risk_event, axis=1).astype(int)
    df["是否风险解除事件"] = df.apply(is_restore_event, axis=1).astype(int)

    events = df[
        (df["是否风险发生事件"] == 1)
        & df["股票代码"].notna()
        & df["事件年份"].notna()
    ].copy()

    events["事件年份"] = pd.to_numeric(events["事件年份"], errors="coerce")
    events = events.dropna(subset=["股票代码", "事件年份"])
    events["事件年份"] = events["事件年份"].astype(int)

    # 输出风险事件明细，方便之后人工检查
    save_csv(events, PROCESSED_DIR / "risk_events_special_treatment.csv")

    # 输出前 500 行规则检查表，方便你看哪些事件被识别为风险/恢复
    save_csv(df.head(500), REPORT_DIR / "label_events_rule_check_preview.csv")

    # =========================================================
    # 4. 构造企业-年份标签
    #    用 t 年特征预测 t+1 年是否发生风险事件
    # =========================================================
    feature_years = list(range(2010, 2024))  # 2010–2023 作为特征年份

    financial_panel_path = PROCESSED_DIR / "financial_panel.csv"

    codes = read_csv_auto(
        financial_panel_path,
        usecols=["股票代码", "年份"],
    )

    # 关键修复：financial_panel.csv 里的股票代码可能被 pandas 读成 int
    # 这里再次统一为 6 位字符串，避免 int64 和 str merge 报错
    codes = normalize_code_column(codes)

    codes["年份"] = pd.to_numeric(codes["年份"], errors="coerce")
    codes = codes.dropna(subset=["股票代码", "年份"])
    codes["年份"] = codes["年份"].astype(int)

    base = (
        codes[codes["年份"].isin(feature_years)][["股票代码", "年份"]]
        .drop_duplicates()
        .copy()
    )

    # 事件发生在 t+1 年，则对应 t 年样本标签为 1
    event_pairs = events[["股票代码", "事件年份"]].drop_duplicates().copy()
    event_pairs = normalize_code_column(event_pairs)

    event_pairs["年份"] = pd.to_numeric(event_pairs["事件年份"], errors="coerce") - 1
    event_pairs = event_pairs.dropna(subset=["股票代码", "年份"])
    event_pairs["年份"] = event_pairs["年份"].astype(int)

    event_pairs = event_pairs[event_pairs["年份"].isin(feature_years)].copy()
    event_pairs["risk_label_next_year"] = 1

    labels = base.merge(
        event_pairs[["股票代码", "年份", "risk_label_next_year"]],
        on=["股票代码", "年份"],
        how="left",
    )

    labels["risk_label_next_year"] = (
        labels["risk_label_next_year"]
        .fillna(0)
        .astype(int)
    )

    # 如果同一公司-年份因为多个事件产生重复，做一次聚合保险
    labels = (
        labels.groupby(["股票代码", "年份"], as_index=False)["risk_label_next_year"]
        .max()
    )

    save_csv(labels, PROCESSED_DIR / "labels_next_year.csv")

    # =========================================================
    # 5. 输出检查信息
    # =========================================================
    print("已输出:", PROCESSED_DIR / "risk_events_special_treatment.csv")
    print("已输出:", PROCESSED_DIR / "labels_next_year.csv")
    print()
    print("标签分布：")
    print(labels["risk_label_next_year"].value_counts(dropna=False))
    print()
    print("样本年份范围：")
    print(labels["年份"].min(), "-", labels["年份"].max())
    print()
    print("公司数量：")
    print(labels["股票代码"].nunique())


if __name__ == "__main__":
    main()