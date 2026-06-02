import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

from lightgbm import LGBMClassifier

from utils import PROCESSED_DIR, REPORT_DIR, read_csv_auto, save_csv


TARGET_COL = "risk_label_next_year"


def to_numeric_frame(df, cols):
    out = df[cols].copy()
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def deduplicate_keep_order(cols):
    seen = set()
    result = []
    for c in cols:
        if c not in seen:
            result.append(c)
            seen.add(c)
    return result


def is_numeric_usable(df, col):
    s = pd.to_numeric(df[col], errors="coerce")
    return s.notna().sum() > 0


def build_feature_groups(df):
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

    candidate_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        if any(k in col for k in exclude_keywords):
            continue
        if is_numeric_usable(df, col):
            candidate_cols.append(col)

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

    tone_cols = [c for c in candidate_cols if any(k in c for k in tone_keywords)]
    mda_cols = [c for c in candidate_cols if any(k in c for k in mda_keywords)]
    news_cols = [c for c in candidate_cols if any(k in c for k in news_keywords)]

    used_text_news = set(tone_cols + mda_cols + news_cols)

    financial_cols = [
        c for c in candidate_cols
        if c not in used_text_news
    ]

    feature_groups = {
        "财务 only": financial_cols,
        "财务 + 年报语气": financial_cols + tone_cols,
        "财务 + MD&A统计": financial_cols + mda_cols,
        "财务 + 新闻舆情": financial_cols + news_cols,
        "财务 + 年报语气 + MD&A统计": financial_cols + tone_cols + mda_cols,
        "财务 + 年报语气 + 新闻舆情": financial_cols + tone_cols + news_cols,
        "财务 + MD&A统计 + 新闻舆情": financial_cols + mda_cols + news_cols,
        "全部结构化特征": financial_cols + tone_cols + mda_cols + news_cols,
    }

    feature_groups = {
        name: deduplicate_keep_order(cols)
        for name, cols in feature_groups.items()
        if len(cols) > 0
    }

    print("\n特征组字段数量：")
    print("财务特征:", len(financial_cols))
    print("年报语气:", len(tone_cols))
    print("MD&A统计:", len(mda_cols))
    print("新闻舆情:", len(news_cols))

    return feature_groups


def topk_recall(y_true, y_prob, top_ratio=0.05):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    n = len(y_true)
    k = max(1, int(n * top_ratio))

    idx = np.argsort(-y_prob)[:k]
    positives = y_true.sum()

    if positives == 0:
        return np.nan

    return y_true[idx].sum() / positives


def evaluate_model(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)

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


def get_models():
    models = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                n_jobs=None,
                random_state=42,
            ))
        ]),

        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ))
        ]),

        "HistGradientBoosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                random_state=42,
            ))
        ]),

        "LightGBM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", LGBMClassifier(
                n_estimators=800,
                learning_rate=0.03,
                num_leaves=31,
                max_depth=-1,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                class_weight="balanced",
                objective="binary",
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ))
        ]),
    }

    return models


def main():
    dataset_path = PROCESSED_DIR / "firm_year_dataset_v3.csv"

    if not dataset_path.exists():
        raise RuntimeError(
            f"没有找到 {dataset_path}。请确认已经成功运行 06_merge_firm_year_dataset.py。"
        )

    df = read_csv_auto(dataset_path)

    if TARGET_COL not in df.columns:
        raise ValueError(f"数据集中没有找到标签列：{TARGET_COL}")

    if "年份" not in df.columns:
        raise ValueError("数据集中没有找到年份列：年份")

    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df = df.dropna(subset=["年份", TARGET_COL]).copy()
    df["年份"] = df["年份"].astype(int)
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").fillna(0).astype(int)

    print("数据集规模:", df.shape)
    print("年份范围:", df["年份"].min(), "-", df["年份"].max())
    print("标签分布:")
    print(df[TARGET_COL].value_counts())

    train_df = df[df["年份"].between(2010, 2020)].copy()
    test_df = df[df["年份"].between(2021, 2023)].copy()

    print("\n训练集:", train_df.shape, "年份:", train_df["年份"].min(), "-", train_df["年份"].max())
    print("测试集:", test_df.shape, "年份:", test_df["年份"].min(), "-", test_df["年份"].max())
    print("训练集标签分布:")
    print(train_df[TARGET_COL].value_counts())
    print("测试集标签分布:")
    print(test_df[TARGET_COL].value_counts())

    feature_groups = build_feature_groups(df)
    models = get_models()

    rows = []

    for group_name, cols in feature_groups.items():
        cols = [c for c in cols if c in df.columns]

        if len(cols) == 0:
            continue

        X_train = to_numeric_frame(train_df, cols)
        y_train = train_df[TARGET_COL].values

        X_test = to_numeric_frame(test_df, cols)
        y_test = test_df[TARGET_COL].values

        valid_cols = [
            c for c in X_train.columns
            if X_train[c].notna().sum() > 0
        ]

        X_train = X_train[valid_cols]
        X_test = X_test[valid_cols]

        if len(valid_cols) == 0:
            continue

        for model_name, model in models.items():
            print(f"\n训练模型: {group_name} | {model_name} | 特征数: {len(valid_cols)}")

            model.fit(X_train, y_train)

            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                y_score = model.decision_function(X_test)
                y_prob = 1 / (1 + np.exp(-y_score))

            metrics = evaluate_model(y_test, y_prob)

            row = {
                "特征组": group_name,
                "模型": model_name,
                "特征数": len(valid_cols),
                "训练样本数": len(train_df),
                "测试样本数": len(test_df),
                "训练正样本数": int(y_train.sum()),
                "测试正样本数": int(y_test.sum()),
            }
            row.update(metrics)
            rows.append(row)

    results = pd.DataFrame(rows)

    out_path = REPORT_DIR / "baseline_results.csv"
    save_csv(results, out_path)

    print("\n已输出:", out_path)
    print("\nBaseline 结果：")
    if not results.empty:
        display_cols = [
            "特征组",
            "模型",
            "特征数",
            "AUC",
            "PR_AUC",
            "Recall",
            "F1",
            "Top5%Recall",
            "Top10%Recall",
        ]
        print(results[display_cols].sort_values(["PR_AUC", "AUC"], ascending=False))
    else:
        print("没有生成结果，请检查特征列。")


if __name__ == "__main__":
    main()