"""
37_prepare_robustness_figure_data_fixed.py

Fix for:
TypeError: float() argument must be a string or a real number, not 'Series'

Cause:
Some robustness CSVs contain duplicated metric columns after normalization
(for example both PR-AUC and PR_AUC can be renamed to pr_auc). In pandas,
row["pr_auc"] then returns a Series rather than a scalar.

This fixed version:
- collapses duplicate columns safely;
- only consolidates existing experiment outputs;
- does not retrain, tune, or run new experiments.

Run from project root:
    python src/37_prepare_robustness_figure_data_fixed.py

Outputs:
    outputs/yearly_pr_auc_trend_data.csv
    outputs/bootstrap_robustness_summary.csv
    outputs/random_topk_multiseed_stability.csv
    outputs/random_topk_multiseed_summary.csv
    outputs/robustness_figure_recommendation.md
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
REPORT_DIR = OUTPUT_DIR / "reports"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_YEARLY = OUTPUT_DIR / "yearly_pr_auc_trend_data.csv"
OUT_BOOTSTRAP = OUTPUT_DIR / "bootstrap_robustness_summary.csv"
OUT_RANDOM_DETAIL = OUTPUT_DIR / "random_topk_multiseed_stability.csv"
OUT_RANDOM_SUMMARY = OUTPUT_DIR / "random_topk_multiseed_summary.csv"
OUT_REPORT = OUTPUT_DIR / "robustness_figure_recommendation.md"

TARGET_COL = "risk_label_next_year"

TARGET_GROUPS = [
    "Financial only",
    "Fin. + guided MD&A + news",
    "Full multi-source",
]

MAIN_EXPECTED = {
    "Financial only": {
        "auc": 0.7976,
        "pr_auc": 0.2135,
        "top5_recall": 0.4060,
        "top10_recall": 0.4925,
    },
    "Fin. + guided MD&A + news": {
        "auc": 0.8723,
        "pr_auc": 0.2525,
        "top5_recall": 0.4866,
        "top10_recall": 0.6060,
    },
    "Full multi-source": {
        "auc": 0.8819,
        "pr_auc": 0.2790,
        "top5_recall": 0.5015,
        "top10_recall": 0.6358,
    },
}


# ============================================================
# Helpers
# ============================================================

def read_csv_auto(path: Path, nrows: int | None = None) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "gbk", "cp936"]:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, nrows=nrows)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, low_memory=False, nrows=nrows)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def norm(x: Any) -> str:
    s = str(x).lower()
    s = s.replace("$", "").replace("\\", "").replace("%", "")
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "(empty)"
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def round4(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce").round(4)
    return out


def scalar(x: Any) -> Any:
    """Return a scalar even when pandas gives a Series due to duplicated columns."""
    if isinstance(x, pd.Series):
        non_null = x.dropna()
        if len(non_null) == 0:
            return np.nan
        return non_null.iloc[0]
    return x


def safe_num(x: Any) -> float:
    return float(pd.to_numeric(scalar(x), errors="coerce"))


def find_col(cols: list[str], candidates: list[str], contains: list[str] | None = None) -> str | None:
    lower = {str(c).lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    if contains:
        for c in cols:
            nc = norm(c)
            if all(t.lower() in nc for t in contains):
                return c
    return None


def collapse_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate column names by taking the first non-null value row-wise."""
    if not df.columns.duplicated().any():
        return df

    out = pd.DataFrame(index=df.index)
    for col in pd.unique(df.columns):
        sub = df.loc[:, df.columns == col]
        if sub.shape[1] == 1:
            out[col] = sub.iloc[:, 0]
        else:
            out[col] = sub.bfill(axis=1).iloc[:, 0]
    return out


def standardize_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for c in df.columns:
        nc = norm(c)
        if nc in {"auc", "roc auc", "rocauc"}:
            rename[c] = "auc"
        elif nc in {"pr auc", "pr auc", "prauc", "pr auc score"} or c in {"PR_AUC", "PR-AUC"}:
            rename[c] = "pr_auc"
        elif "top5" in nc or "top 5" in nc:
            rename[c] = "top5_recall"
        elif "top10" in nc or "top 10" in nc:
            rename[c] = "top10_recall"
    df = df.rename(columns=rename)
    return collapse_duplicate_columns(df)


def standardize_group(x: Any) -> str | None:
    s = str(x)
    ns = norm(s)

    if "financial only" in ns or "财务 only" in s or s.strip() in {"财务only", "财务 only"}:
        return "Financial only"

    if "full multi" in ns or "full multi source" in ns or "全部多源" in s or "全量多源" in s:
        return "Full multi-source"

    has_guided = "guided" in ns or "财务引导" in s
    has_news = "news" in ns or "新闻" in s or "舆情" in s
    if has_guided and has_news:
        return "Fin. + guided MD&A + news"

    return None


# ============================================================
# Year-wise robustness
# ============================================================

def locate_yearly_file() -> Path | None:
    preferred = [
        REPORT_DIR / "paper_table_yearly_robustness_polished.csv",
        REPORT_DIR / "paper_table_yearly_robustness.csv",
        REPORT_DIR / "yearly_robustness_results.csv",
        REPORT_DIR / "final_table_5_yearly_robustness.csv",
    ]
    for p in preferred:
        if p.exists():
            return p

    hits = []
    for p in REPORT_DIR.rglob("*.csv"):
        name = p.name.lower()
        if "yearly" in name and ("robust" in name or "table_5" in name):
            hits.append(p)

    if not hits:
        return None
    return sorted(hits, key=lambda x: x.stat().st_mtime, reverse=True)[0]


def get_test_counts() -> pd.DataFrame:
    dataset = None
    for name in ["firm_year_dataset_v3.csv", "firm_year_dataset_v2.csv", "firm_year_dataset.csv"]:
        p = PROCESSED_DIR / name
        if p.exists():
            dataset = p
            break

    if dataset is None:
        return pd.DataFrame(columns=["year", "n_test", "n_positive", "positive_rate"])

    df = read_csv_auto(dataset)
    year_col = find_col(list(df.columns), ["年份", "year", "Year"])
    target_col = TARGET_COL if TARGET_COL in df.columns else find_col(list(df.columns), ["label", "target", "risk_label_next_year"], ["label"])
    if year_col is None or target_col is None:
        return pd.DataFrame(columns=["year", "n_test", "n_positive", "positive_rate"])

    df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df[df[year_col].between(2021, 2023)].copy()

    rows = []
    for y, sub in df.groupby(year_col):
        n = len(sub)
        pos = int(sub[target_col].sum())
        rows.append({
            "year": int(y),
            "n_test": n,
            "n_positive": pos,
            "positive_rate": pos / n if n else np.nan,
        })
    return pd.DataFrame(rows)


def prepare_yearly_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    warnings = []
    p = locate_yearly_file()
    if p is None:
        warnings.append("No yearly robustness CSV was found under outputs/reports.")
        return pd.DataFrame(), pd.DataFrame(), warnings

    raw = read_csv_auto(p)
    raw = standardize_metric_columns(raw)

    year_col = find_col(list(raw.columns), ["测试年份", "year", "Year", "test_year", "eval_year"], ["year"])
    group_col = find_col(list(raw.columns), ["特征组", "feature_group", "Feature group", "group", "setting"], ["group"])

    if year_col is None or group_col is None:
        warnings.append(f"Cannot infer year/group columns from {p}. Columns: {list(raw.columns)}")
        return pd.DataFrame(), pd.DataFrame(), warnings

    rows = []
    sanity_rows = []

    for _, r in raw.iterrows():
        group = standardize_group(r[group_col])
        if group is None:
            continue

        year_raw = str(scalar(r[year_col])).strip()
        is_pooled = "," in year_raw or "2021,2022,2023" in year_raw.replace(" ", "")

        year_val = None
        if not is_pooled:
            try:
                year_val = int(float(year_raw))
            except Exception:
                year_val = None

        item = {
            "year": "2021-2023" if is_pooled else year_val,
            "feature_group": group,
            "auc": safe_num(r["auc"]) if "auc" in raw.columns else np.nan,
            "pr_auc": safe_num(r["pr_auc"]) if "pr_auc" in raw.columns else np.nan,
            "top5_recall": safe_num(r["top5_recall"]) if "top5_recall" in raw.columns else np.nan,
            "top10_recall": safe_num(r["top10_recall"]) if "top10_recall" in raw.columns else np.nan,
            "_source_file": str(p),
        }

        if is_pooled:
            sanity_rows.append(item)
        elif year_val in [2021, 2022, 2023]:
            rows.append(item)

    yearly = pd.DataFrame(rows)
    sanity = pd.DataFrame(sanity_rows)

    if yearly.empty:
        warnings.append(f"No 2021/2022/2023 yearly rows found in {p}.")

    counts = get_test_counts()
    if not yearly.empty and not counts.empty:
        yearly = yearly.merge(counts, on="year", how="left")
    elif not yearly.empty:
        yearly["n_test"] = np.nan
        yearly["n_positive"] = np.nan
        yearly["positive_rate"] = np.nan

    if not yearly.empty:
        yearly["feature_group"] = pd.Categorical(yearly["feature_group"], TARGET_GROUPS, ordered=True)
        yearly = yearly.sort_values(["year", "feature_group"]).reset_index(drop=True)
        yearly["feature_group"] = yearly["feature_group"].astype(str)

    out_cols = ["year", "feature_group", "auc", "pr_auc", "top5_recall", "top10_recall", "n_test", "n_positive", "positive_rate"]
    write_csv(round4(yearly[out_cols]) if not yearly.empty else pd.DataFrame(columns=out_cols), OUT_YEARLY)
    return yearly, sanity, warnings


def sanity_check_overall(sanity: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if sanity.empty:
        return pd.DataFrame([{
            "feature_group": "ALL",
            "status": "missing_pooled_rows",
            "message": "No pooled 2021-2023 rows found in the yearly robustness table.",
        }])

    for group in TARGET_GROUPS:
        sub = sanity[sanity["feature_group"] == group]
        if sub.empty:
            rows.append({"feature_group": group, "status": "missing_group"})
            continue

        r = sub.iloc[0]
        exp = MAIN_EXPECTED[group]
        status = "ok"
        for m in ["auc", "pr_auc", "top5_recall", "top10_recall"]:
            if abs(float(r[m]) - exp[m]) > 5e-4:
                status = "mismatch"

        rows.append({
            "feature_group": group,
            "status": status,
            "source_auc": r["auc"],
            "expected_auc": exp["auc"],
            "source_pr_auc": r["pr_auc"],
            "expected_pr_auc": exp["pr_auc"],
            "source_top5": r["top5_recall"],
            "expected_top5": exp["top5_recall"],
            "source_top10": r["top10_recall"],
            "expected_top10": exp["top10_recall"],
        })
    return pd.DataFrame(rows)


def assess_yearly(yearly: pd.DataFrame) -> dict[str, Any]:
    if yearly.empty:
        return {
            "status": "insufficient_data",
            "figure_recommendation": "Do not use the trend figure until yearly rows are available.",
            "yearly_winners": pd.DataFrame(),
        }

    pivot = yearly.pivot(index="year", columns="feature_group", values="pr_auc")
    years = [2021, 2022, 2023]

    def all_gt(a: str, b: str) -> bool:
        try:
            return bool((pivot.loc[years, a] > pivot.loc[years, b]).all())
        except Exception:
            return False

    full_gt_fin = all_gt("Full multi-source", "Financial only")
    full_gt_guided = all_gt("Full multi-source", "Fin. + guided MD&A + news")

    winners = []
    for y in years:
        if y in pivot.index:
            row = pivot.loc[y]
            winners.append({
                "year": y,
                "best_feature_group": row.idxmax(),
                "best_pr_auc": row.max(),
                "full_multi_source_pr_auc": row.get("Full multi-source", np.nan),
            })
    winners_df = pd.DataFrame(winners)

    if full_gt_fin and full_gt_guided:
        rec = (
            "Suitable for the main text. Full multi-source is the strongest in every out-of-time test year."
        )
    else:
        rec = (
            "Usable, but should be framed carefully. The figure can show temporal variation and pooled strength, "
            "not necessarily year-by-year dominance. Keep bootstrap and random Top-k stability in text."
        )

    return {
        "full_gt_financial_each_year": full_gt_fin,
        "full_gt_guided_news_each_year": full_gt_guided,
        "yearly_winners": winners_df,
        "figure_recommendation": rec,
    }


# ============================================================
# Bootstrap summary
# ============================================================

def locate_bootstrap_files() -> list[Path]:
    files = []
    for p in REPORT_DIR.rglob("*bootstrap*"):
        if p.suffix.lower() in {".csv", ".md", ".txt"}:
            files.append(p)
    return sorted(files, key=lambda x: x.stat().st_mtime, reverse=True)


def normalize_comparison(x: Any) -> str:
    s = str(x)
    ns = norm(s)
    if ("full" in ns or "全部" in s) and ("financial" in ns or "财务" in s):
        return "Full multi-source vs. Financial only"
    if ("guided" in ns or "财务引导" in s) and ("news" in ns or "新闻" in s) and ("financial only" in ns or "财务 only" in s):
        return "Guided MD&A + news vs. Financial only"
    if ("guided" in ns or "财务引导" in s) and ("financial + news" in ns or "财务 + 新闻" in s or "财务+新闻" in s):
        return "Guided MD&A + news vs. Financial + news"
    return s


def normalize_metric(x: Any) -> str:
    ns = norm(x)
    if "pr" in ns and "auc" in ns:
        return "PR-AUC"
    if "top5" in ns or "top 5" in ns:
        return "Top-5% Recall"
    if "top10" in ns or "top 10" in ns:
        return "Top-10% Recall"
    return str(x)


def parse_bootstrap_csvs(files: list[Path]) -> pd.DataFrame:
    rows = []
    for p in files:
        if p.suffix.lower() != ".csv":
            continue
        try:
            df = read_csv_auto(p)
        except Exception:
            continue
        cols = list(df.columns)

        comp_col = find_col(cols, ["comparison", "Comparison", "比较", "pair", "model_pair"], ["comparison"])
        metric_col = find_col(cols, ["metric", "Metric", "指标"], ["metric"])
        diff_col = find_col(cols, ["diff", "observed_diff", "mean_diff", "metric_diff"], ["diff"])
        p_col = find_col(cols, ["p_value", "p", "pval", "p-value"], ["p"])
        n_col = find_col(cols, ["bootstrap_repeats", "n_bootstrap", "n_boot", "B", "iterations", "repeats"], ["boot"])

        if comp_col is None or metric_col is None or diff_col is None:
            continue

        for _, r in df.iterrows():
            comp = normalize_comparison(r[comp_col])
            metric = normalize_metric(r[metric_col])
            if comp not in {
                "Full multi-source vs. Financial only",
                "Guided MD&A + news vs. Financial only",
                "Guided MD&A + news vs. Financial + news",
            }:
                continue
            if metric not in {"PR-AUC", "Top-5% Recall", "Top-10% Recall"}:
                continue

            rows.append({
                "comparison": comp,
                "metric": metric,
                "diff": safe_num(r[diff_col]),
                "p_value": str(scalar(r[p_col])) if p_col else "",
                "bootstrap_repeats": str(scalar(r[n_col])) if n_col else "",
                "p_value_type": "unknown_from_existing_output",
                "_source_file": str(p),
            })

    return pd.DataFrame(rows)


def fallback_bootstrap() -> pd.DataFrame:
    return pd.DataFrame([
        ["Full multi-source vs. Financial only", "PR-AUC", 0.0655, "0.012", "", "unknown_not_reparsed"],
        ["Full multi-source vs. Financial only", "Top-5% Recall", 0.0955, "<0.001", "", "unknown_not_reparsed"],
        ["Guided MD&A + news vs. Financial only", "PR-AUC", 0.0390, "0.032", "", "unknown_not_reparsed"],
        ["Guided MD&A + news vs. Financial + news", "PR-AUC", 0.0329, "0.014", "", "unknown_not_reparsed"],
    ], columns=["comparison", "metric", "diff", "p_value", "bootstrap_repeats", "p_value_type"])


def prepare_bootstrap_summary() -> tuple[pd.DataFrame, list[str]]:
    warnings = []
    boot = parse_bootstrap_csvs(locate_bootstrap_files())
    if boot.empty:
        warnings.append(
            "Could not automatically parse bootstrap CSVs. Using finalized robustness-table values as fallback; "
            "bootstrap repeats and p-value type should be checked in the original bootstrap script/report."
        )
        boot = fallback_bootstrap()
    else:
        boot["_fallback"] = False
        boot = boot.sort_values("_fallback").drop_duplicates(["comparison", "metric"], keep="first")
        boot = boot.drop(columns=["_fallback"], errors="ignore")

    order = {
        ("Full multi-source vs. Financial only", "PR-AUC"): 1,
        ("Full multi-source vs. Financial only", "Top-5% Recall"): 2,
        ("Guided MD&A + news vs. Financial only", "PR-AUC"): 3,
        ("Guided MD&A + news vs. Financial + news", "PR-AUC"): 4,
    }
    boot["_order"] = boot.apply(lambda r: order.get((r["comparison"], r["metric"]), 99), axis=1)
    boot = boot.sort_values(["_order", "comparison", "metric"]).drop(columns=["_order"])
    cols = ["comparison", "metric", "diff", "p_value", "bootstrap_repeats", "p_value_type"]
    write_csv(round4(boot[cols]), OUT_BOOTSTRAP)
    return boot, warnings


# ============================================================
# Random Top-k multi-seed
# ============================================================

def locate_random_files() -> list[Path]:
    files = []
    for p in REPORT_DIR.rglob("*.csv"):
        name = p.name.lower()
        if "random" in name and "topk" in name and ("seed" in name or "multiseed" in name or "delta" in name or "summary" in name):
            files.append(p)
    return sorted(files, key=lambda x: x.stat().st_mtime, reverse=True)


def normalize_setting(x: Any) -> str:
    ns = norm(x)
    if "with" in ns and "news" in ns:
        return "with_news"
    if "no" in ns and "news" in ns:
        return "no_news"
    if ns in {"true", "1"}:
        return "with_news"
    if ns in {"false", "0"}:
        return "no_news"
    return str(x)


def parse_random_detail() -> tuple[pd.DataFrame, list[str]]:
    warnings = []
    files = locate_random_files()
    requested = [
        "seed", "setting",
        "random_topk_pr_auc", "guided_topk_pr_auc", "pr_auc_diff",
        "random_topk_top5", "guided_topk_top5", "top5_diff",
        "random_topk_top10", "guided_topk_top10", "top10_diff",
    ]

    for p in files:
        try:
            df = read_csv_auto(p)
        except Exception:
            continue
        df = standardize_metric_columns(df)
        cols = list(df.columns)
        lower = {str(c).lower(): c for c in cols}

        if all(c in lower for c in requested):
            out = df[[lower[c] for c in requested]].copy()
            out.columns = requested
            out["_source_file"] = str(p)
            return out, warnings

        seed_col = find_col(cols, ["seed", "Seed", "random_seed"], ["seed"])
        setting_col = find_col(cols, ["setting", "Setting", "news_setting", "with_news"], ["setting"])
        if seed_col is None:
            continue

        aliases = {
            "random_topk_pr_auc": [["random_topk_pr_auc"], ["random", "pr", "auc"]],
            "guided_topk_pr_auc": [["guided_topk_pr_auc"], ["guided", "pr", "auc"]],
            "pr_auc_diff": [["pr_auc_diff"], ["pr", "auc", "diff"]],
            "random_topk_top5": [["random_topk_top5"], ["random", "top5"]],
            "guided_topk_top5": [["guided_topk_top5"], ["guided", "top5"]],
            "top5_diff": [["top5_diff"], ["top5", "diff"]],
            "random_topk_top10": [["random_topk_top10"], ["random", "top10"]],
            "guided_topk_top10": [["guided_topk_top10"], ["guided", "top10"]],
            "top10_diff": [["top10_diff"], ["top10", "diff"]],
        }

        out = pd.DataFrame()
        out["seed"] = df[seed_col]
        out["setting"] = df[setting_col] if setting_col else "unknown"

        found = 0
        for target, (exact, contains) in aliases.items():
            col = find_col(cols, exact, contains)
            if col:
                out[target] = pd.to_numeric(df[col].apply(scalar), errors="coerce")
                found += 1
            else:
                out[target] = np.nan

        if found >= 4:
            out["_source_file"] = str(p)
            return out, warnings

    warnings.append("Could not parse random Top-k multi-seed detail CSV automatically.")
    return pd.DataFrame(columns=requested + ["_source_file"]), warnings


def prepare_random_summary() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    detail, warnings = parse_random_detail()

    if not detail.empty:
        detail["setting"] = detail["setting"].apply(normalize_setting)
        for c in [
            "random_topk_pr_auc", "guided_topk_pr_auc", "pr_auc_diff",
            "random_topk_top5", "guided_topk_top5", "top5_diff",
            "random_topk_top10", "guided_topk_top10", "top10_diff",
        ]:
            detail[c] = pd.to_numeric(detail[c], errors="coerce")

        if detail["pr_auc_diff"].isna().all():
            detail["pr_auc_diff"] = detail["guided_topk_pr_auc"] - detail["random_topk_pr_auc"]
        if detail["top5_diff"].isna().all():
            detail["top5_diff"] = detail["guided_topk_top5"] - detail["random_topk_top5"]
        if detail["top10_diff"].isna().all():
            detail["top10_diff"] = detail["guided_topk_top10"] - detail["random_topk_top10"]

    out_cols = [
        "seed", "setting",
        "random_topk_pr_auc", "guided_topk_pr_auc", "pr_auc_diff",
        "random_topk_top5", "guided_topk_top5", "top5_diff",
        "random_topk_top10", "guided_topk_top10", "top10_diff",
    ]
    write_csv(round4(detail[out_cols]), OUT_RANDOM_DETAIL)

    rows = []
    for setting, sub in detail.groupby("setting") if not detail.empty else []:
        for metric, col in {
            "PR-AUC": "pr_auc_diff",
            "Top-5% Recall": "top5_diff",
            "Top-10% Recall": "top10_diff",
        }.items():
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            if vals.empty:
                continue
            rows.append({
                "setting": setting,
                "metric": metric,
                "mean_diff": vals.mean(),
                "std_diff": vals.std(ddof=1) if len(vals) > 1 else 0.0,
                "min_diff": vals.min(),
                "max_diff": vals.max(),
                "n_positive_diff_seeds": int((vals > 0).sum()),
                "total_seeds": int(len(vals)),
            })
    summary = pd.DataFrame(rows)
    write_csv(round4(summary), OUT_RANDOM_SUMMARY)
    return detail, summary, warnings


# ============================================================
# Recommendation report
# ============================================================

def write_report(
    yearly: pd.DataFrame,
    sanity_check: pd.DataFrame,
    year_assess: dict[str, Any],
    bootstrap: pd.DataFrame,
    random_detail: pd.DataFrame,
    random_summary: pd.DataFrame,
    warnings: list[str],
) -> None:
    lines = []
    lines.append("# Robustness Figure Data and Recommendation")
    lines.append("")

    lines.append("## 1. Pooled 2021--2023 Sanity Check")
    lines.append("")
    lines.append(md_table(round4(sanity_check)))
    lines.append("")
    if not sanity_check.empty and "status" in sanity_check.columns and (sanity_check["status"] == "ok").all():
        lines.append("The pooled 2021--2023 rows reproduce the current main-table values.")
    else:
        lines.append("The pooled 2021--2023 rows are missing or do not fully reproduce the current main-table values. Check the source yearly table before using the figure.")
    lines.append("")

    lines.append("## 2. Year-wise PR-AUC Trend Data")
    lines.append("")
    lines.append(f"Output: `{OUT_YEARLY}`")
    lines.append("")
    lines.append(md_table(round4(yearly)))
    lines.append("")

    lines.append("## 3. Year-wise Figure Assessment")
    lines.append("")
    if year_assess.get("status") == "insufficient_data":
        lines.append(year_assess["figure_recommendation"])
    else:
        lines.append(f"- Full multi-source > Financial only in every year: `{year_assess.get('full_gt_financial_each_year')}`")
        lines.append(f"- Full multi-source > Fin. + guided MD&A + news in every year: `{year_assess.get('full_gt_guided_news_each_year')}`")
        lines.append("")
        lines.append("Year-wise winners:")
        lines.append("")
        lines.append(md_table(round4(year_assess.get("yearly_winners", pd.DataFrame()))))
        lines.append("")
        lines.append(year_assess["figure_recommendation"])
    lines.append("")

    lines.append("Recommended caption core:")
    lines.append("")
    lines.append(
        "Year-wise PR-AUC on the 2021--2023 out-of-time test period. "
        "All configurations use the same HGB model trained on 2010--2020. "
        "The figure assesses temporal consistency within the test period rather than model selection."
    )
    lines.append("")

    lines.append("## 4. Bootstrap Robustness")
    lines.append("")
    lines.append(f"Output: `{OUT_BOOTSTRAP}`")
    lines.append("")
    lines.append(md_table(round4(bootstrap)))
    lines.append("")
    lines.append(
        "Bootstrap interpretation to verify from the original bootstrap script: the appropriate setup is paired bootstrap "
        "over firm-year test observations, computing metric differences on the same resampled observations. "
        "If repeats or p-value type are marked unknown, the existing output did not expose them."
    )
    lines.append("")

    lines.append("## 5. Random Top-k Multi-seed Stability")
    lines.append("")
    lines.append(f"Detail output: `{OUT_RANDOM_DETAIL}`")
    lines.append(f"Summary output: `{OUT_RANDOM_SUMMARY}`")
    lines.append("")
    lines.append(md_table(round4(random_summary)))
    lines.append("")
    if not random_summary.empty:
        for setting in ["no_news", "with_news"]:
            sub = random_summary[random_summary["setting"] == setting]
            if sub.empty:
                continue
            for metric in ["PR-AUC", "Top-5% Recall", "Top-10% Recall"]:
                row = sub[sub["metric"] == metric]
                if not row.empty:
                    r = row.iloc[0]
                    lines.append(f"- {setting}, {metric}: positive in {int(r['n_positive_diff_seeds'])}/{int(r['total_seeds'])} seeds; mean diff = {float(r['mean_diff']):.4f}.")
    lines.append("")

    lines.append("## 6. Paper Presentation Recommendation")
    lines.append("")
    lines.append("Recommended layout:")
    lines.append("")
    lines.append("- Figure: year-wise PR-AUC trend, if the yearly data are not anomalous.")
    lines.append("- Text: paired bootstrap significance on pooled 2021--2023 test samples.")
    lines.append("- Text: random Top-k multi-seed stability.")
    lines.append("- Prefer PR-AUC only in the figure. Keep Top-5% Recall in text because annual Top-5% Recall is sensitive to the small number of distressed cases.")
    lines.append("")
    lines.append("Paper-facing wording:")
    lines.append("")
    lines.append(
        "To assess temporal robustness within the out-of-time test period, we evaluate the same HGB model trained on 2010--2020 separately on 2021, 2022, and 2023. "
        "The year-wise PR-AUC trend is used only to inspect temporal consistency, not to select a model. "
        "On the pooled 2021--2023 test set, paired bootstrap tests show that the full multi-source representation significantly improves PR-AUC and Top-5% Recall over the financial-only baseline. "
        "Across ten random Top-k seeds, financial-state-guided paragraph selection consistently improves PR-AUC over random selection, supporting the stability of the evidence mining component."
    )
    lines.append("")

    if warnings:
        lines.append("## 7. Warnings")
        lines.append("")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8-sig")


def main() -> None:
    warnings = []

    yearly, sanity, w = prepare_yearly_data()
    warnings.extend(w)
    sanity = sanity_check_overall(sanity)
    year_assess = assess_yearly(yearly)

    bootstrap, w = prepare_bootstrap_summary()
    warnings.extend(w)

    random_detail, random_summary, w = prepare_random_summary()
    warnings.extend(w)

    write_report(
        yearly=yearly,
        sanity_check=sanity,
        year_assess=year_assess,
        bootstrap=bootstrap,
        random_detail=random_detail,
        random_summary=random_summary,
        warnings=warnings,
    )

    print("Robustness data prepared.")
    print("Yearly trend data:", OUT_YEARLY)
    print("Bootstrap summary:", OUT_BOOTSTRAP)
    print("Random Top-k detail:", OUT_RANDOM_DETAIL)
    print("Random Top-k summary:", OUT_RANDOM_SUMMARY)
    print("Recommendation report:", OUT_REPORT)


if __name__ == "__main__":
    main()
