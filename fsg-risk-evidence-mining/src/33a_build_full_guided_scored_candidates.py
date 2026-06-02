"""
Step 33a: Build full financial-state-guided scored MD&A paragraph candidates.

Why this script exists:
- Previous Step 33 accidentally used firm-year aggregated features as paragraph-level input.
- The correct bottom-level input is data/processed/mda_evidence_candidates.csv.
- The original scoring logic lives in src/10_build_financial_guided_mda_features.py.
- This script reuses that original logic and outputs a full paragraph-level scored candidate pool.

Input:
1. data/processed/firm_year_dataset_v2.csv
2. data/processed/mda_evidence_candidates.csv
3. src/10_build_financial_guided_mda_features.py

Output:
1. data/processed/mda_financial_guided_scored_candidates.csv
2. outputs/reports/mda_topk_refinement_v2/step33a_scored_candidate_summary.md
3. outputs/reports/mda_topk_refinement_v2/step33a_scored_candidate_schema.csv

Important:
- This does NOT overwrite original final tables.
- It does NOT overwrite mda_financial_guided_evidence_features.csv.
- It does NOT overwrite mda_financial_guided_top_paragraphs.csv.
- It only creates a new full scored paragraph-level candidate file for later refinement.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# Locate project and load original Step 10 logic
# ============================================================

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
STEP10_PATH = SRC_DIR / "10_build_financial_guided_mda_features.py"

if not STEP10_PATH.exists():
    raise RuntimeError(f"Cannot find original Step 10 script: {STEP10_PATH}")

spec = importlib.util.spec_from_file_location("step10_financial_guided_mda", STEP10_PATH)
step10 = importlib.util.module_from_spec(spec)
sys.modules["step10_financial_guided_mda"] = step10
spec.loader.exec_module(step10)


# Reuse project utilities and constants from Step 10.
PROCESSED_DIR = step10.PROCESSED_DIR
REPORT_DIR = step10.REPORT_DIR
MDA_CANDIDATE_PATH = step10.MDA_CANDIDATE_PATH
BASE_DATASET_PATH = step10.BASE_DATASET_PATH
CHUNK_SIZE = int(os.environ.get("STEP33A_CHUNK_SIZE", getattr(step10, "CHUNK_SIZE", 200_000)))

OUT_SCORED_CANDIDATES = PROCESSED_DIR / "mda_financial_guided_scored_candidates.csv"

OUT_DIR = REPORT_DIR / "mda_topk_refinement_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_SUMMARY = OUT_DIR / "step33a_scored_candidate_summary.md"
OUT_SCHEMA = OUT_DIR / "step33a_scored_candidate_schema.csv"

YEAR_START = 2010
YEAR_END = 2023


# ============================================================
# Helpers
# ============================================================

def to_markdown_safe(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def normalize_code_series(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.extract(r"(\d+)", expand=False)
        .fillna("")
        .str.zfill(6)
    )


def write_csv_append(df: pd.DataFrame, path: Path, first: bool) -> None:
    df.to_csv(
        path,
        mode="w" if first else "a",
        header=first,
        index=False,
        encoding="utf-8-sig",
    )


def build_keep_columns(chunk: pd.DataFrame) -> list[str]:
    keep_cols = [
        "股票代码",
        "年份",
        "段落编号",
        "段落长度",
        "风险词数量",
        "风险词密度",
        "通用风险得分",
        "财务弱项匹配得分",
        "财务引导段落得分",
        "文本风险类别命中总数",
    ]

    # Text-risk category hits.
    for risk_type in step10.RISK_TERMS:
        keep_cols.append(f"{risk_type}_文本命中数")

    # Financial weakness scores and flags.
    for risk_type in step10.FINANCIAL_RULES:
        keep_cols.append(f"{risk_type}_财务弱项得分")
        keep_cols.append(f"{risk_type}_财务弱项")
        keep_cols.append(f"{risk_type}_财务匹配贡献")

    # Optional preview only; full text is intentionally not kept to reduce file size.
    if os.environ.get("STEP33A_KEEP_TEXT_PREVIEW", "1") != "0":
        keep_cols.append("段落文本预览")

    return [c for c in keep_cols if c in chunk.columns]


def add_type_specific_match_contributions(chunk: pd.DataFrame) -> pd.DataFrame:
    """Add per-risk-type financial-text alignment contribution.

    This mirrors Step 10's match_score construction:
        text_hit * (0.5 + weakness_flag + weakness_score)

    Keeping these columns allows coverage-aware Top-k to use the same scoring logic
    instead of inventing a new alignment definition.
    """
    for risk_type in step10.FINANCIAL_RULES:
        text_col = f"{risk_type}_文本命中数"
        weak_col = f"{risk_type}_财务弱项"
        weak_score_col = f"{risk_type}_财务弱项得分"
        out_col = f"{risk_type}_财务匹配贡献"

        if text_col not in chunk.columns:
            chunk[out_col] = 0.0
            continue

        text_hit = np.log1p(pd.to_numeric(chunk[text_col], errors="coerce").fillna(0))

        if weak_col in chunk.columns:
            weak = pd.to_numeric(chunk[weak_col], errors="coerce").fillna(0)
        else:
            weak = 0.0

        if weak_score_col in chunk.columns:
            weak_score = pd.to_numeric(chunk[weak_score_col], errors="coerce").fillna(0)
        else:
            weak_score = weak

        chunk[out_col] = text_hit * (0.5 + weak + weak_score)

    return chunk


def classify_output_file(path: Path) -> dict:
    if not path.exists():
        return {"exists": False}

    sample = pd.read_csv(path, nrows=20000, low_memory=False)
    result = {
        "exists": True,
        "sample_rows": len(sample),
        "sample_cols": sample.shape[1],
        "columns": list(sample.columns),
    }

    if {"股票代码", "年份"}.issubset(sample.columns):
        g = sample.groupby(["股票代码", "年份"]).size()
        result.update({
            "firm_year_count_in_sample": int(len(g)),
            "rows_per_firm_year_mean": float(g.mean()) if len(g) else np.nan,
            "rows_per_firm_year_min": float(g.min()) if len(g) else np.nan,
            "rows_per_firm_year_median": float(g.median()) if len(g) else np.nan,
            "rows_per_firm_year_max": float(g.max()) if len(g) else np.nan,
        })

    required_score_cols = [
        "通用风险得分",
        "财务弱项匹配得分",
        "财务引导段落得分",
    ]
    result["has_required_score_columns"] = all(c in sample.columns for c in required_score_cols)

    type_contribution_cols = [
        f"{risk_type}_财务匹配贡献"
        for risk_type in step10.FINANCIAL_RULES
    ]
    result["type_contribution_col_count"] = sum(c in sample.columns for c in type_contribution_cols)

    return result


def make_schema_table(columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        role = "unknown"

        if col in ["股票代码", "年份"]:
            role = "firm-year key"
        elif col in ["段落编号", "段落长度"]:
            role = "paragraph metadata"
        elif col in ["风险词数量", "风险词密度", "文本风险类别命中总数"]:
            role = "generic textual risk intensity"
        elif col in ["通用风险得分"]:
            role = "risk-word-only base score component"
        elif col in ["财务弱项匹配得分", "财务引导段落得分"]:
            role = "financial-state-guided paragraph score"
        elif col.endswith("_文本命中数"):
            role = "risk-category text hit count"
        elif col.endswith("_财务弱项得分") or col.endswith("_财务弱项"):
            role = "firm-year financial weakness signal"
        elif col.endswith("_财务匹配贡献"):
            role = "type-specific financial-text alignment contribution"
        elif col == "段落文本预览":
            role = "text preview"

        rows.append({"column": col, "role": role})

    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================

def main() -> None:
    if not BASE_DATASET_PATH.exists():
        raise RuntimeError(f"Missing base dataset: {BASE_DATASET_PATH}")

    if not MDA_CANDIDATE_PATH.exists():
        raise RuntimeError(f"Missing MD&A candidates: {MDA_CANDIDATE_PATH}")

    print("Step 33a: building full scored paragraph-level candidates")
    print("Project root:", PROJECT_ROOT)
    print("Original Step 10 script:", STEP10_PATH)
    print("Base dataset:", BASE_DATASET_PATH)
    print("MD&A candidates:", MDA_CANDIDATE_PATH)
    print("Output scored candidates:", OUT_SCORED_CANDIDATES)
    print("Chunk size:", CHUNK_SIZE)

    print()
    print("Building financial weakness table using original Step 10 logic...")
    weakness = step10.build_financial_weakness_table()
    weakness["股票代码"] = normalize_code_series(weakness["股票代码"])
    weakness["年份"] = pd.to_numeric(weakness["年份"], errors="coerce")
    weakness = weakness.dropna(subset=["股票代码", "年份"]).copy()
    weakness["年份"] = weakness["年份"].astype(int)
    weakness = weakness.drop_duplicates(["股票代码", "年份"]).copy()

    base_keys = weakness[["股票代码", "年份"]].drop_duplicates().copy()

    print("Financial weakness table:", weakness.shape)
    print("Firm-year keys:", len(base_keys))

    if OUT_SCORED_CANDIDATES.exists():
        OUT_SCORED_CANDIDATES.unlink()

    reader = pd.read_csv(
        MDA_CANDIDATE_PATH,
        encoding="utf-8-sig",
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    total_rows = 0
    matched_rows = 0
    written_rows = 0
    chunk_count = 0
    first_write = True
    group_count_map: dict[tuple[str, int], int] = {}
    schema_columns: list[str] | None = None

    for chunk_id, chunk in enumerate(reader, start=1):
        chunk_count += 1
        total_rows += len(chunk)

        chunk = step10.standardize_candidate_columns(chunk)
        chunk["股票代码"] = normalize_code_series(chunk["股票代码"])
        chunk = chunk[chunk["年份"].between(YEAR_START, YEAR_END)].copy()

        chunk = chunk.merge(
            weakness,
            on=["股票代码", "年份"],
            how="inner",
        )

        if chunk.empty:
            print(f"chunk {chunk_id}: no matched firm-year rows; skipped")
            continue

        matched_rows += len(chunk)

        chunk = step10.count_risk_terms(chunk)
        chunk = step10.score_paragraphs(chunk)
        chunk = add_type_specific_match_contributions(chunk)

        if os.environ.get("STEP33A_KEEP_TEXT_PREVIEW", "1") != "0":
            chunk["段落文本预览"] = chunk["段落文本"].astype(str).str.slice(0, 160)

        keep_cols = build_keep_columns(chunk)
        out = chunk[keep_cols].copy()

        for col in out.columns:
            if col not in ["股票代码", "段落文本预览", "段落编号"]:
                # Keep compatibility with pandas versions where errors="ignore" is invalid/removed.
                # These columns are expected to be numeric after Step 10 scoring.
                try:
                    out[col] = pd.to_numeric(out[col], errors="coerce")
                except Exception:
                    pass

        write_csv_append(out, OUT_SCORED_CANDIDATES, first=first_write)
        first_write = False

        schema_columns = keep_cols
        written_rows += len(out)

        # Update firm-year row counts for summary.
        sizes = out.groupby(["股票代码", "年份"]).size()
        for key, val in sizes.items():
            code, year = key
            group_count_map[(str(code), int(year))] = group_count_map.get((str(code), int(year)), 0) + int(val)

        print(
            f"chunk {chunk_id}: total_input={total_rows:,}, "
            f"matched={matched_rows:,}, written={written_rows:,}, "
            f"current_written={len(out):,}"
        )

    if written_rows == 0:
        raise RuntimeError("No scored candidate rows were generated.")

    print()
    print("Validating output file...")
    inspection = classify_output_file(OUT_SCORED_CANDIDATES)

    schema_df = make_schema_table(schema_columns or [])
    schema_df.to_csv(OUT_SCHEMA, index=False, encoding="utf-8-sig")

    counts = pd.Series(list(group_count_map.values()), dtype=float)
    split_summary = pd.DataFrame({
        "item": [
            "input_candidate_rows",
            "matched_scored_rows",
            "written_scored_rows",
            "chunk_count",
            "firm_year_keys_with_scored_candidates",
            "rows_per_firm_year_mean",
            "rows_per_firm_year_min",
            "rows_per_firm_year_median",
            "rows_per_firm_year_max",
            "score_column_check",
            "type_contribution_column_count",
        ],
        "value": [
            total_rows,
            matched_rows,
            written_rows,
            chunk_count,
            len(group_count_map),
            counts.mean() if len(counts) else np.nan,
            counts.min() if len(counts) else np.nan,
            counts.median() if len(counts) else np.nan,
            counts.max() if len(counts) else np.nan,
            inspection.get("has_required_score_columns"),
            inspection.get("type_contribution_col_count"),
        ],
    })

    lines = []
    lines.append("# Step 33a Scored Candidate Summary")
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append(
        "This step builds a full paragraph-level financial-state-guided scored candidate pool "
        "from `mda_evidence_candidates.csv` using the original scoring logic in "
        "`src/10_build_financial_guided_mda_features.py`."
    )
    lines.append("")
    lines.append("## Inputs and Outputs")
    lines.append("")
    lines.append(f"- Original scoring script: `{STEP10_PATH}`")
    lines.append(f"- Base dataset: `{BASE_DATASET_PATH}`")
    lines.append(f"- Raw paragraph candidates: `{MDA_CANDIDATE_PATH}`")
    lines.append(f"- Output scored candidates: `{OUT_SCORED_CANDIDATES}`")
    lines.append(f"- Output schema: `{OUT_SCHEMA}`")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(to_markdown_safe(split_summary))
    lines.append("")
    lines.append("## Output File Inspection")
    lines.append("")
    inspect_df = pd.DataFrame([{
        k: v for k, v in inspection.items()
        if k != "columns"
    }])
    lines.append(to_markdown_safe(inspect_df))
    lines.append("")
    lines.append("## Schema")
    lines.append("")
    lines.append(to_markdown_safe(schema_df))
    lines.append("")
    lines.append("## Next Step")
    lines.append("")
    lines.append(
        "If `has_required_score_columns=True` and rows per firm-year are clearly greater than 10 on average, "
        "this file is suitable for Step 33b validation-selected k and coverage-aware Top-k refinement."
    )

    OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8-sig")

    print()
    print("Step 33a completed.")
    print("Scored candidates:", OUT_SCORED_CANDIDATES)
    print("Summary:", OUT_SUMMARY)
    print("Schema:", OUT_SCHEMA)


if __name__ == "__main__":
    main()
