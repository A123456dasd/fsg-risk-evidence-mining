from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"

for d in [RAW_DIR, PROCESSED_DIR, REPORT_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

ENCODINGS = ["utf-8-sig", "utf-8", "gb18030", "gbk"]


def read_csv_auto(path: Path, **kwargs) -> pd.DataFrame:
    """Read a CSV using common Chinese encodings."""
    path = Path(path)
    last_err = None
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, **kwargs)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"无法读取CSV: {path}. 最后错误: {last_err}")


def read_text_auto(path: Path) -> str:
    path = Path(path)
    last_err = None
    for enc in ENCODINGS:
        try:
            return path.read_text(encoding=enc, errors="ignore")
        except Exception as e:
            last_err = e
    raise RuntimeError(f"无法读取文本: {path}. 最后错误: {last_err}")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def normalize_code_value(x) -> Optional[str]:
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    s = re.sub(r"\D", "", s)
    if not s:
        return np.nan
    return s.zfill(6)[-6:]


def normalize_code_column(df: pd.DataFrame, preferred: str = "股票代码") -> pd.DataFrame:
    df = df.copy()
    code_candidates = [preferred, "证券代码", "Scode", "股票代码", "证券代码"]
    found = None
    for c in code_candidates:
        if c in df.columns:
            found = c
            break
    if found is None:
        return df
    if found != preferred:
        df = df.rename(columns={found: preferred})
    df[preferred] = df[preferred].map(normalize_code_value)
    return df


def parse_year_from_date(x) -> Optional[int]:
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if not s:
        return np.nan
    # handles 2010/12/31, 2010-12-31, 20101231, datetime-like strings
    m = re.search(r"(19|20)\d{2}", s)
    if m:
        return int(m.group(0))
    return np.nan


def is_year_end(x) -> bool:
    if pd.isna(x):
        return False
    s = str(x).strip().replace("-", "/")
    if re.search(r"/12/31(?:\s|$)", s):
        return True
    if re.search(r"(19|20)\d{2}1231", s):
        return True
    return False


def add_year_from_date(df: pd.DataFrame, date_col: str, year_col: str = "年份") -> pd.DataFrame:
    df = df.copy()
    if date_col in df.columns:
        df[year_col] = df[date_col].map(parse_year_from_date)
    return df


def find_existing_col(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def drop_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[:, ~df.columns.duplicated()].copy()


def coerce_numeric(df: pd.DataFrame, exclude: Iterable[str] = ("股票代码", "股票简称", "公司简称", "行业名称", "行业代码", "年份")) -> pd.DataFrame:
    df = df.copy()
    exclude = set(exclude)
    for c in df.columns:
        if c not in exclude:
            df[c] = pd.to_numeric(df[c], errors="ignore")
    return df


FINANCIAL_INDUSTRY_KEYWORDS = [
    "银行", "保险", "证券", "金融", "资本市场", "货币金融", "其他金融", "信托", "期货", "基金"
]


def mark_financial_industry(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in ["行业名称", "行业名称C", "行业名称D"] if c in df.columns]
    if not cols:
        return pd.Series(False, index=df.index)
    text = df[cols].fillna("").astype(str).agg(" ".join, axis=1)
    pattern = "|".join(FINANCIAL_INDUSTRY_KEYWORDS)
    return text.str.contains(pattern, regex=True, na=False)


def safe_divide(a, b):
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    return np.where((b == 0) | b.isna(), np.nan, a / b)


def missing_report(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    n = len(df)
    rows = []
    for c in df.columns:
        miss = int(df[c].isna().sum())
        rows.append({
            "表名": table_name,
            "字段名": c,
            "行数": n,
            "缺失数": miss,
            "缺失率": miss / n if n else 0,
            "非空样例": next((str(v)[:80] for v in df[c].dropna().head(3).tolist()), "")
        })
    return pd.DataFrame(rows).sort_values(["表名", "缺失率"], ascending=[True, False])
