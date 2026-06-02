import re
from pathlib import Path
import pandas as pd

from utils import RAW_DIR, PROCESSED_DIR, read_text_auto, save_csv

RISK_KEYWORDS = [
    "风险", "不确定", "亏损", "下滑", "下降", "减少", "恶化", "压力", "困难", "挑战",
    "债务", "偿债", "融资", "借款", "逾期", "违约", "流动性", "资金", "现金流",
    "减值", "坏账", "应收账款", "存货", "担保", "诉讼", "仲裁", "处罚", "监管",
    "退市", "停产", "破产", "重整", "产能过剩", "市场需求", "成本上升"
]


def split_paragraphs(text: str):
    # First split by line breaks. If a line is too long, further split by Chinese sentence punctuation.
    candidates = []
    for part in re.split(r"[\r\n]+", text):
        part = part.strip()
        if len(part) > 500:
            candidates.extend([p.strip() for p in re.split(r"(?<=[。；;])", part) if p.strip()])
        elif part:
            candidates.append(part)
    # filter boilerplate / too short / mostly numbers
    clean = []
    for p in candidates:
        if len(p) < 30:
            continue
        digit_ratio = sum(ch.isdigit() for ch in p) / max(len(p), 1)
        if digit_ratio > 0.55:
            continue
        clean.append(p)
    return clean


def risk_count(text: str) -> int:
    return sum(text.count(k) for k in RISK_KEYWORDS)


def main():
    idx_path = PROCESSED_DIR / "mda_text_index.csv"
    if not idx_path.exists():
        raise RuntimeError("请先运行 04_build_mda_features.py")
    idx = pd.read_csv(idx_path, encoding="utf-8-sig")
    rows = []
    for _, r in idx.iterrows():
        rel = r.get("MD&A文本路径")
        if pd.isna(rel):
            continue
        path = RAW_DIR / str(rel)
        if not path.exists():
            continue
        text = read_text_auto(path)
        paras = split_paragraphs(text)
        for j, p in enumerate(paras, 1):
            rc = risk_count(p)
            rows.append({
                "股票代码": r["股票代码"],
                "年份": int(r["年份"]),
                "段落编号": j,
                "段落文本": p,
                "段落长度": len(p),
                "风险词数量": rc,
                "风险词密度": rc / max(len(p), 1),
                "MD&A文本路径": rel,
            })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["股票代码", "年份", "风险词数量", "风险词密度"], ascending=[True, True, False, False])
    save_csv(out, PROCESSED_DIR / "mda_evidence_candidates.csv")
    print("已输出:", PROCESSED_DIR / "mda_evidence_candidates.csv", "候选段落数:", len(out))


if __name__ == "__main__":
    main()
