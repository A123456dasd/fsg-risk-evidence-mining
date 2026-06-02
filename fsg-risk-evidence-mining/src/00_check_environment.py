from pathlib import Path
import sys

from utils import RAW_DIR, PROCESSED_DIR, REPORT_DIR, MODEL_DIR

required = [
    RAW_DIR / "firm_basic_info.csv",
    RAW_DIR / "annual_financial_indicators.csv",
    RAW_DIR / "annual_financial_statements.csv",
    RAW_DIR / "specially_processed&modified_files.csv",
    RAW_DIR / "annual_report_tone.csv",
    RAW_DIR / "MD&A",
    RAW_DIR / "财经新闻",
]

print("Python:", sys.version)
print("项目原始数据目录:", RAW_DIR)
for p in required:
    print(("OK   " if p.exists() else "MISS ") + str(p.relative_to(RAW_DIR.parent.parent)))

print("\n输出目录:")
for p in [PROCESSED_DIR, REPORT_DIR, MODEL_DIR]:
    p.mkdir(parents=True, exist_ok=True)
    print("OK   ", p)
