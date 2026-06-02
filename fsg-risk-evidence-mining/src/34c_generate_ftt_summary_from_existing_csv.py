"""
Step 34c: Generate FT-Transformer summary markdown from existing CSV outputs.

Use this when src/34b_ft_transformer_only.py finished the FT-Transformer runs and wrote CSVs,
but failed only at the final markdown summary step due to a wrapper/signature mismatch.

Run:
    python src/34c_generate_ftt_summary_from_existing_csv.py

Input directory:
    outputs/reports/neural_tabular_baselines_ftt_only/

Output:
    outputs/reports/neural_tabular_baselines_ftt_only/neural_tabular_baseline_summary.md

This script does NOT rerun any model.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs" / "reports" / "neural_tabular_baselines_ftt_only"

FEATURE_MANIFEST = OUT_DIR / "neural_feature_manifest.csv"
VALIDATION_RUNS = OUT_DIR / "neural_validation_all_runs.csv"
SELECTED_CONFIGS = OUT_DIR / "neural_selected_configs.csv"
PROTOCOL_A = OUT_DIR / "neural_protocol_a_test_results.csv"
PROTOCOL_B = OUT_DIR / "neural_protocol_b_refit_test_results.csv"
SUMMARY_TABLE = OUT_DIR / "neural_summary_table.csv"
DECISION_CHECKS = OUT_DIR / "neural_decision_checks.csv"
SUMMARY_MD = OUT_DIR / "neural_tabular_baseline_summary.md"

HGB_ORIGINAL = {
    "AUC": 0.8819,
    "PR_AUC": 0.2790,
    "Top5%Recall": 0.5015,
    "Top10%Recall": 0.6358,
}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def safe_markdown(df: pd.DataFrame) -> str:
    if df.empty:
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


def recompute_decision_checks(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []

    ftt_b = summary[
        (summary.get("model", "") == "FTTransformer")
        & (summary.get("protocol", "") == "B_refit_2010_2020_fixed_epoch")
    ].copy()

    if ftt_b.empty:
        rows.append({
            "check_id": "FTTransformer_exceeds_HGB",
            "status": "WARNING",
            "description": "FT-Transformer Protocol B vs HGB",
            "note": "No Protocol B result is available.",
            "delta_PR_AUC_vs_HGB": np.nan,
            "delta_Top5_vs_HGB": np.nan,
            "PR_AUC_std": np.nan,
        })
    else:
        r = ftt_b.iloc[0]
        pr_delta = float(r.get("delta_PR_AUC_vs_HGB", r.get("PR_AUC_mean", np.nan) - HGB_ORIGINAL["PR_AUC"]))
        top5_delta = float(r.get("delta_Top5_vs_HGB", r.get("Top5%Recall_mean", np.nan) - HGB_ORIGINAL["Top5%Recall"]))
        pr_std = float(r.get("PR_AUC_std", np.nan))

        if pr_delta >= 0.01 and top5_delta >= 0 and (np.isnan(pr_std) or pr_std <= 0.03):
            status = "PASS"
            note = "FT-Transformer improves PR-AUC by at least 0.01, keeps Top-5% Recall, and is not highly unstable."
        elif pr_delta > 0 or top5_delta > 0:
            status = "WARNING"
            note = "FT-Transformer improves at least one metric, but not strongly enough to replace or highlight as superior."
        else:
            status = "FAIL"
            note = "FT-Transformer does not outperform HGB on the main rare-event ranking criteria."

        rows.append({
            "check_id": "FTTransformer_exceeds_HGB",
            "status": status,
            "description": "FT-Transformer Protocol B vs HGB",
            "note": note,
            "delta_PR_AUC_vs_HGB": pr_delta,
            "delta_Top5_vs_HGB": top5_delta,
            "PR_AUC_std": pr_std,
        })

    neural = summary[summary.get("model", pd.Series(dtype=str)).isin(["FTTransformer"])].copy()
    if neural.empty:
        stability_status = "WARNING"
        stability_note = "No FT-Transformer results are available."
        max_std = np.nan
    else:
        max_std = float(pd.to_numeric(neural["PR_AUC_std"], errors="coerce").max())
        if max_std <= 0.03:
            stability_status = "PASS"
            stability_note = "PR-AUC standard deviations are within a reasonable range."
        elif max_std <= 0.05:
            stability_status = "WARNING"
            stability_note = "FT-Transformer results show moderate seed variability."
        else:
            stability_status = "FAIL"
            stability_note = "FT-Transformer results appear unstable across seeds."

    rows.append({
        "check_id": "ftt_stability",
        "status": stability_status,
        "description": "FT-Transformer seed stability",
        "note": stability_note,
        "delta_PR_AUC_vs_HGB": np.nan,
        "delta_Top5_vs_HGB": np.nan,
        "PR_AUC_std": max_std,
    })

    ftt_strong = any(r["check_id"] == "FTTransformer_exceeds_HGB" and r["status"] == "PASS" for r in rows)
    if ftt_strong:
        placement_status = "PASS"
        placement_note = (
            "FT-Transformer can be reported as an additional model comparison, "
            "but HGB should remain the primary model because the paper's contribution is evidence construction."
        )
    else:
        placement_status = "WARNING"
        placement_note = (
            "FT-Transformer does not clearly surpass HGB. It may be reported in supplementary material "
            "or omitted; this supports keeping HGB as the primary classifier."
        )

    rows.append({
        "check_id": "paper_placement",
        "status": placement_status,
        "description": "Whether to report FT-Transformer in the paper",
        "note": placement_note,
        "delta_PR_AUC_vs_HGB": np.nan,
        "delta_Top5_vs_HGB": np.nan,
        "PR_AUC_std": np.nan,
    })

    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_manifest = read_csv(FEATURE_MANIFEST)
    selected_configs = read_csv(SELECTED_CONFIGS)
    protocol_a = read_csv(PROTOCOL_A)
    protocol_b = read_csv(PROTOCOL_B)
    summary_table = read_csv(SUMMARY_TABLE)
    decision_checks = read_csv(DECISION_CHECKS)

    if summary_table.empty:
        raise RuntimeError(f"Missing or empty summary table: {SUMMARY_TABLE}")

    if decision_checks.empty:
        decision_checks = recompute_decision_checks(summary_table)
        decision_checks.to_csv(DECISION_CHECKS, index=False, encoding="utf-8-sig")

    ftt_b = summary_table[
        (summary_table.get("model", "") == "FTTransformer")
        & (summary_table.get("protocol", "") == "B_refit_2010_2020_fixed_epoch")
    ].copy()

    if not ftt_b.empty:
        r = ftt_b.iloc[0]
        pr = float(r.get("PR_AUC_mean", np.nan))
        top5 = float(r.get("Top5%Recall_mean", np.nan))
        pr_delta = pr - HGB_ORIGINAL["PR_AUC"]
        top5_delta = top5 - HGB_ORIGINAL["Top5%Recall"]

        if pr_delta >= 0.01 and top5_delta >= 0:
            wording = (
                "A neural tabular predictor further improves rare-event ranking on the full multi-source evidence "
                "representation. We report it as an additional predictor rather than the primary model, since the main "
                "contribution of this paper is the financial-state-guided evidence mining framework rather than a new "
                "neural architecture."
            )
        else:
            wording = (
                "As an additional neural tabular baseline, we evaluate an FT-Transformer on the same full multi-source "
                "firm-year evidence representation. The FT-Transformer does not outperform HistGradientBoosting in "
                "PR-AUC or Top-5% Recall under the refit protocol, so we keep HistGradientBoosting as the primary "
                "classifier."
            )
    else:
        wording = (
            "The FT-Transformer experiment did not produce a complete Protocol B result, so it is not used in the paper."
        )

    lines = []
    lines.append("# FT-Transformer Tabular Baseline Summary")
    lines.append("")
    lines.append("## 1. Purpose")
    lines.append("")
    lines.append(
        "This is an FT-Transformer-only neural tabular baseline check on the same firm-year full multi-source "
        "evidence representation. It does not use raw MD&A text or raw news text and is not intended to replace "
        "the paper's primary financial-state-guided evidence mining framework."
    )
    lines.append("")
    lines.append("## 2. Feature Summary")
    lines.append("")
    if not feature_manifest.empty:
        cols = [c for c in ["feature_group", "component", "feature_count", "first_50_features"] if c in feature_manifest.columns]
        lines.append(safe_markdown(feature_manifest[cols]))
    else:
        lines.append("(feature manifest missing)")
    lines.append("")
    lines.append("## 3. Selected Config")
    lines.append("")
    if not selected_configs.empty:
        cols = [
            "feature_group", "family", "config_id", "n_seeds",
            "mean_validation_AUC", "mean_validation_PR_AUC",
            "mean_validation_Top5%Recall", "mean_validation_Top10%Recall",
            "std_validation_PR_AUC", "selected_fixed_epoch", "params_json",
        ]
        cols = [c for c in cols if c in selected_configs.columns]
        lines.append(safe_markdown(round4(selected_configs[cols])))
    else:
        lines.append("(selected config missing)")
    lines.append("")
    lines.append("## 4. Main Comparison with HGB")
    lines.append("")
    lines.append(
        "Original HGB full multi-source result: AUC=0.8819, PR-AUC=0.2790, "
        "Top-5% Recall=0.5015, Top-10% Recall=0.6358."
    )
    lines.append("")
    lines.append(safe_markdown(round4(summary_table)))
    lines.append("")
    lines.append("## 5. Protocol A Test Results by Seed")
    lines.append("")
    lines.append(safe_markdown(round4(protocol_a)))
    lines.append("")
    lines.append("## 6. Protocol B Refit Test Results by Seed")
    lines.append("")
    lines.append(safe_markdown(round4(protocol_b)))
    lines.append("")
    lines.append("## 7. Decision Checks")
    lines.append("")
    lines.append(safe_markdown(round4(decision_checks)))
    lines.append("")
    lines.append("## 8. Paper-facing Wording Suggestion")
    lines.append("")
    lines.append(wording)
    lines.append("")
    lines.append("## 9. Output Files")
    lines.append("")
    lines.append(f"- Validation runs: `{VALIDATION_RUNS}`")
    lines.append(f"- Selected configs: `{SELECTED_CONFIGS}`")
    lines.append(f"- Protocol A test results: `{PROTOCOL_A}`")
    lines.append(f"- Protocol B refit test results: `{PROTOCOL_B}`")
    lines.append(f"- Summary table: `{SUMMARY_TABLE}`")
    lines.append(f"- Decision checks: `{DECISION_CHECKS}`")

    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8-sig")
    print("Summary written:", SUMMARY_MD)


if __name__ == "__main__":
    main()
