"""
Step 34b: FT-Transformer-only neural tabular baseline check.

Purpose:
- Run only the FT-Transformer part of Step 34.
- Avoid rerunning MLP after the MLP-only check has already finished.
- Keep the same protocol, feature definition, preprocessing, metrics, and output logic
  as src/34_neural_tabular_baselines.py.

Why this fixed version exists:
- Some versions of src/34_neural_tabular_baselines.py define helper functions with positional
  arguments rather than keyword argument names such as feature_group_name.
- This wrapper uses positional calls to stay compatible with that version.

Run:
    python src/34b_ft_transformer_only.py

Full FT-Transformer experiment:
    Remove-Item Env:STEP34_MAX_EPOCHS -ErrorAction SilentlyContinue
    Remove-Item Env:STEP34_BATCH_SIZE -ErrorAction SilentlyContinue
    Remove-Item Env:STEP34_SKIP_FTT -ErrorAction SilentlyContinue
    $env:STEP34_FORCE_FULL_FTT="1"
    python src/34b_ft_transformer_only.py
    Remove-Item Env:STEP34_FORCE_FULL_FTT

Outputs:
- outputs/reports/neural_tabular_baselines_ftt_only/
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent
STEP34_PATH = SRC_DIR / "34_neural_tabular_baselines.py"

if not STEP34_PATH.exists():
    raise RuntimeError(f"Missing required base script: {STEP34_PATH}")

spec = importlib.util.spec_from_file_location("step34_neural_tabular_baselines", STEP34_PATH)
step34 = importlib.util.module_from_spec(spec)
sys.modules["step34_neural_tabular_baselines"] = step34
spec.loader.exec_module(step34)


# Redirect outputs to a separate FT-only directory.
step34.OUT_DIR = step34.REPORT_DIR / "neural_tabular_baselines_ftt_only"
step34.OUT_DIR.mkdir(parents=True, exist_ok=True)

step34.OUT_FEATURE_MANIFEST = step34.OUT_DIR / "neural_feature_manifest.csv"
step34.OUT_VALIDATION_RUNS = step34.OUT_DIR / "neural_validation_all_runs.csv"
step34.OUT_SELECTED_CONFIGS = step34.OUT_DIR / "neural_selected_configs.csv"
step34.OUT_PROTOCOL_A_TEST = step34.OUT_DIR / "neural_protocol_a_test_results.csv"
step34.OUT_PROTOCOL_B_TEST = step34.OUT_DIR / "neural_protocol_b_refit_test_results.csv"
step34.OUT_SUMMARY_TABLE = step34.OUT_DIR / "neural_summary_table.csv"
step34.OUT_SUMMARY_MD = step34.OUT_DIR / "neural_tabular_baseline_summary.md"


def main() -> None:
    print("Step 34b: FT-Transformer-only neural tabular baseline check")
    print("Base Step 34 script:", STEP34_PATH)
    print("Output directory:", step34.OUT_DIR)

    if not step34.TORCH_AVAILABLE:
        step34.write_torch_unavailable_summary()
        print("PyTorch unavailable. Summary written:", step34.OUT_SUMMARY_MD)
        return

    device = step34.torch.device("cuda" if step34.torch.cuda.is_available() else "cpu")
    print("Device:", device)

    df = step34.load_base_dataset()
    print("Dataset shape:", df.shape)
    print("Year range:", df["年份"].min(), "-", df["年份"].max())
    print("Target distribution:")
    print(df[step34.TARGET_COL].value_counts())

    split_counts = [
        step34.split_summary(df, "Development train", step34.DEV_TRAIN_START, step34.DEV_TRAIN_END),
        step34.split_summary(df, "Validation", step34.VAL_START, step34.VAL_END),
        step34.split_summary(df, "Final refit train", step34.FINAL_TRAIN_START, step34.FINAL_TRAIN_END),
        step34.split_summary(df, "Final test", step34.TEST_START, step34.TEST_END),
    ]
    for s in split_counts:
        if s["samples"] == 0 or s["positives"] == 0:
            raise RuntimeError(f"Invalid split with zero samples or positives: {s}")

    groups, feature_manifest, warnings_list = step34.split_feature_components(df)
    step34.save_csv(feature_manifest, step34.OUT_FEATURE_MANIFEST)

    full_count = int(feature_manifest[
        (feature_manifest["feature_group"] == "Full multi-source evidence")
        & (feature_manifest["component"] == "all_candidate_numeric_cols")
    ]["feature_count"].iloc[0])

    if full_count < 200 and step34.os.environ.get("STEP34_ALLOW_SMALL_FEATURE_COUNT", "0") != "1":
        raise RuntimeError(
            f"Full multi-source feature count is suspiciously low: {full_count}. "
            "Set STEP34_ALLOW_SMALL_FEATURE_COUNT=1 only after manual verification."
        )

    all_configs = step34.get_model_configs(device.type)
    ftt_configs = [cfg for cfg in all_configs if cfg.family == "FTTransformer"]

    if not ftt_configs:
        raise RuntimeError(
            "No FT-Transformer configs were scheduled. "
            "Please make sure STEP34_SKIP_FTT is not set to 1."
        )

    print("Scheduled FT-Transformer configs:")
    for cfg in ftt_configs:
        print("  ", cfg.family, cfg.config_id, cfg.params)

    group_name = "Full multi-source evidence"
    feature_cols = groups[group_name]

    print(f"\nRunning FT-Transformer baselines for feature group: {group_name}")
    print(f"Feature count: {len(feature_cols)}")

    # Use positional calls for compatibility with different Step 34 function signatures.
    validation_runs = step34.run_validation_selection(
        df,
        group_name,
        feature_cols,
        ftt_configs,
        device,
    )
    step34.save_csv(step34.round4_df(validation_runs), step34.OUT_VALIDATION_RUNS)

    selected_configs = step34.select_configs(validation_runs)
    step34.save_csv(step34.round4_df(selected_configs), step34.OUT_SELECTED_CONFIGS)

    protocol_a = step34.run_protocol_a_test(
        df,
        group_name,
        feature_cols,
        selected_configs,
        device,
    )
    step34.save_csv(step34.round4_df(protocol_a), step34.OUT_PROTOCOL_A_TEST)

    protocol_b = step34.run_protocol_b_refit(
        df,
        group_name,
        feature_cols,
        selected_configs,
        device,
    )
    step34.save_csv(step34.round4_df(protocol_b), step34.OUT_PROTOCOL_B_TEST)

    summary_table = step34.build_summary_table(protocol_a, protocol_b)
    step34.save_csv(step34.round4_df(summary_table), step34.OUT_SUMMARY_TABLE)

    checks = step34.build_decision_checks(summary_table)
    step34.save_csv(step34.round4_df(checks), step34.OUT_DIR / "neural_decision_checks.csv")

    # Positional write_summary call for compatibility.
    step34.write_summary(
        df,
        feature_manifest,
        selected_configs,
        protocol_a,
        protocol_b,
        summary_table,
        checks,
        warnings_list,
        str(device),
        ftt_configs,
    )

    print("\nStep 34b completed.")
    print("Feature manifest:", step34.OUT_FEATURE_MANIFEST)
    print("Validation runs:", step34.OUT_VALIDATION_RUNS)
    print("Selected configs:", step34.OUT_SELECTED_CONFIGS)
    print("Protocol A:", step34.OUT_PROTOCOL_A_TEST)
    print("Protocol B:", step34.OUT_PROTOCOL_B_TEST)
    print("Summary table:", step34.OUT_SUMMARY_TABLE)
    print("Summary markdown:", step34.OUT_SUMMARY_MD)


if __name__ == "__main__":
    main()
