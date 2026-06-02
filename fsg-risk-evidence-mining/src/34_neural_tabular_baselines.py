"""
Step 34: Neural tabular baseline check.

This script evaluates MLP and a simplified FT-Transformer on the same firm-year
full multi-source tabular evidence representation. It is a robustness/model-
comparison check, not a replacement for the financial-state-guided MD&A evidence
mining method.

Run:
    python src/34_neural_tabular_baselines.py

Outputs:
    outputs/reports/neural_tabular_baselines/

Optional environment switches:
    STEP34_SKIP_FTT=1
    STEP34_FORCE_FULL_FTT=1
    STEP34_RUN_FINANCIAL_ONLY=1
    STEP34_MAX_EPOCHS=200
    STEP34_BATCH_SIZE=512
    STEP34_PATIENCE=20
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from utils import PROCESSED_DIR, REPORT_DIR, read_csv_auto, save_csv, normalize_code_column

warnings.filterwarnings("ignore")

TARGET_COL = "risk_label_next_year"
BASE_DATASET_PATH = PROCESSED_DIR / "firm_year_dataset_v3.csv"
OUT_DIR = REPORT_DIR / "neural_tabular_baselines"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FEATURE_MANIFEST = OUT_DIR / "neural_feature_manifest.csv"
OUT_VALIDATION_RUNS = OUT_DIR / "neural_validation_all_runs.csv"
OUT_SELECTED_CONFIGS = OUT_DIR / "neural_selected_configs.csv"
OUT_PROTOCOL_A_TEST = OUT_DIR / "neural_protocol_a_test_results.csv"
OUT_PROTOCOL_B_TEST = OUT_DIR / "neural_protocol_b_refit_test_results.csv"
OUT_SUMMARY_TABLE = OUT_DIR / "neural_summary_table.csv"
OUT_CHECKS = OUT_DIR / "neural_decision_checks.csv"
OUT_SUMMARY_MD = OUT_DIR / "neural_tabular_baseline_summary.md"

DEV_TRAIN_START, DEV_TRAIN_END = 2010, 2018
VAL_START, VAL_END = 2019, 2020
FINAL_TRAIN_START, FINAL_TRAIN_END = 2010, 2020
TEST_START, TEST_END = 2021, 2023

SEEDS = [42, 2024, 2026]
MAX_EPOCHS = int(os.environ.get("STEP34_MAX_EPOCHS", "200"))
PATIENCE = int(os.environ.get("STEP34_PATIENCE", "20"))
MIN_DELTA = float(os.environ.get("STEP34_MIN_DELTA", "1e-5"))
BATCH_SIZE = int(os.environ.get("STEP34_BATCH_SIZE", "512"))
RUN_FINANCIAL_ONLY = os.environ.get("STEP34_RUN_FINANCIAL_ONLY", "0") == "1"
SKIP_FTT = os.environ.get("STEP34_SKIP_FTT", "0") == "1"
FORCE_FULL_FTT = os.environ.get("STEP34_FORCE_FULL_FTT", "0") == "1"

HGB_ORIGINAL = {"AUC": 0.8819, "PR_AUC": 0.2790, "Top5%Recall": 0.5015, "Top10%Recall": 0.6358}

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except Exception as e:
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = repr(e)


@dataclass
class NeuralConfig:
    family: str
    config_id: str
    params: dict[str, Any]


def safe_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def round4_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce").round(4)
    return out


def normalize_code_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.extract(r"(\d+)", expand=False).fillna("").str.zfill(6)


def safe_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def dedup(cols: list[str]) -> list[str]:
    seen, out = set(), []
    for c in cols:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def contains_any(col: str, patterns: list[str]) -> bool:
    s = str(col)
    sl = s.lower()
    return any(p.lower() in sl or p in s for p in patterns)


def topk_recall(y_true: np.ndarray, y_score: np.ndarray, top_ratio: float) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    positives = int(y_true.sum())
    if positives == 0:
        return np.nan
    k = max(1, int(len(y_true) * top_ratio))
    top_idx = np.argsort(-y_score)[:k]
    return float(y_true[top_idx].sum() / positives)


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    out = {
        "AUC": np.nan,
        "PR_AUC": np.nan,
        "Top5%Recall": topk_recall(y_true, y_score, 0.05),
        "Top10%Recall": topk_recall(y_true, y_score, 0.10),
    }
    if len(np.unique(y_true)) >= 2:
        out["AUC"] = float(roc_auc_score(y_true, y_score))
        out["PR_AUC"] = float(average_precision_score(y_true, y_score))
    return out


def split_summary(df: pd.DataFrame, name: str, start: int, end: int) -> dict[str, Any]:
    sub = df[df["年份"].between(start, end)]
    n = len(sub)
    pos = int(sub[TARGET_COL].sum()) if n else 0
    return {"split": name, "years": f"{start}-{end}", "samples": n, "positives": pos, "positive_ratio": pos / n if n else np.nan}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def load_base_dataset() -> pd.DataFrame:
    if not BASE_DATASET_PATH.exists():
        raise RuntimeError(f"Missing base dataset: {BASE_DATASET_PATH}")
    df = read_csv_auto(BASE_DATASET_PATH)
    df = normalize_code_column(df)
    for col in ["股票代码", "年份", TARGET_COL]:
        if col not in df.columns:
            raise RuntimeError(f"Missing required column: {col}")
    df["股票代码"] = normalize_code_series(df["股票代码"])
    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=["股票代码", "年份", TARGET_COL]).copy()
    df["年份"] = df["年份"].astype(int)
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df[df["年份"].between(2010, 2023)].copy()


def is_numeric_usable(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and safe_numeric(df[col]).notna().sum() > 0


def get_candidate_numeric_cols(df: pd.DataFrame) -> list[str]:
    exclude_cols = {TARGET_COL, "股票代码", "证券代码", "年份", "统计截止日期", "会计年度", "执行日期", "变动公布日期", "事件年份", "label", "target"}
    exclude_keywords = ["简称", "名称", "中文全称", "主营业务", "统一社会信用代码", "路径", "文本", "公告内容", "变动原因", "行业代码", "行业名称"]
    cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        s = str(col)
        if "next_year" in s.lower() or "未来" in s or "下一年" in s:
            continue
        if any(k in s for k in exclude_keywords):
            continue
        if is_numeric_usable(df, col):
            cols.append(col)
    return dedup(cols)


def split_feature_components(df: pd.DataFrame) -> tuple[dict[str, list[str]], pd.DataFrame, list[str]]:
    candidate_cols = get_candidate_numeric_cols(df)
    tone_keywords = ["年报", "LM", "台大", "TONE", "Tone", "tone", "annual_tone", "语气"]
    news_keywords = ["新闻", "网络", "报刊", "情感", "原创", "标题提及", "正文提及", "媒体", "no_news", "舆情"]
    original_mda_keywords = ["MD&A", "MDA", "mda", "正面词汇", "负面词汇", "文字数量", "词汇数量", "句子数量", "经营分析"]
    guided_mda_cols = [c for c in candidate_cols if c.startswith("fg_mda_") or c.startswith("_fg_mda") or "财务引导" in c]
    non_guided_mda_cols = [c for c in candidate_cols if c.startswith("ng_risk_mda") or c.startswith("ng_random_mda") or c.startswith("ms_random_mda")]
    topk_cols = set(guided_mda_cols + non_guided_mda_cols)
    tone_cols = [c for c in candidate_cols if contains_any(c, tone_keywords) and c not in topk_cols]
    news_cols = [c for c in candidate_cols if contains_any(c, news_keywords) and c not in topk_cols]
    original_mda_cols = [c for c in candidate_cols if contains_any(c, original_mda_keywords) and c not in topk_cols and c not in tone_cols and c not in news_cols]
    used = set(tone_cols + news_cols + original_mda_cols + guided_mda_cols + non_guided_mda_cols)
    financial_cols = [c for c in candidate_cols if c not in used]
    groups = {"Full multi-source evidence": candidate_cols, "Financial only": financial_cols}
    manifest_rows = [
        {"feature_group": "Full multi-source evidence", "component": "all_candidate_numeric_cols", "feature_count": len(candidate_cols), "feature_names": " | ".join(candidate_cols), "first_50_features": " | ".join(candidate_cols[:50])},
        {"feature_group": "Financial only", "component": "financial_cols", "feature_count": len(financial_cols), "feature_names": " | ".join(financial_cols), "first_50_features": " | ".join(financial_cols[:50])},
        {"feature_group": "Full multi-source evidence", "component": "guided_mda_cols", "feature_count": len(guided_mda_cols), "feature_names": " | ".join(guided_mda_cols), "first_50_features": " | ".join(guided_mda_cols[:50])},
        {"feature_group": "Full multi-source evidence", "component": "non_guided_mda_cols", "feature_count": len(non_guided_mda_cols), "feature_names": " | ".join(non_guided_mda_cols), "first_50_features": " | ".join(non_guided_mda_cols[:50])},
        {"feature_group": "Full multi-source evidence", "component": "original_mda_cols", "feature_count": len(original_mda_cols), "feature_names": " | ".join(original_mda_cols), "first_50_features": " | ".join(original_mda_cols[:50])},
        {"feature_group": "Full multi-source evidence", "component": "annual_report_tone_cols", "feature_count": len(tone_cols), "feature_names": " | ".join(tone_cols), "first_50_features": " | ".join(tone_cols[:50])},
        {"feature_group": "Full multi-source evidence", "component": "news_cols", "feature_count": len(news_cols), "feature_names": " | ".join(news_cols), "first_50_features": " | ".join(news_cols[:50])},
    ]
    warnings_list = []
    if len(candidate_cols) < 200:
        warnings_list.append(f"Full multi-source feature_count={len(candidate_cols)} is lower than expected. Verify feature discovery.")
    if len(guided_mda_cols) == 0:
        warnings_list.append("No guided MD&A feature columns were discovered.")
    if len(news_cols) == 0:
        warnings_list.append("No news feature columns were discovered.")
    return groups, pd.DataFrame(manifest_rows), warnings_list


def get_split_df(df: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    return df[df["年份"].between(start, end)].copy()


def make_preprocessed_arrays(train_df: pd.DataFrame, eval_dfs: dict[str, pd.DataFrame], feature_cols: list[str]):
    cols = [c for c in feature_cols if c in train_df.columns]
    x_train_raw = train_df[cols].copy()
    for c in cols:
        x_train_raw[c] = safe_numeric(x_train_raw[c])
    valid_cols = [c for c in cols if x_train_raw[c].notna().sum() > 0]
    if not valid_cols:
        raise RuntimeError("No valid numeric features after preprocessing.")
    x_train_raw = x_train_raw[valid_cols]
    y_train = train_df[TARGET_COL].astype(int).values
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(imputer.fit_transform(x_train_raw)).astype(np.float32)
    eval_arrays = {}
    for name, edf in eval_dfs.items():
        x_raw = edf[valid_cols].copy()
        for c in valid_cols:
            x_raw[c] = safe_numeric(x_raw[c])
        x = scaler.transform(imputer.transform(x_raw)).astype(np.float32)
        y = edf[TARGET_COL].astype(int).values
        eval_arrays[name] = (x, y)
    return x_train, y_train, eval_arrays, valid_cols


if TORCH_AVAILABLE:
    class MLP(nn.Module):
        def __init__(self, n_features, hidden_dims, dropout, activation="gelu", batch_norm=True):
            super().__init__()
            layers, in_dim = [], n_features
            for h in hidden_dims:
                layers.append(nn.Linear(in_dim, h))
                if batch_norm:
                    layers.append(nn.BatchNorm1d(h))
                layers.append(nn.ReLU() if activation.lower() == "relu" else nn.GELU())
                layers.append(nn.Dropout(dropout))
                in_dim = h
            layers.append(nn.Linear(in_dim, 1))
            self.net = nn.Sequential(*layers)
        def forward(self, x):
            return self.net(x).squeeze(-1)

    class FTTransformer(nn.Module):
        def __init__(self, n_features, d_token, n_layers, n_heads, dropout, head_hidden=128):
            super().__init__()
            self.feature_weight = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
            self.feature_bias = nn.Parameter(torch.zeros(n_features, d_token))
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
            layer = nn.TransformerEncoderLayer(d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 4, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
            self.norm = nn.LayerNorm(d_token)
            self.head = nn.Sequential(nn.Linear(d_token, head_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(head_hidden, 1))
        def forward(self, x):
            tokens = x.unsqueeze(-1) * self.feature_weight.unsqueeze(0) + self.feature_bias.unsqueeze(0)
            cls = self.cls_token.expand(x.size(0), -1, -1)
            out = self.encoder(torch.cat([cls, tokens], dim=1))
            return self.head(self.norm(out[:, 0, :])).squeeze(-1)

    class FocalLoss(nn.Module):
        def __init__(self, alpha=0.75, gamma=2.0):
            super().__init__()
            self.alpha, self.gamma = alpha, gamma
        def forward(self, logits, targets):
            targets = targets.float()
            bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            probs = torch.sigmoid(logits)
            pt = probs * targets + (1 - probs) * (1 - targets)
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            return (alpha_t * (1 - pt).pow(self.gamma) * bce).mean()


def get_model_configs(device_type: str) -> list[NeuralConfig]:
    mlp = [
        NeuralConfig("MLP", "MLP_1", {"hidden_dims": [128, 64], "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4, "loss": "weighted_bce", "activation": "gelu", "batch_norm": True, "max_epochs": MAX_EPOCHS}),
        NeuralConfig("MLP", "MLP_2", {"hidden_dims": [256, 128, 64], "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4, "loss": "weighted_bce", "activation": "gelu", "batch_norm": True, "max_epochs": MAX_EPOCHS}),
        NeuralConfig("MLP", "MLP_3", {"hidden_dims": [128, 64], "dropout": 0.4, "lr": 3e-4, "weight_decay": 1e-3, "loss": "weighted_bce", "activation": "gelu", "batch_norm": True, "max_epochs": MAX_EPOCHS}),
        NeuralConfig("MLP", "MLP_4", {"hidden_dims": [256, 128], "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-3, "loss": "focal_loss", "activation": "gelu", "batch_norm": True, "max_epochs": MAX_EPOCHS}),
    ]
    if SKIP_FTT:
        return mlp
    ftt = [
        NeuralConfig("FTTransformer", "FTT_1", {"d_token": 32, "n_layers": 2, "n_heads": 4, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "loss": "weighted_bce", "head_hidden": 128, "max_epochs": MAX_EPOCHS}),
        NeuralConfig("FTTransformer", "FTT_2", {"d_token": 64, "n_layers": 2, "n_heads": 4, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "loss": "weighted_bce", "head_hidden": 128, "max_epochs": MAX_EPOCHS}),
        NeuralConfig("FTTransformer", "FTT_3", {"d_token": 32, "n_layers": 3, "n_heads": 4, "dropout": 0.2, "lr": 3e-4, "weight_decay": 1e-3, "loss": "weighted_bce", "head_hidden": 128, "max_epochs": MAX_EPOCHS}),
        NeuralConfig("FTTransformer", "FTT_4", {"d_token": 64, "n_layers": 2, "n_heads": 4, "dropout": 0.2, "lr": 3e-4, "weight_decay": 1e-3, "loss": "focal_loss", "head_hidden": 128, "max_epochs": MAX_EPOCHS}),
    ]
    if device_type == "cpu" and not FORCE_FULL_FTT:
        for c in ftt:
            c.params["max_epochs"] = min(80, MAX_EPOCHS)
        ftt = [ftt[0], ftt[2]]
    return mlp + ftt


def build_model(config: NeuralConfig, n_features: int):
    if config.family == "MLP":
        return MLP(n_features, config.params["hidden_dims"], config.params["dropout"], config.params.get("activation", "gelu"), bool(config.params.get("batch_norm", True)))
    if config.family == "FTTransformer":
        return FTTransformer(n_features, config.params["d_token"], config.params["n_layers"], config.params["n_heads"], config.params["dropout"], config.params.get("head_hidden", 128))
    raise ValueError(config.family)


def make_loss(config: NeuralConfig, y_train: np.ndarray, device):
    if config.params["loss"] == "focal_loss":
        return FocalLoss(alpha=0.75, gamma=2.0)
    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = max(1, int((y_train == 0).sum()))
    pos_weight = min(n_neg / n_pos, 50.0)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))


def make_loader(x, y, batch_size, seed, shuffle):
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    ds = TensorDataset(xt, yt)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None, num_workers=0, pin_memory=torch.cuda.is_available())


def predict_scores(model, x, device, batch_size=2048):
    model.eval()
    scores = []
    loader = DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32)), batch_size=batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        for (xb,) in loader:
            logits = model(xb.to(device))
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(scores)


def train_with_early_stopping(config, x_train, y_train, x_val, y_val, seed, device):
    set_seed(seed)
    model = build_model(config, x_train.shape[1]).to(device)
    loss_fn = make_loss(config, y_train, device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(config.params["lr"]), weight_decay=float(config.params["weight_decay"]))
    loader = make_loader(x_train, y_train, BATCH_SIZE, seed, True)
    best_score, best_epoch, best_state, best_metrics = -np.inf, 0, None, None
    no_improve = 0
    max_epochs = int(config.params.get("max_epochs", MAX_EPOCHS))
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        val_scores = predict_scores(model, x_val, device)
        val_metrics = compute_metrics(y_val, val_scores)
        cur = val_metrics["PR_AUC"]
        if cur > best_score + MIN_DELTA:
            best_score, best_epoch = cur, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_metrics = val_metrics | {"train_loss": float(np.mean(losses)) if losses else np.nan}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    if best_metrics is None:
        val_scores = predict_scores(model, x_val, device)
        best_metrics = compute_metrics(y_val, val_scores) | {"train_loss": np.nan}
        best_epoch = max(1, epoch)
    info = {
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "best_validation_AUC": best_metrics["AUC"],
        "best_validation_PR_AUC": best_metrics["PR_AUC"],
        "best_validation_Top5%Recall": best_metrics["Top5%Recall"],
        "best_validation_Top10%Recall": best_metrics["Top10%Recall"],
        "best_train_loss": best_metrics.get("train_loss", np.nan),
    }
    return model, info


def train_fixed_epochs(config, x_train, y_train, seed, fixed_epochs, device):
    set_seed(seed)
    model = build_model(config, x_train.shape[1]).to(device)
    loss_fn = make_loss(config, y_train, device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(config.params["lr"]), weight_decay=float(config.params["weight_decay"]))
    loader = make_loader(x_train, y_train, BATCH_SIZE, seed, True)
    for _ in range(1, max(1, int(fixed_epochs)) + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    return model


def run_validation_selection(df, group_name, feature_cols, configs, device):
    tr = get_split_df(df, DEV_TRAIN_START, DEV_TRAIN_END)
    val = get_split_df(df, VAL_START, VAL_END)
    xtr, ytr, eval_arrays, valid_cols = make_preprocessed_arrays(tr, {"validation": val}, feature_cols)
    xval, yval = eval_arrays["validation"]
    rows = []
    for cfg in configs:
        for seed in SEEDS:
            print(f"\n[Validation] {group_name} | {cfg.family} {cfg.config_id} | seed={seed}")
            start = time.time()
            try:
                _, info = train_with_early_stopping(cfg, xtr, ytr, xval, yval, seed, device)
                row = {"feature_group": group_name, "family": cfg.family, "config_id": cfg.config_id, "seed": seed, "status": "ok", "params_json": json.dumps(cfg.params, ensure_ascii=False), "feature_count": len(valid_cols), "train_years": f"{DEV_TRAIN_START}-{DEV_TRAIN_END}", "validation_years": f"{VAL_START}-{VAL_END}", "best_epoch": info["best_epoch"], "epochs_ran": info["epochs_ran"], "validation_AUC": info["best_validation_AUC"], "validation_PR_AUC": info["best_validation_PR_AUC"], "validation_Top5%Recall": info["best_validation_Top5%Recall"], "validation_Top10%Recall": info["best_validation_Top10%Recall"], "runtime_seconds": time.time() - start}
            except Exception as e:
                row = {"feature_group": group_name, "family": cfg.family, "config_id": cfg.config_id, "seed": seed, "status": f"failed: {repr(e)}", "params_json": json.dumps(cfg.params, ensure_ascii=False), "feature_count": len(valid_cols), "train_years": f"{DEV_TRAIN_START}-{DEV_TRAIN_END}", "validation_years": f"{VAL_START}-{VAL_END}", "best_epoch": np.nan, "epochs_ran": np.nan, "validation_AUC": np.nan, "validation_PR_AUC": np.nan, "validation_Top5%Recall": np.nan, "validation_Top10%Recall": np.nan, "runtime_seconds": time.time() - start}
            print(f"  {row['status']} | val PR_AUC={row['validation_PR_AUC']} | best_epoch={row['best_epoch']}")
            rows.append(row)
    return pd.DataFrame(rows)


def select_configs(validation_runs):
    ok = validation_runs[validation_runs["status"] == "ok"].copy()
    if ok.empty:
        return pd.DataFrame()
    rows = []
    for (fg, fam, cid), sub in ok.groupby(["feature_group", "family", "config_id"]):
        rows.append({"feature_group": fg, "family": fam, "config_id": cid, "params_json": sub["params_json"].iloc[0], "n_seeds": len(sub), "mean_validation_AUC": sub["validation_AUC"].mean(), "std_validation_AUC": sub["validation_AUC"].std(ddof=1) if len(sub) > 1 else 0.0, "mean_validation_PR_AUC": sub["validation_PR_AUC"].mean(), "std_validation_PR_AUC": sub["validation_PR_AUC"].std(ddof=1) if len(sub) > 1 else 0.0, "mean_validation_Top5%Recall": sub["validation_Top5%Recall"].mean(), "std_validation_Top5%Recall": sub["validation_Top5%Recall"].std(ddof=1) if len(sub) > 1 else 0.0, "mean_validation_Top10%Recall": sub["validation_Top10%Recall"].mean(), "std_validation_Top10%Recall": sub["validation_Top10%Recall"].std(ddof=1) if len(sub) > 1 else 0.0, "median_best_epoch": sub["best_epoch"].median(), "mean_best_epoch": sub["best_epoch"].mean(), "selected_fixed_epoch": int(max(1, round(float(sub["best_epoch"].median()))))})
    summ = pd.DataFrame(rows)
    selected = []
    for (fg, fam), sub in summ.groupby(["feature_group", "family"]):
        sub = sub.sort_values(["mean_validation_PR_AUC", "mean_validation_Top5%Recall", "mean_validation_Top10%Recall", "mean_validation_AUC"], ascending=False).reset_index(drop=True)
        row = sub.iloc[0].to_dict()
        row["selection_rule"] = "Highest mean validation PR_AUC across seeds; tie-breakers: mean validation Top5%Recall, Top10%Recall, AUC."
        selected.append(row)
    return pd.DataFrame(selected)


def run_protocol_a_test(df, group_name, feature_cols, selected_configs, device):
    tr = get_split_df(df, DEV_TRAIN_START, DEV_TRAIN_END)
    val = get_split_df(df, VAL_START, VAL_END)
    test = get_split_df(df, TEST_START, TEST_END)
    xtr, ytr, arr, valid_cols = make_preprocessed_arrays(tr, {"validation": val, "test": test}, feature_cols)
    xval, yval = arr["validation"]
    xtest, ytest = arr["test"]
    rows = []
    for _, cr in selected_configs.iterrows():
        if cr["feature_group"] != group_name:
            continue
        cfg = NeuralConfig(str(cr["family"]), str(cr["config_id"]), json.loads(str(cr["params_json"])))
        for seed in SEEDS:
            print(f"\n[Protocol A] {group_name} | {cfg.family} {cfg.config_id} | seed={seed}")
            start = time.time()
            try:
                model, info = train_with_early_stopping(cfg, xtr, ytr, xval, yval, seed, device)
                metrics = compute_metrics(ytest, predict_scores(model, xtest, device))
                row = {"feature_group": group_name, "protocol": "A_validation_checkpoint", "family": cfg.family, "config_id": cfg.config_id, "seed": seed, "status": "ok", "feature_count": len(valid_cols), "train_years": f"{DEV_TRAIN_START}-{DEV_TRAIN_END}", "validation_years": f"{VAL_START}-{VAL_END}", "test_years": f"{TEST_START}-{TEST_END}", "best_epoch": info["best_epoch"], "epochs_ran": info["epochs_ran"], "validation_PR_AUC_at_checkpoint": info["best_validation_PR_AUC"], **metrics, "runtime_seconds": time.time() - start}
            except Exception as e:
                row = {"feature_group": group_name, "protocol": "A_validation_checkpoint", "family": cfg.family, "config_id": cfg.config_id, "seed": seed, "status": f"failed: {repr(e)}", "feature_count": len(valid_cols), "train_years": f"{DEV_TRAIN_START}-{DEV_TRAIN_END}", "validation_years": f"{VAL_START}-{VAL_END}", "test_years": f"{TEST_START}-{TEST_END}", "best_epoch": np.nan, "epochs_ran": np.nan, "validation_PR_AUC_at_checkpoint": np.nan, "AUC": np.nan, "PR_AUC": np.nan, "Top5%Recall": np.nan, "Top10%Recall": np.nan, "runtime_seconds": time.time() - start}
            print(f"  {row['status']} | test PR_AUC={row['PR_AUC']} | Top5={row['Top5%Recall']}")
            rows.append(row)
    return pd.DataFrame(rows)


def run_protocol_b_refit(df, group_name, feature_cols, selected_configs, device):
    tr = get_split_df(df, FINAL_TRAIN_START, FINAL_TRAIN_END)
    test = get_split_df(df, TEST_START, TEST_END)
    xtr, ytr, arr, valid_cols = make_preprocessed_arrays(tr, {"test": test}, feature_cols)
    xtest, ytest = arr["test"]
    rows = []
    for _, cr in selected_configs.iterrows():
        if cr["feature_group"] != group_name:
            continue
        cfg = NeuralConfig(str(cr["family"]), str(cr["config_id"]), json.loads(str(cr["params_json"])))
        fixed_epoch = int(cr["selected_fixed_epoch"])
        for seed in SEEDS:
            print(f"\n[Protocol B] {group_name} | {cfg.family} {cfg.config_id} | seed={seed} | epochs={fixed_epoch}")
            start = time.time()
            try:
                model = train_fixed_epochs(cfg, xtr, ytr, seed, fixed_epoch, device)
                metrics = compute_metrics(ytest, predict_scores(model, xtest, device))
                row = {"feature_group": group_name, "protocol": "B_refit_2010_2020_fixed_epoch", "family": cfg.family, "config_id": cfg.config_id, "seed": seed, "status": "ok", "feature_count": len(valid_cols), "train_years": f"{FINAL_TRAIN_START}-{FINAL_TRAIN_END}", "test_years": f"{TEST_START}-{TEST_END}", "fixed_epoch": fixed_epoch, **metrics, "runtime_seconds": time.time() - start}
            except Exception as e:
                row = {"feature_group": group_name, "protocol": "B_refit_2010_2020_fixed_epoch", "family": cfg.family, "config_id": cfg.config_id, "seed": seed, "status": f"failed: {repr(e)}", "feature_count": len(valid_cols), "train_years": f"{FINAL_TRAIN_START}-{FINAL_TRAIN_END}", "test_years": f"{TEST_START}-{TEST_END}", "fixed_epoch": fixed_epoch, "AUC": np.nan, "PR_AUC": np.nan, "Top5%Recall": np.nan, "Top10%Recall": np.nan, "runtime_seconds": time.time() - start}
            print(f"  {row['status']} | test PR_AUC={row['PR_AUC']} | Top5={row['Top5%Recall']}")
            rows.append(row)
    return pd.DataFrame(rows)


def build_summary_table(protocol_a, protocol_b):
    rows = [{"model": "HistGradientBoosting", "protocol": "Original main result", "feature_group": "Full multi-source evidence", "AUC_mean": HGB_ORIGINAL["AUC"], "AUC_std": 0.0, "PR_AUC_mean": HGB_ORIGINAL["PR_AUC"], "PR_AUC_std": 0.0, "Top5%Recall_mean": HGB_ORIGINAL["Top5%Recall"], "Top5%Recall_std": 0.0, "Top10%Recall_mean": HGB_ORIGINAL["Top10%Recall"], "Top10%Recall_std": 0.0, "delta_PR_AUC_vs_HGB": 0.0, "delta_Top5_vs_HGB": 0.0, "delta_Top10_vs_HGB": 0.0, "n_seeds": 1}]
    allr = pd.concat([protocol_a, protocol_b], ignore_index=True) if not protocol_a.empty or not protocol_b.empty else pd.DataFrame()
    if not allr.empty:
        ok = allr[(allr["status"] == "ok") & (allr["feature_group"] == "Full multi-source evidence")].copy()
        for (fam, prot), sub in ok.groupby(["family", "protocol"]):
            row = {"model": fam, "protocol": prot, "feature_group": "Full multi-source evidence", "AUC_mean": sub["AUC"].mean(), "AUC_std": sub["AUC"].std(ddof=1) if len(sub) > 1 else 0.0, "PR_AUC_mean": sub["PR_AUC"].mean(), "PR_AUC_std": sub["PR_AUC"].std(ddof=1) if len(sub) > 1 else 0.0, "Top5%Recall_mean": sub["Top5%Recall"].mean(), "Top5%Recall_std": sub["Top5%Recall"].std(ddof=1) if len(sub) > 1 else 0.0, "Top10%Recall_mean": sub["Top10%Recall"].mean(), "Top10%Recall_std": sub["Top10%Recall"].std(ddof=1) if len(sub) > 1 else 0.0, "n_seeds": len(sub)}
            row["delta_PR_AUC_vs_HGB"] = row["PR_AUC_mean"] - HGB_ORIGINAL["PR_AUC"]
            row["delta_Top5_vs_HGB"] = row["Top5%Recall_mean"] - HGB_ORIGINAL["Top5%Recall"]
            row["delta_Top10_vs_HGB"] = row["Top10%Recall_mean"] - HGB_ORIGINAL["Top10%Recall"]
            rows.append(row)
    return pd.DataFrame(rows)


def build_decision_checks(summary):
    rows = []
    for fam in ["MLP", "FTTransformer"]:
        sub = summary[(summary["model"] == fam) & (summary["protocol"] == "B_refit_2010_2020_fixed_epoch")]
        if sub.empty:
            rows.append({"check_id": f"{fam}_exceeds_HGB", "status": "WARNING", "description": f"{fam} Protocol B vs HGB", "note": "No Protocol B result is available.", "delta_PR_AUC_vs_HGB": np.nan, "delta_Top5_vs_HGB": np.nan, "PR_AUC_std": np.nan})
            continue
        r = sub.iloc[0]
        pr_delta, top5_delta, pr_std = float(r["delta_PR_AUC_vs_HGB"]), float(r["delta_Top5_vs_HGB"]), float(r["PR_AUC_std"])
        if pr_delta >= 0.01 and top5_delta >= 0 and pr_std <= 0.03:
            status, note = "PASS", f"{fam} improves PR-AUC by at least 0.01, keeps Top-5% Recall, and is not highly unstable."
        elif pr_delta > 0 or top5_delta > 0:
            status, note = "WARNING", f"{fam} improves at least one metric, but the improvement is not strong enough for replacing or highlighting as superior."
        else:
            status, note = "FAIL", f"{fam} does not outperform HGB on the main rare-event ranking criteria."
        rows.append({"check_id": f"{fam}_exceeds_HGB", "status": status, "description": f"{fam} Protocol B vs HGB", "note": note, "delta_PR_AUC_vs_HGB": pr_delta, "delta_Top5_vs_HGB": top5_delta, "PR_AUC_std": pr_std})
    neural = summary[summary["model"].isin(["MLP", "FTTransformer"])]
    if neural.empty:
        rows.append({"check_id": "neural_stability", "status": "WARNING", "description": "Neural model stability", "note": "No neural results are available.", "PR_AUC_std": np.nan})
    else:
        max_std = float(neural["PR_AUC_std"].max())
        status = "PASS" if max_std <= 0.03 else ("WARNING" if max_std <= 0.05 else "FAIL")
        note = "PR-AUC standard deviations are within a reasonable range." if status == "PASS" else ("Some neural results show moderate seed variability." if status == "WARNING" else "Neural results appear unstable across seeds.")
        rows.append({"check_id": "neural_stability", "status": status, "description": "Neural model stability", "note": note, "PR_AUC_std": max_std})
    strong = any(r["check_id"].endswith("_exceeds_HGB") and r["status"] == "PASS" for r in rows)
    if strong:
        status, note = "PASS", "At least one neural tabular model improves Protocol B mean PR-AUC by >=0.01 while keeping Top-5% Recall. It can be reported as an additional model comparison, but HGB should remain the primary model."
    else:
        status, note = "WARNING", "Neural tabular models do not clearly surpass HGB. They may be reported in supplementary material or omitted; this supports keeping HGB as the primary classifier."
    rows.append({"check_id": "paper_placement", "status": status, "description": "Whether to report neural baselines in the paper", "note": note})
    return pd.DataFrame(rows)


def write_torch_unavailable_summary():
    lines = ["# Neural Tabular Baseline Summary", "", "## Status", "", "Neural tabular baseline experiments were not executed because PyTorch is unavailable in the current environment.", "", "## Error", "", f"`{TORCH_IMPORT_ERROR}`", "", "## Recommendation", "", "Install PyTorch in the current environment and rerun `python src/34_neural_tabular_baselines.py`."]
    OUT_SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8-sig")


def write_summary(df, feature_manifest, selected_configs, summary_table, checks, warnings_list, device, configs):
    split_df = pd.DataFrame([split_summary(df, "Development train", DEV_TRAIN_START, DEV_TRAIN_END), split_summary(df, "Validation", VAL_START, VAL_END), split_summary(df, "Final refit train", FINAL_TRAIN_START, FINAL_TRAIN_END), split_summary(df, "Final test", TEST_START, TEST_END)])
    split_df["positive_ratio"] = split_df["positive_ratio"].round(4)
    paper_row = checks[checks["check_id"] == "paper_placement"]
    if not paper_row.empty and paper_row.iloc[0]["status"] == "PASS":
        wording = "A neural tabular predictor further improves rare-event ranking on the full multi-source evidence representation. We report it as an additional predictor rather than the primary model, since the main contribution of this paper is the financial-state-guided evidence mining framework rather than a new neural architecture."
    else:
        wording = "As an additional model-comparison check, we evaluate neural tabular predictors on the same full multi-source evidence representation. The neural models obtain comparable or weaker performance and do not change the main conclusion; therefore, we keep HistGradientBoosting as the primary classifier to isolate the contribution of evidence sources."
    lines = []
    lines += ["# Neural Tabular Baseline Summary", "", "## 1. Purpose", "", "This is a neural tabular baseline check on the same firm-year full multi-source evidence representation. It is not a raw-text deep learning experiment and is not intended to replace the paper's primary financial-state-guided MD&A evidence mining framework.", ""]
    lines += ["## 2. Data Split Summary", "", safe_markdown(split_df), ""]
    lines += ["## 3. Feature Summary", "", safe_markdown(feature_manifest[["feature_group", "component", "feature_count", "first_50_features"]]), ""]
    lines += ["## 4. Training Settings", "", f"- Device: `{device}`", f"- Seeds: `{SEEDS}`", f"- Batch size: `{BATCH_SIZE}`", f"- Max epochs: `{MAX_EPOCHS}`", "- Early stopping metric: validation PR-AUC", f"- Patience: `{PATIENCE}`", f"- Min delta: `{MIN_DELTA}`", f"- Financial-only neural check enabled: `{RUN_FINANCIAL_ONLY}`", f"- FT-Transformer skipped: `{SKIP_FTT}`", f"- Number of neural configs scheduled: `{len(configs)}`"]
    if device == "cpu" and not FORCE_FULL_FTT and not SKIP_FTT:
        lines.append("- CPU fallback: FT-Transformer was limited to two configurations and at most 80 epochs per config.")
    lines += ["", "## 5. Selected Configs", ""]
    if selected_configs.empty:
        lines.append("(No selected configs.)")
    else:
        keep = ["feature_group", "family", "config_id", "n_seeds", "mean_validation_AUC", "mean_validation_PR_AUC", "mean_validation_Top5%Recall", "mean_validation_Top10%Recall", "std_validation_PR_AUC", "selected_fixed_epoch", "params_json"]
        lines.append(safe_markdown(round4_df(selected_configs[[c for c in keep if c in selected_configs.columns]])))
    lines += ["", "## 6. Main Comparison with HGB", "", "Original HGB full multi-source result: AUC=0.8819, PR-AUC=0.2790, Top-5% Recall=0.5015, Top-10% Recall=0.6358.", "", safe_markdown(round4_df(summary_table)), ""]
    lines += ["## 7. Decision Checks", "", safe_markdown(round4_df(checks)), ""]
    lines += ["## 8. Paper-facing Wording Suggestion", "", wording, ""]
    if warnings_list:
        lines += ["## 9. Warnings", ""]
        for w in warnings_list:
            lines.append(f"- {w}")
        lines.append("")
    lines += ["## 10. Output Files", "", f"- Feature manifest: `{OUT_FEATURE_MANIFEST}`", f"- Validation all runs: `{OUT_VALIDATION_RUNS}`", f"- Selected configs: `{OUT_SELECTED_CONFIGS}`", f"- Protocol A test results: `{OUT_PROTOCOL_A_TEST}`", f"- Protocol B refit test results: `{OUT_PROTOCOL_B_TEST}`", f"- Summary table: `{OUT_SUMMARY_TABLE}`"]
    OUT_SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8-sig")


def main():
    print("Step 34: Neural tabular baseline check")
    print("Base dataset:", BASE_DATASET_PATH)
    print("Output directory:", OUT_DIR)
    if not TORCH_AVAILABLE:
        write_torch_unavailable_summary()
        print("PyTorch unavailable. Summary written:", OUT_SUMMARY_MD)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    df = load_base_dataset()
    print("Dataset shape:", df.shape)
    print("Year range:", df["年份"].min(), "-", df["年份"].max())
    for s in [split_summary(df, "Development train", DEV_TRAIN_START, DEV_TRAIN_END), split_summary(df, "Validation", VAL_START, VAL_END), split_summary(df, "Final refit train", FINAL_TRAIN_START, FINAL_TRAIN_END), split_summary(df, "Final test", TEST_START, TEST_END)]:
        if s["samples"] == 0 or s["positives"] == 0:
            raise RuntimeError(f"Invalid split with zero samples or positives: {s}")
    groups, feature_manifest, warnings_list = split_feature_components(df)
    save_csv(feature_manifest, OUT_FEATURE_MANIFEST)
    full_count = int(feature_manifest[(feature_manifest["feature_group"] == "Full multi-source evidence") & (feature_manifest["component"] == "all_candidate_numeric_cols")]["feature_count"].iloc[0])
    if full_count < 200 and os.environ.get("STEP34_ALLOW_SMALL_FEATURE_COUNT", "0") != "1":
        raise RuntimeError(f"Full multi-source feature count is suspiciously low: {full_count}. Set STEP34_ALLOW_SMALL_FEATURE_COUNT=1 only after manual verification.")
    configs = get_model_configs(device.type)
    print("Scheduled configs:")
    for cfg in configs:
        print("  ", cfg.family, cfg.config_id, cfg.params)
    groups_to_run = ["Full multi-source evidence"] + (["Financial only"] if RUN_FINANCIAL_ONLY else [])
    val_tables, sel_tables, pa_tables, pb_tables = [], [], [], []
    for group_name in groups_to_run:
        feature_cols = groups[group_name]
        print(f"\nRunning neural baselines for feature group: {group_name}, feature_count={len(feature_cols)}")
        val_runs = run_validation_selection(df, group_name, feature_cols, configs, device)
        val_tables.append(val_runs)
        save_csv(round4_df(pd.concat(val_tables, ignore_index=True)), OUT_VALIDATION_RUNS)
        selected = select_configs(val_runs)
        sel_tables.append(selected)
        save_csv(round4_df(pd.concat(sel_tables, ignore_index=True)), OUT_SELECTED_CONFIGS)
        pa = run_protocol_a_test(df, group_name, feature_cols, selected, device)
        pa_tables.append(pa)
        save_csv(round4_df(pd.concat(pa_tables, ignore_index=True)), OUT_PROTOCOL_A_TEST)
        pb = run_protocol_b_refit(df, group_name, feature_cols, selected, device)
        pb_tables.append(pb)
        save_csv(round4_df(pd.concat(pb_tables, ignore_index=True)), OUT_PROTOCOL_B_TEST)
    selected_all = pd.concat(sel_tables, ignore_index=True) if sel_tables else pd.DataFrame()
    pa_all = pd.concat(pa_tables, ignore_index=True) if pa_tables else pd.DataFrame()
    pb_all = pd.concat(pb_tables, ignore_index=True) if pb_tables else pd.DataFrame()
    summary_table = build_summary_table(pa_all, pb_all)
    save_csv(round4_df(summary_table), OUT_SUMMARY_TABLE)
    checks = build_decision_checks(summary_table)
    save_csv(round4_df(checks), OUT_CHECKS)
    write_summary(df, feature_manifest, selected_all, summary_table, checks, warnings_list, str(device), configs)
    print("\nStep 34 completed.")
    print("Summary markdown:", OUT_SUMMARY_MD)


if __name__ == "__main__":
    main()
