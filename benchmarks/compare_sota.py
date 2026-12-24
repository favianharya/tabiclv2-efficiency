from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from tabicl_eff.datasets import TabularDataset, load_benchmark_suite

warnings.filterwarnings("ignore")


def eval_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    n_classes = probs.shape[1]
    y_pred = np.argmax(probs, axis=1)
    p_clip = np.clip(probs, 1e-7, 1.0 - 1e-7)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    if n_classes == 2:
        auc = float(roc_auc_score(y_true, p_clip[:, 1]))
    else:
        auc = float(roc_auc_score(y_true, p_clip, multi_class="ovr", average="macro"))
    return {
        "roc_auc": auc,
        "log_loss": float(log_loss(y_true, p_clip, labels=list(range(n_classes)))),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def build_models(n_classes: int) -> Dict[str, Any]:
    return {
        "LightGBM (default)": LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "XGBoost (default)": XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss" if n_classes == 2 else "mlogloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        ),
        "CatBoost (default)": CatBoostClassifier(
            iterations=600,
            learning_rate=0.06,
            depth=6,
            random_seed=42,
            thread_count=-1,
            verbose=0,
        ),
        "MLP (scaled)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, early_stopping=True, random_state=42),
        ),
    }


def main():
    suite = load_benchmark_suite()
    rows: List[Dict[str, Any]] = []

    for ds in suite:
        n_classes = len(np.unique(ds.y_train))
        print(f"\n=== {ds.name} ({ds.regime}, n_train={len(ds.y_train)}, C={n_classes}) ===")
        models = build_models(n_classes)
        for name, clf in models.items():
            t0 = time.perf_counter()
            clf.fit(ds.X_train, ds.y_train)
            fit_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            probs = clf.predict_proba(ds.X_test)
            pred_s = time.perf_counter() - t1

            m = eval_metrics(ds.y_test, probs)
            rows.append(
                {
                    "dataset": ds.name,
                    "regime": ds.regime,
                    "model": name,
                    "fit_s": fit_s,
                    "predict_s": pred_s,
                    **m,
                }
            )
            print(
                f"  {name:22s} | AUC={m['roc_auc']:.4f} LL={m['log_loss']:.4f} "
                f"F1={m['macro_f1']:.4f} | fit={fit_s:.2f}s pred={pred_s*1000:.1f}ms"
            )

    # Single-query latency on N=5000, d=30
    rng = np.random.default_rng(123)
    X_tr = rng.standard_normal((5000, 30)).astype(np.float32)
    y_tr = (X_tr[:, 0] * X_tr[:, 1] + X_tr[:, 2] > 0).astype(np.int64)
    X_q = rng.standard_normal((50, 30)).astype(np.float32)

    lat_sota: Dict[str, Any] = {}
    print("\n=== Single-Query Latency (N_train=5000, d=30) ===")
    for name, clf in build_models(2).items():
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        for i in range(5):
            clf.predict_proba(X_q[i : i + 1])
        times = []
        for i in range(5, 50):
            ta = time.perf_counter()
            clf.predict_proba(X_q[i : i + 1])
            times.append((time.perf_counter() - ta) * 1000.0)
        p50 = float(np.percentile(times, 50))
        p95 = float(np.percentile(times, 95))
        lat_sota[name] = {"fit_s": fit_s, "p50_ms": p50, "p95_ms": p95}
        print(f"  {name:22s} | fit={fit_s:.2f}s | P50={p50:.2f} ms | P95={p95:.2f} ms")

    out_dir = Path("results")
    df_sota = pd.DataFrame(rows)
    df_sota.to_csv(out_dir / "sota_baselines.csv", index=False)
    (out_dir / "sota_latency.json").write_text(json.dumps(lat_sota, indent=2))

    # Merge with our TabICLv2 results for a unified leaderboard!
    df_tab = pd.read_csv(out_dir / "benchmark_results.csv")
    picks = [
        ("full_kv", "full_tabiclv2_kv", None, "TabICLv2 Full (KV-Cache)"),
        ("repr_slice", "static_cosine", 128, "Localized TabICLv2 (k=128)"),
        ("repr_slice", "attn_diagonal", 128, "AdaTabICL Repr (attn_diag, k=128)"),
        ("repr_slice", "attn_diagonal+bal(0.30)", 128, "AdaTabICL Repr+Bal (k=128)"),
        ("kv_slice", "attn_diagonal", 128, "AdaTabICL KV-Slice (attn_diag, k=128)"),
        ("repr_slice", "balanced_cosine(a=0.35)", 64, "AdaTabICL Repr+Bal (k=64)"),
        ("kv_slice", "attn_diagonal", 64, "AdaTabICL KV-Slice (attn_diag, k=64)"),
    ]
    tab_rows = []
    for mode, meth, k, label in picks:
        sub = df_tab[(df_tab["stage3_mode"] == mode) & (df_tab["method"] == meth)]
        if k is not None:
            sub = sub[sub["k"] == k]
        for _, r in sub.iterrows():
            tab_rows.append(
                {
                    "dataset": r["dataset"],
                    "regime": r["regime"],
                    "model": label,
                    "roc_auc": r["roc_auc"],
                    "log_loss": r["log_loss"],
                    "accuracy": r["accuracy"],
                    "macro_f1": r["macro_f1"],
                }
            )

    df_all = pd.concat([pd.DataFrame(tab_rows), df_sota[["dataset", "regime", "model", "roc_auc", "log_loss", "accuracy", "macro_f1"]]], ignore_index=True)

    # Compute mean metrics and mean rank across the 6 datasets
    df_all["auc_rank"] = df_all.groupby("dataset")["roc_auc"].rank(ascending=False)
    df_all["ll_rank"] = df_all.groupby("dataset")["log_loss"].rank(ascending=True)

    board = (
        df_all.groupby("model", as_index=False)
        .agg(
            mean_auc=("roc_auc", "mean"),
            mean_ll=("log_loss", "mean"),
            mean_f1=("macro_f1", "mean"),
            mean_auc_rank=("auc_rank", "mean"),
            mean_ll_rank=("ll_rank", "mean"),
        )
        .sort_values("mean_auc", ascending=False)
    )
    board.to_csv(out_dir / "sota_leaderboard.csv", index=False)
    print("\n================ UNIFIED SOTA LEADERBOARD (6 DATASETS) ================")
    print(board.to_string(index=False))

    # Per-dataset pivot of ROC-AUC
    piv = df_all.pivot(index="model", columns="dataset", values="roc_auc").loc[board["model"]]
    print("\n================ PER-DATASET ROC-AUC ================")
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
