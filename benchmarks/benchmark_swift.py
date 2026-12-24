from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from tabicl_eff.datasets import load_benchmark_suite
from tabicl_eff.engine import TabICLCachedEngine
from tabicl_eff.swift_tabicl import SwiftTabICL, select_salient_columns

warnings.filterwarnings("ignore")


def eval_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    n_classes = probs.shape[1]
    y_pred = np.argmax(probs, axis=1)
    p_clip = np.clip(probs, 1e-7, 1.0 - 1e-7)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    auc = (
        float(roc_auc_score(y_true, p_clip[:, 1]))
        if n_classes == 2
        else float(roc_auc_score(y_true, p_clip, multi_class="ovr", average="macro"))
    )
    return {
        "roc_auc": auc,
        "log_loss": float(log_loss(y_true, p_clip, labels=list(range(n_classes)))),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def main():
    suite = load_benchmark_suite()
    rows: List[Dict[str, Any]] = []

    for ds in suite:
        print(f"\n{'=' * 92}")
        print(f"Dataset: {ds.name} ({ds.regime}) — {ds.description}")
        print(f"{'=' * 92}")

        # 1. Baseline: TabICLv2 Full (KV-Cache) — exact end-to-end predict time (encode + stage 3)
        eng_full = TabICLCachedEngine(n_estimators=2, device="cpu", random_state=42).fit(ds.X_train, ds.y_train)
        # Warmup 1 small call
        _ = eng_full.predict_full_kv(ds.X_test[:4])
        t0 = time.perf_counter()
        p_full = eng_full.predict_full_kv(ds.X_test)
        full_pred_s = time.perf_counter() - t0
        m_full = eval_metrics(ds.y_test, p_full)
        print(
            f"  [TabICLv2 Full (KV)          ] m={ds.X_train.shape[1]:2d}/{ds.X_train.shape[1]:2d} | "
            f"AUC={m_full['roc_auc']:.4f} LL={m_full['log_loss']:.4f} F1={m_full['macro_f1']:.4f} | "
            f"pred={full_pred_s*1000:6.1f}ms (1.00x) | fit={eng_full.fit_timings_['total_fit_s']:.2f}s"
        )
        rows.append(
            {
                "dataset": ds.name,
                "regime": ds.regime,
                "model": "TabICLv2 Full (KV-Cache)",
                "m_orig": ds.X_train.shape[1],
                "m_kept": ds.X_train.shape[1],
                "esc_rate": 1.0,
                "pred_ms": full_pred_s * 1000.0,
                "speedup": 1.0,
                "fit_s": eng_full.fit_timings_["total_fit_s"],
                **m_full,
            }
        )

        # 2. Ablation: Column Pruning Only (Pruned-TabICLv2 Full KV)
        pr = select_salient_columns(ds.X_train, ds.y_train, seed=42)
        eng_pr = TabICLCachedEngine(n_estimators=2, device="cpu", random_state=42).fit(
            ds.X_train[:, pr.selected_indices], ds.y_train
        )
        _ = eng_pr.predict_full_kv(ds.X_test[:4, pr.selected_indices])
        t0 = time.perf_counter()
        p_pr = eng_pr.predict_full_kv(ds.X_test[:, pr.selected_indices])
        pr_pred_s = time.perf_counter() - t0
        m_pr = eval_metrics(ds.y_test, p_pr)
        sp_pr = full_pred_s / max(pr_pred_s, 1e-6)
        print(
            f"  [Pruned-TabICLv2 (Col-Prune) ] m={pr.n_kept:2d}/{pr.n_orig:2d} | "
            f"AUC={m_pr['roc_auc']:.4f} ({m_pr['roc_auc']-m_full['roc_auc']:+.4f}) "
            f"LL={m_pr['log_loss']:.4f} ({m_pr['log_loss']-m_full['log_loss']:+.4f}) "
            f"F1={m_pr['macro_f1']:.4f} | pred={pr_pred_s*1000:6.1f}ms ({sp_pr:.2f}x) | "
            f"fit={eng_pr.fit_timings_['total_fit_s'] + pr.pruning_s:.2f}s"
        )
        rows.append(
            {
                "dataset": ds.name,
                "regime": ds.regime,
                "model": "Pruned-TabICLv2 (Col-Prune)",
                "m_orig": pr.n_orig,
                "m_kept": pr.n_kept,
                "esc_rate": 1.0,
                "pred_ms": pr_pred_s * 1000.0,
                "speedup": sp_pr,
                "fit_s": eng_pr.fit_timings_["total_fit_s"] + pr.pruning_s,
                **m_pr,
            }
        )

        # 3-5. SwiftTabICL Variants (Column Pruning + Uncertainty/Minority Cascade Router!)
        configs = [
            ("SwiftTabICL (CatBoost->PrunedKV)", "catboost", "full_kv", 0.25),
            ("SwiftTabICL-KVSlice (CatBoost->KV128)", "catboost", "kv_slice", 0.25),
            ("SwiftTabICL-PLR (PLR->PrunedKV)", "plr", "full_kv", 0.25),
        ]
        for label, fast_s, slow_m, eth in configs:
            sw = SwiftTabICL(
                fast_stream=fast_s,
                slow_mode=slow_m,
                kv_slice_k=128,
                enable_pruning=True,
                entropy_thresh=eth,
                minority_prob_floor=0.02,
                n_estimators=2,
                device="cpu",
                random_state=42,
            ).fit(ds.X_train, ds.y_train)
            _ = sw.predict_proba(ds.X_test[:4])
            p_sw, st = sw.predict_proba_with_stats(ds.X_test)
            m_sw = eval_metrics(ds.y_test, p_sw)
            sp_sw = full_pred_s / max(st["total_pred_s"], 1e-6)
            print(
                f"  [{label:37s}] m={sw.pruning_.n_kept:2d}/{sw.pruning_.n_orig:2d} esc={st['escalation_rate']:4.0%} "
                f"a={sw.fusion_alpha_:.2f} | AUC={m_sw['roc_auc']:.4f} ({m_sw['roc_auc']-m_full['roc_auc']:+.4f}) "
                f"LL={m_sw['log_loss']:.4f} ({m_sw['log_loss']-m_full['log_loss']:+.4f}) "
                f"F1={m_sw['macro_f1']:.4f} | pred={st['total_pred_s']*1000:6.1f}ms ({sp_sw:.2f}x)"
            )
            rows.append(
                {
                    "dataset": ds.name,
                    "regime": ds.regime,
                    "model": label,
                    "m_orig": sw.pruning_.n_orig,
                    "m_kept": sw.pruning_.n_kept,
                    "esc_rate": st["escalation_rate"],
                    "pred_ms": st["total_pred_s"] * 1000.0,
                    "speedup": sp_sw,
                    "fit_s": sw.fit_info_["total_fit_s"],
                    **m_sw,
                }
            )

    out_dir = Path("results")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "swift_tabicl_results.csv", index=False)

    summary = (
        df.groupby("model", as_index=False)
        .agg(
            mean_auc=("roc_auc", "mean"),
            mean_ll=("log_loss", "mean"),
            mean_f1=("macro_f1", "mean"),
            mean_esc=("esc_rate", "mean"),
            mean_pred_ms=("pred_ms", "mean"),
            mean_speedup=("speedup", "mean"),
            mean_fit_s=("fit_s", "mean"),
        )
        .sort_values("mean_auc", ascending=False)
    )
    summary.to_csv(out_dir / "swift_tabicl_summary.csv", index=False)
    print("\n================ SWIFTTABICL vs TABICLV2 FULL (6 DATASETS) ================")
    print(summary.to_string(index=False))

    # Single-Query End-to-End Latency on N=5000, d=40 (noisy_subspace regime: 6 signal + 34 noise!)
    print("\n================ END-TO-END SINGLE-QUERY LATENCY (N=5000, d=40) ================")
    from tabicl_eff.datasets import _make_noisy_subspace
    ds5k = _make_noisy_subspace(n_train=5000, n_test=60, n_informative=6, n_noise=34, seed=99)

    eng5k = TabICLCachedEngine(n_estimators=2, device="cpu", random_state=42).fit(ds5k.X_train, ds5k.y_train)
    sw5k = SwiftTabICL(
        fast_stream="catboost", slow_mode="full_kv", enable_pruning=True, entropy_thresh=0.25, n_estimators=2, device="cpu", random_state=42
    ).fit(ds5k.X_train, ds5k.y_train)
    sw5k_kv = SwiftTabICL(
        fast_stream="catboost", slow_mode="kv_slice", kv_slice_k=128, enable_pruning=True, entropy_thresh=0.25, n_estimators=2, device="cpu", random_state=42
    ).fit(ds5k.X_train, ds5k.y_train)

    lat_out: Dict[str, Any] = {"n_train": 5000, "d_orig": 40, "d_kept": sw5k.pruning_.n_kept}

    def bench_sq(name: str, fn):
        for i in range(3):
            fn(ds5k.X_test[i : i + 1])
        ts = []
        for i in range(3, 50):
            ta = time.perf_counter()
            fn(ds5k.X_test[i : i + 1])
            ts.append((time.perf_counter() - ta) * 1000.0)
        p50, p95, mean_ms = float(np.percentile(ts, 50)), float(np.percentile(ts, 95)), float(np.mean(ts))
        lat_out[name] = {"mean_ms": mean_ms, "p50_ms": p50, "p95_ms": p95}
        print(f"  {name:40s} | mean={mean_ms:6.2f}ms | P50={p50:6.2f}ms | P95={p95:6.2f}ms")

    bench_sq("TabICLv2 Full (KV-Cache, d=40)", eng5k.predict_full_kv)
    bench_sq(f"Pruned-TabICLv2 (KV-Cache, d={sw5k.pruning_.n_kept})", lambda x: sw5k.engine_.predict_full_kv(x[:, sw5k.pruning_.selected_indices]))
    bench_sq(f"SwiftTabICL (CB->PrunedKV, d={sw5k.pruning_.n_kept})", sw5k.predict_proba)
    bench_sq(f"SwiftTabICL-KVSlice (CB->KV128, d={sw5k_kv.pruning_.n_kept})", sw5k_kv.predict_proba)

    (out_dir / "swift_single_query_latency.json").write_text(json.dumps(lat_out, indent=2))
    print(f"Saved single-query latency to {out_dir / 'swift_single_query_latency.json'}")


if __name__ == "__main__":
    main()
