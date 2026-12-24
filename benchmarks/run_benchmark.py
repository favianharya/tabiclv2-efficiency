from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from tabicl_eff.datasets import TabularDataset, load_benchmark_suite
from tabicl_eff.engine import TabICLCachedEngine
from tabicl_eff.learned import AttentionDistilledRetriever, EndToEndICLRetriever
from tabicl_eff.retrievers import (
    BaseRetriever,
    ClassBalancedCosineRetriever,
    DiversityMMRRetriever,
    RandomRetriever,
    StaticCosineRetriever,
    predict_dynamic_k,
)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, probs_full: np.ndarray) -> Dict[str, float]:
    n_classes = probs.shape[1]
    y_pred = np.argmax(probs, axis=1)
    y_full = np.argmax(probs_full, axis=1)
    p_clip = np.clip(probs, 1e-7, 1.0 - 1e-7)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)

    if n_classes == 2:
        auc = float(roc_auc_score(y_true, p_clip[:, 1]))
    else:
        auc = float(roc_auc_score(y_true, p_clip, multi_class="ovr", average="macro"))

    ll = float(log_loss(y_true, p_clip, labels=list(range(n_classes))))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    agree = float(np.mean(y_pred == y_full))
    return {
        "roc_auc": auc,
        "log_loss": ll,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "agree_full": agree,
    }


def benchmark_dataset(
    ds: TabularDataset,
    n_estimators: int = 4,
    k_values: List[int] = [64, 128],
    run_repr_slice: bool = True,
    run_e2e: bool = False,
    device: str = "cpu",
) -> List[Dict[str, Any]]:
    print(f"\n{'=' * 88}")
    print(f"Dataset: {ds.name} ({ds.regime}) — {ds.description}")
    print(f"{'=' * 88}")

    eng = TabICLCachedEngine(n_estimators=n_estimators, device=device, random_state=42).fit(ds.X_train, ds.y_train)
    mem = eng.cache_memory_mb()
    print(
        f"  Fit timings: total={eng.fit_timings_['total_fit_s']:.2f}s "
        f"(stage12={eng.fit_timings_['stage12_cache_s']:.2f}s, kv={eng.fit_timings_['stage3_kv_cache_s']:.2f}s) | "
        f"Cache MB: repr={mem['repr_cache_mb']:.1f}, kv={mem['icl_kv_cache_mb']:.1f}"
    )

    t_enc = time.perf_counter()
    R_te = eng.encode_test(ds.X_test)
    enc_s = time.perf_counter() - t_enc

    # Reference: Full TabICLv2 (KV-cache)
    t0 = time.perf_counter()
    probs_full, _ = eng.predict_full_kv_from_repr(R_te)
    full_s = time.perf_counter() - t0
    full_m = evaluate_predictions(ds.y_test, probs_full, probs_full)
    print(
        f"  [Full TabICLv2 (KV)]  k={eng.n_train_:4d} | AUC={full_m['roc_auc']:.4f} "
        f"LL={full_m['log_loss']:.4f} F1={full_m['macro_f1']:.4f} | stage3={full_s:.3f}s (enc={enc_s:.3f}s)"
    )

    rows: List[Dict[str, Any]] = []
    rows.append(
        {
            "dataset": ds.name,
            "regime": ds.regime,
            "n_train": eng.n_train_,
            "n_test": len(ds.y_test),
            "n_classes": eng.n_classes_,
            "method": "full_tabiclv2_kv",
            "stage3_mode": "full_kv",
            "k": eng.n_train_,
            "effective_k": float(eng.n_train_),
            "escalation_rate": 1.0,
            "fit_extra_s": 0.0,
            "retrieve_s": 0.0,
            "stage3_s": full_s,
            "total_query_s": full_s,
            "speedup_vs_full": 1.0,
            "auc_retention": 1.0,
            **full_m,
        }
    )

    # Instantiate & fit diagonal attention-distilled retriever once per dataset
    attn_ret = AttentionDistilledRetriever(
        n_cal=min(320, eng.n_train_),
        metric_type="diagonal",
        steps=120,
        layer_mode="all",
        anchor_frac=0.0,
        seed=42,
    ).fit(eng)
    print(
        f"  Fitted {attn_ret.name} in {attn_ret.fit_time_s_:.2f}s "
        f"(KL {attn_ret.fit_stats_['init_kl']:.3f} -> {attn_ret.fit_stats_['final_kl']:.3f})"
    )

    # Zero-cost policy variants sharing the exact same 512-param fitted adapter & H2O scores
    attn_h2o_ret = attn_ret.clone_policy(anchor_frac=0.125, balance_alpha=0.0)
    attn_bal_ret = attn_ret.clone_policy(anchor_frac=0.0, balance_alpha=0.30)
    attn_h2o_bal_ret = attn_ret.clone_policy(anchor_frac=0.125, balance_alpha=0.25)

    retrievers: List[BaseRetriever] = [
        RandomRetriever(seed=42),
        StaticCosineRetriever(),
        ClassBalancedCosineRetriever(balance_alpha=0.35),
        DiversityMMRRetriever(lambda_rel=0.70, balance_alpha=0.0),
        DiversityMMRRetriever(lambda_rel=0.72, balance_alpha=0.30),
        attn_ret,
        attn_h2o_ret,
        attn_bal_ret,
        attn_h2o_bal_ret,
    ]

    if run_e2e:
        e2e_ret = EndToEndICLRetriever(
            n_cal=min(192, eng.n_train_),
            distill_steps=80,
            e2e_steps=12,
            e2e_batch_size=32,
            e2e_candidates=min(256, eng.n_train_ - 1),
            anchor_frac=0.125,
            seed=42,
        ).fit(eng)
        print(f"  Fitted {e2e_ret.name} in {e2e_ret.fit_time_s_:.2f}s (e2e={e2e_ret.fit_stats_['e2e_time_s']:.2f}s)")
        retrievers.append(e2e_ret)

    for k in k_values:
        for ret in retrievers:
            t_r = time.perf_counter()
            idx = ret.retrieve(eng, R_te, k=k)
            ret_s = time.perf_counter() - t_r

            # Always evaluate KV-Slice (O(L*Q*k))
            t_s = time.perf_counter()
            probs_kv, _ = eng.predict_kv_slice_from_repr(R_te, idx)
            s3_s = time.perf_counter() - t_s
            m = evaluate_predictions(ds.y_test, probs_kv, probs_full)
            tot_s = ret_s + s3_s
            rows.append(
                {
                    "dataset": ds.name,
                    "regime": ds.regime,
                    "n_train": eng.n_train_,
                    "n_test": len(ds.y_test),
                    "n_classes": eng.n_classes_,
                    "method": ret.name,
                    "stage3_mode": "kv_slice",
                    "k": k,
                    "effective_k": float(k),
                    "escalation_rate": 0.0,
                    "fit_extra_s": getattr(ret, "fit_time_s_", 0.0),
                    "retrieve_s": ret_s,
                    "stage3_s": s3_s,
                    "total_query_s": tot_s,
                    "speedup_vs_full": full_s / max(tot_s, 1e-6),
                    "auc_retention": m["roc_auc"] / max(full_m["roc_auc"], 1e-6),
                    **m,
                }
            )
            print(
                f"  [kv_slice  ] k={k:4d} | {ret.name:34s} | AUC={m['roc_auc']:.4f} "
                f"({m['roc_auc']-full_m['roc_auc']:+.4f}) LL={m['log_loss']:.4f} "
                f"F1={m['macro_f1']:.4f} Agr={m['agree_full']:.1%} | {tot_s:.3f}s"
            )

            # Evaluate Repr-Slice (Localized TabICLv2 style) on key methods for direct comparison
            if run_repr_slice and ret.name in (
                "static_cosine",
                "balanced_cosine(a=0.35)",
                "balanced_mmr(a=0.30,lam=0.72)",
                attn_ret.name,
                attn_bal_ret.name,
            ):
                t_rs = time.perf_counter()
                probs_rp, _ = eng.predict_repr_slice_from_repr(R_te, idx)
                rp_s = time.perf_counter() - t_rs
                mr = evaluate_predictions(ds.y_test, probs_rp, probs_full)
                tot_rp = ret_s + rp_s
                rows.append(
                    {
                        "dataset": ds.name,
                        "regime": ds.regime,
                        "n_train": eng.n_train_,
                        "n_test": len(ds.y_test),
                        "n_classes": eng.n_classes_,
                        "method": ret.name,
                        "stage3_mode": "repr_slice",
                        "k": k,
                        "effective_k": float(k),
                        "escalation_rate": 0.0,
                        "fit_extra_s": getattr(ret, "fit_time_s_", 0.0),
                        "retrieve_s": ret_s,
                        "stage3_s": rp_s,
                        "total_query_s": tot_rp,
                        "speedup_vs_full": full_s / max(tot_rp, 1e-6),
                        "auc_retention": mr["roc_auc"] / max(full_m["roc_auc"], 1e-6),
                        **mr,
                    }
                )
                print(
                    f"  [repr_slice] k={k:4d} | {ret.name:34s} | AUC={mr['roc_auc']:.4f} "
                    f"({mr['roc_auc']-full_m['roc_auc']:+.4f}) LL={mr['log_loss']:.4f} "
                    f"F1={mr['macro_f1']:.4f} Agr={mr['agree_full']:.1%} | {tot_rp:.3f}s"
                )

    # Dynamic-k Confidence-Adaptive Cascade (on Static Cosine & Attention-Distilled+H2O)
    for base_ret, label in [
        (StaticCosineRetriever(), "dyn_k(static_cos,32->256)"),
        (attn_h2o_ret, "dyn_k(attn_diag+h2o,32->256)"),
        (attn_h2o_bal_ret, "dyn_k(attn_diag+h2o+bal,32->256)"),
    ]:
        for thresh in [0.35, 0.50]:
            t_d = time.perf_counter()
            dres = predict_dynamic_k(
                eng,
                base_ret,
                R_te,
                k_small=32,
                k_large=256,
                entropy_threshold=thresh,
                mode="kv_slice",
            )
            dt_d = time.perf_counter() - t_d
            md = evaluate_predictions(ds.y_test, dres.probs, probs_full)
            mname = f"{label}_t{thresh:.2f}"
            rows.append(
                {
                    "dataset": ds.name,
                    "regime": ds.regime,
                    "n_train": eng.n_train_,
                    "n_test": len(ds.y_test),
                    "n_classes": eng.n_classes_,
                    "method": mname,
                    "stage3_mode": "kv_slice_dynk",
                    "k": 32,
                    "effective_k": dres.effective_k,
                    "escalation_rate": dres.escalation_rate,
                    "fit_extra_s": getattr(base_ret, "fit_time_s_", 0.0),
                    "retrieve_s": 0.0,
                    "stage3_s": dt_d,
                    "total_query_s": dt_d,
                    "speedup_vs_full": full_s / max(dt_d, 1e-6),
                    "auc_retention": md["roc_auc"] / max(full_m["roc_auc"], 1e-6),
                    **md,
                }
            )
            print(
                f"  [dyn_k kv  ] ek={dres.effective_k:5.1f} | {mname:34s} | AUC={md['roc_auc']:.4f} "
                f"({md['roc_auc']-full_m['roc_auc']:+.4f}) LL={md['log_loss']:.4f} "
                f"F1={md['macro_f1']:.4f} esc={dres.escalation_rate:.0%} | {dt_d:.3f}s"
            )

    return rows


def benchmark_single_query_latency(
    n_train: int = 5000, n_features: int = 30, n_queries: int = 25, n_estimators: int = 4, device: str = "cpu"
) -> Dict[str, Any]:
    """Measure P50/P95 single-query serving latency at N_train=5000 across Stage-3 modes."""
    print(f"\n{'=' * 88}")
    print(f"Single-Query Latency Benchmark (N_train={n_train}, d={n_features}, E={n_estimators}, Q={n_queries})")
    print(f"{'=' * 88}")

    rng = np.random.default_rng(123)
    X_tr = rng.standard_normal((n_train, n_features)).astype(np.float32)
    y_tr = (X_tr[:, 0] * X_tr[:, 1] + X_tr[:, 2] > 0).astype(np.int64)
    X_q = rng.standard_normal((n_queries, n_features)).astype(np.float32)

    eng = TabICLCachedEngine(n_estimators=n_estimators, device=device, random_state=42).fit(X_tr, y_tr)
    attn_ret = AttentionDistilledRetriever(
        n_cal=256, metric_type="diagonal", steps=100, layer_mode="all", anchor_frac=0.125, seed=42
    ).fit(eng)
    cos_ret = StaticCosineRetriever()

    # Pre-encode single queries individually to measure pure Stage-3 + retrieval latency
    R_singles = [eng.encode_test(X_q[i : i + 1]) for i in range(n_queries)]

    results: Dict[str, Any] = {
        "n_train": n_train,
        "n_features": n_features,
        "n_estimators": n_estimators,
        "cache_mb": eng.cache_memory_mb(),
    }

    def measure(label: str, fn):
        # Warmup 2 calls
        for i in range(2):
            fn(R_singles[i])
        times_ms = []
        for i in range(2, n_queries):
            t0 = time.perf_counter()
            fn(R_singles[i])
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50 = float(np.percentile(times_ms, 50))
        p95 = float(np.percentile(times_ms, 95))
        results[label] = {"p50_ms": p50, "p95_ms": p95}
        print(f"  {label:40s} | P50={p50:7.2f} ms | P95={p95:7.2f} ms")

    measure("full_kv_cache (k=5000)", lambda r: eng.predict_full_kv_from_repr(r))
    for k in [32, 64, 128]:
        measure(
            f"repr_slice_localized_tabicl (k={k})",
            lambda r, k=k: eng.predict_repr_slice_from_repr(r, cos_ret.retrieve(eng, r, k=k)),
        )
        measure(
            f"kv_slice_static_cosine (k={k})",
            lambda r, k=k: eng.predict_kv_slice_from_repr(r, cos_ret.retrieve(eng, r, k=k)),
        )
        measure(
            f"kv_slice_attn_distilled (k={k})",
            lambda r, k=k: eng.predict_kv_slice_from_repr(r, attn_ret.retrieve(eng, r, k=k)),
        )

    measure(
        "kv_slice_dynamic_k_attn (32->256)",
        lambda r: predict_dynamic_k(eng, attn_ret, r, k_small=32, k_large=256, entropy_threshold=0.40, mode="kv_slice"),
    )

    full_p50 = results["full_kv_cache (k=5000)"]["p50_ms"]
    for label, stats in list(results.items()):
        if isinstance(stats, dict) and "p50_ms" in stats:
            stats["speedup_vs_full_kv"] = full_p50 / max(stats["p50_ms"], 1e-6)

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark Adaptive & Learned Retrieval for TabICLv2")
    parser.add_argument("--datasets", nargs="*", default=None, help="Subset of dataset names")
    parser.add_argument("--n-estimators", type=int, default=4)
    parser.add_argument("--k-values", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--skip-repr-slice", action="store_true")
    parser.add_argument("--with-e2e", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--latency-n-train", type=int, default=5000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suite = load_benchmark_suite(args.datasets)
    all_rows: List[Dict[str, Any]] = []
    for ds in suite:
        rows = benchmark_dataset(
            ds,
            n_estimators=args.n_estimators,
            k_values=args.k_values,
            run_repr_slice=not args.skip_repr_slice,
            run_e2e=args.with_e2e,
            device=args.device,
        )
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    csv_path = out_dir / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved benchmark results to {csv_path}")

    # Aggregate summary across datasets by (stage3_mode, k, method)
    summary = (
        df.groupby(["stage3_mode", "k", "method"], as_index=False)
        .agg(
            mean_auc=("roc_auc", "mean"),
            mean_auc_ret=("auc_retention", "mean"),
            mean_ll=("log_loss", "mean"),
            mean_f1=("macro_f1", "mean"),
            mean_agree=("agree_full", "mean"),
            mean_eff_k=("effective_k", "mean"),
            mean_speedup=("speedup_vs_full", "mean"),
            mean_fit_s=("fit_extra_s", "mean"),
        )
        .sort_values(["stage3_mode", "k", "mean_auc"], ascending=[True, True, False])
    )
    summary_path = out_dir / "benchmark_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("\n=== AGGREGATE SUMMARY ACROSS DATASETS ===")
    print(summary.to_string(index=False))

    if not args.skip_latency:
        lat = benchmark_single_query_latency(
            n_train=args.latency_n_train,
            n_estimators=args.n_estimators,
            device=args.device,
        )
        lat_path = out_dir / "single_query_latency.json"
        lat_path.write_text(json.dumps(lat, indent=2))
        print(f"Saved single-query latency results to {lat_path}")


if __name__ == "__main__":
    main()
