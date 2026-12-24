"""Evaluate a meta-trained pure ZERO-SHOT TabICL-PLR checkpoint against TabICLv2 Full
across all 6 held-out benchmark datasets (ZERO per-dataset training or adaptation!).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from tabicl_eff.datasets import load_benchmark_suite
from tabicl_eff.tabicl_plr import TabICLPLRClassifier


def eval_metrics(y_true: np.ndarray, probs: np.ndarray):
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="results/tabicl_plr_meta_150.pt")
    parser.add_argument("--n-estimators", type=int, default=2)
    args = parser.parse_args()

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    print(f"Loaded meta-trained TabICL-PLR checkpoint: {args.ckpt} | meta={state.get('meta')}")

    rows = []
    for ds in load_benchmark_suite():
        base = TabICLPLRClassifier(
            n_estimators=args.n_estimators, device="cpu", adapt_steps=0, random_state=42
        ).fit(ds.X_train, ds.y_train)
        p_base = base.predict_proba(ds.X_test)

        # Pure zero-shot evaluation: adapt_steps=0, using ONLY meta-pretrained PLR+Pyramid weights!
        meta_plr = TabICLPLRClassifier(
            n_estimators=args.n_estimators,
            device="cpu",
            adapt_steps=0,
            random_state=42,
            pretrained_plr_state=state,
        ).fit(ds.X_train, ds.y_train)
        p_meta = meta_plr.predict_proba(ds.X_test)

        mb = eval_metrics(ds.y_test, p_base)
        mm = eval_metrics(ds.y_test, p_meta)
        print(
            f"{ds.name:20s} | Full: AUC={mb['roc_auc']:.4f} LL={mb['log_loss']:.4f} F1={mb['macro_f1']:.4f} "
            f"| Zero-Shot Meta-PLR: AUC={mm['roc_auc']:.4f} ({mm['roc_auc']-mb['roc_auc']:+.4f}) "
            f"LL={mm['log_loss']:.4f} ({mm['log_loss']-mb['log_loss']:+.4f}) "
            f"F1={mm['macro_f1']:.4f} ({mm['macro_f1']-mb['macro_f1']:+.4f})"
        )
        rows.append({"dataset": ds.name, "model": "TabICLv2 Full", **mb})
        rows.append({"dataset": ds.name, "model": "TabICL-PLR (Zero-Shot Meta)", **mm})

    df = pd.DataFrame(rows)
    df.to_csv("results/tabicl_plr_zeroshot_meta.csv", index=False)
    print("\n=== AGGREGATE ZERO-SHOT META-PLR vs TABICLV2 FULL ===")
    print(df.groupby("model")[["roc_auc", "log_loss", "macro_f1"]].mean().to_string())


if __name__ == "__main__":
    main()
