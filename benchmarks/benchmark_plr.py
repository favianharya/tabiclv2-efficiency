from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from tabicl_eff.datasets import load_benchmark_suite
from tabicl_eff.plr_residual import DualStreamTabICLPLR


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


def main():
    suite = load_benchmark_suite()
    rows: List[Dict[str, Any]] = []

    for ds in suite:
        print(f"\n{'=' * 84}")
        print(f"Dataset: {ds.name} ({ds.regime}) — {ds.description}")
        print(f"{'=' * 84}")

        model = DualStreamTabICLPLR(
            n_estimators=2,
            n_folds=5,
            device="cpu",
            random_state=42,
            n_bins=16,
            n_freq=24,
            d_feat=16,
            d_hidden=256,
            n_blocks=2,
            dropout=0.25,
            epochs=100,
            batch_size=128,
            lr=2.5e-3,
            weight_decay=1.5e-2,
            l1_gate=1e-2,
        ).fit(ds.X_train, ds.y_train)

        p_plr, p_base, p_alone = model.predict_proba_all(ds.X_test)
        m_base = eval_metrics(ds.y_test, p_base)
        m_alone = eval_metrics(ds.y_test, p_alone)
        m_plr = eval_metrics(ds.y_test, p_plr)

        print(
            f"  OOF CE: TabICLv2={model.fit_info_['oof_loss_tabiclv2']:.4f} | "
            f"PLR-Alone={model.fit_info_['oof_loss_plr_alone']:.4f} -> "
            f"TabICL-PLR={model.fit_info_['oof_loss_tabicl_plr']:.4f} "
            f"({model.fit_info_['oof_loss_delta']:+.4f}) | "
            f"mean_alpha={model.fit_info_['mean_plr_weight']:.2f} | "
            f"plr_train={model.fit_info_['plr_train_s']:.1f}s"
        )
        print(
            f"  [TabICLv2 Full ]  AUC={m_base['roc_auc']:.4f}  LL={m_base['log_loss']:.4f}  F1={m_base['macro_f1']:.4f}"
        )
        print(
            f"  [PLR-CrossNet  ]  AUC={m_alone['roc_auc']:.4f}  LL={m_alone['log_loss']:.4f}  F1={m_alone['macro_f1']:.4f}"
        )
        print(
            f"  [TabICL-PLR    ]  AUC={m_plr['roc_auc']:.4f} ({m_plr['roc_auc']-m_base['roc_auc']:+.4f})  "
            f"LL={m_plr['log_loss']:.4f} ({m_plr['log_loss']-m_base['log_loss']:+.4f})  "
            f"F1={m_plr['macro_f1']:.4f} ({m_plr['macro_f1']-m_base['macro_f1']:+.4f})"
        )

        rows.append({"dataset": ds.name, "regime": ds.regime, "model": "TabICLv2 Full", **m_base})
        rows.append(
            {
                "dataset": ds.name,
                "regime": ds.regime,
                "model": "TabICL-PLR (Dual-Stream)",
                **m_plr,
                "oof_loss_delta": model.fit_info_["oof_loss_delta"],
                "plr_train_s": model.fit_info_["plr_train_s"],
                "head_params": model.fit_info_["head_params"],
            }
        )

    out_dir = Path("results")
    df_plr = pd.DataFrame(rows)
    df_plr.to_csv(out_dir / "tabicl_plr_results.csv", index=False)

    # Summary vs TabICLv2 Full & SOTA baselines
    df_sota = pd.read_csv(out_dir / "sota_baselines.csv")
    df_comb = pd.concat(
        [
            df_plr[["dataset", "regime", "model", "roc_auc", "log_loss", "accuracy", "macro_f1"]],
            df_sota[["dataset", "regime", "model", "roc_auc", "log_loss", "accuracy", "macro_f1"]],
        ],
        ignore_index=True,
    )
    df_comb["auc_rank"] = df_comb.groupby("dataset")["roc_auc"].rank(ascending=False)
    df_comb["ll_rank"] = df_comb.groupby("dataset")["log_loss"].rank(ascending=True)

    board = (
        df_comb.groupby("model", as_index=False)
        .agg(
            mean_auc=("roc_auc", "mean"),
            mean_ll=("log_loss", "mean"),
            mean_f1=("macro_f1", "mean"),
            mean_auc_rank=("auc_rank", "mean"),
            mean_ll_rank=("ll_rank", "mean"),
        )
        .sort_values("mean_auc", ascending=False)
    )
    board.to_csv(out_dir / "plr_vs_sota_leaderboard.csv", index=False)
    print("\n================ TABICL-PLR vs TABICLV2 FULL vs SOTA ================")
    print(board.to_string(index=False))

    # Win/Tie/Loss count of TabICL-PLR vs TabICLv2 Full
    b = df_plr[df_plr["model"] == "TabICLv2 Full"].set_index("dataset")
    p = df_plr[df_plr["model"] == "TabICL-PLR (Dual-Stream)"].set_index("dataset")
    auc_wins = int((p["roc_auc"] > b["roc_auc"] + 1e-4).sum())
    ll_wins = int((p["log_loss"] < b["log_loss"] - 1e-4).sum())
    f1_wins = int((p["macro_f1"] > b["macro_f1"] + 1e-4).sum())
    print(f"\nTabICL-PLR wins vs TabICLv2 Full (out of 6 datasets): AUC={auc_wins}/6, LogLoss={ll_wins}/6, Macro-F1={f1_wins}/6")


if __name__ == "__main__":
    main()
