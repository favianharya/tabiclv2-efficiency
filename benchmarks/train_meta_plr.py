"""Meta-pretrain TabICL-PLR architectural modules on TabICLv2's synthetic PriorDataset.

Keeps TabICLv2's 27.55M backbone frozen (or optionally unfrozen with low LR) and trains
ONLY the zero-initialized PLR + PLE + Column Saliency Gate + Split-Kernel Highway +
Multi-Layer ICL Pyramid modules (~691K params) across diverse synthetic SCM tables.

Usage (local PoC on CPU):
    .venv/bin/python benchmarks/train_meta_plr.py --steps 40 --batch-size 2 --max-seq-len 256 --out results/tabicl_plr_meta.pt

Usage (Kaggle T4 / A100 GPU for universal zero-shot checkpoint):
    python benchmarks/train_meta_plr.py --device cuda --steps 2000 --batch-size 8 --max-seq-len 512 --max-features 50 --out results/tabicl_plr_meta_gpu.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tabicl import TabICLClassifier
from tabicl.prior import PriorDataset
from tabicl_eff.tabicl_plr import TabICLPLR


def main():
    parser = argparse.ArgumentParser(description="Meta-train TabICL-PLR on synthetic SCM priors")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--max-features", type=int, default=32)
    parser.add_argument("--max-classes", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--out", type=str, default="results/tabicl_plr_meta.pt")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Loading pretrained TabICLv2 backbone on {device}...")
    tmp_clf = TabICLClassifier(n_estimators=1, allow_auto_download=False, device=device, use_amp=False)
    tmp_clf._resolve_device()
    tmp_clf._load_model()
    backbone = tmp_clf.model_.to(device)

    model = TabICLPLR(backbone=backbone, freeze_backbone=True).to(device)
    print("TabICL-PLR parameter counts:", model.count_parameters())

    prior = PriorDataset(
        batch_size=args.batch_size,
        max_features=args.max_features,
        max_seq_len=args.max_seq_len,
        max_classes=args.max_classes,
        device=args.device,
        n_jobs=args.n_jobs,
    )
    prior_iter = iter(prior)

    opt = torch.optim.AdamW(model.new_module_parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    t0 = time.perf_counter()
    base_losses = []
    plr_losses = []

    for step in range(1, args.steps + 1):
        X, y, d, seq_lens, train_sizes = next(prior_iter)
        X = X.to(device).float()
        y = y.to(device).long()

        # Compute exact per-table loss (handles variable num_classes / d / train_size cleanly!)
        model.train()
        opt.zero_grad()
        batch_loss = 0.0
        batch_base_ce = 0.0
        n_valid = 0

        for bi in range(X.shape[0]):
            tr_sz = int(train_sizes[bi].item())
            T = int(seq_lens[bi].item())
            H = int(d[bi].item())
            if tr_sz < 16 or T - tr_sz < 8 or H < 2:
                continue

            X_i = X[bi : bi + 1, :T, :H]
            y_tr_i = y[bi : bi + 1, :tr_sz]
            y_te_i = y[bi : bi + 1, tr_sz:T]
            num_classes = int(y[bi, :T].max().item()) + 1
            if num_classes < 2 or num_classes > backbone.max_classes:
                continue
            if len(torch.unique(y_tr_i)) < num_classes:
                continue

            with torch.no_grad():
                col_emb = backbone.col_embedder(X_i, y_train=y_tr_i.float(), embed_with_test=False)
                R_base = backbone.row_interactor(col_emb)
                base_full = backbone.icl_predictor._icl_predictions(R_base, y_train=y_tr_i.float())
                base_logits = base_full[:, tr_sz:, :num_classes]
                b_loss = F.cross_entropy(
                    (base_logits / 0.9).reshape(-1, num_classes),
                    y_te_i.reshape(-1),
                ).item()

            logits = model.forward_from_base_repr(X_i, y_tr_i, R_base, num_classes=num_classes)
            l_i = F.cross_entropy(
                (logits / 0.9).reshape(-1, num_classes),
                y_te_i.reshape(-1),
            )
            batch_loss = batch_loss + l_i
            batch_base_ce += b_loss
            n_valid += 1

        if n_valid == 0:
            continue

        loss = batch_loss / n_valid
        base_loss = batch_base_ce / n_valid
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.new_module_parameters(), 1.0)
        opt.step()
        sched.step()

        base_losses.append(base_loss)
        plr_losses.append(float(loss.item()))

        if step % 10 == 0 or step == args.steps:
            b_avg = float(np.mean(base_losses[-10:]))
            p_avg = float(np.mean(plr_losses[-10:]))
            hw = float(model.plr_branch.highway_scale.item())
            print(
                f"Step {step:4d}/{args.steps} | Base CE={b_avg:.4f} | PLR CE={p_avg:.4f} "
                f"(delta={p_avg - b_avg:+.4f}) | hw_scale={hw:+.4f} | elapsed={time.perf_counter()-t0:.1f}s"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "plr_branch": model.plr_branch.state_dict(),
            "pyramid": model.pyramid.state_dict(),
            "meta": {
                "steps": args.steps,
                "mean_base_ce": float(np.mean(base_losses)) if base_losses else None,
                "mean_plr_ce": float(np.mean(plr_losses)) if plr_losses else None,
            },
        },
        out_path,
    )
    print(f"Saved meta-trained TabICL-PLR weights to {out_path}")


if __name__ == "__main__":
    main()
