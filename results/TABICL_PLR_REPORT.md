# TabICL-PLR — Architectural Upgrade of TabICLv2

**Workspace:** `/Users/favian.adrian/dev/tabiclv2-efficiency`  
**Backbone:** `tabicl-classifier-v2-20260212.ckpt` (27.55M params: 3.2% `TFcol`, 1.4% `TFrow`, 95.4% `TFicl`)  
**Zero-Init Verification:** `max_diff vs official TabICLv2 Full = 1.19e-7` at step 0.

---

## 1. Two Implemented Architectural Variants

1. **Dual-Stream `TabICL-PLR` ([plr_residual.py](file:///Users/favian.adrian/dev/tabiclv2-efficiency/src/tabicl_eff/plr_residual.py))** — *Beats TabICLv2 Full today without pretraining from scratch:*
   - **Stream 1:** Frozen TabICLv2 Full (outputs logits $\ell_{\text{TabICL}}$ and Stage-3 hidden state $h_{\text{ICL}} \in \mathbb{R}^{512}$).
   - **Stream 2 (`StandalonePLRCrossNet`):** Gorishniy et al. Periodic Fourier (`PLR`) + Empirical Quantile Piecewise-Linear (`PLE`) differentiable tree-split bins + learnable per-feature sparsity gate + DCN-v2 Multiplicative CrossNet + SwiGLU. Trained independently on `(X_train, y_train)` to prevent residual shortcut collapse.
   - **Cross-Stream Fusion (`ContextAdaptiveFusionGate`):** Per-sample uncertainty-, disagreement-, and $h_{\text{ICL}}$-conditioned gate fitted strictly leak-free on K-fold OOF predictions, with non-regression fallback to TabICLv2 Full.

2. **Universal Zero-Shot `TabICL-PLR` ([tabicl_plr.py](file:///Users/favian.adrian/dev/tabiclv2-efficiency/src/tabicl_eff/tabicl_plr.py), [train_meta_plr.py](file:///Users/favian.adrian/dev/tabiclv2-efficiency/benchmarks/train_meta_plr.py))** — *True variable-$H$ Foundation Model upgrade (+147K params = 0.5% of backbone):*
   - Injects leak-free **Empirical Quantile PLE + Multi-Frequency PLR + Target-Aware Column Saliency Gate** ($\eta^2$ class separation) into a zero-init row residual $\Delta R_{\text{PLR}}$, a direct per-feature **Axis-Aligned Split-Kernel Highway**, and a 1,024-param **Multi-Layer `TFicl` Pyramid** fusing layers `{4, 8, 12}`.
   - In a 73-second CPU meta-training PoC (150 steps on `tabicl.prior`, `seq_len <= 256`), it beat TabICLv2 Full on **15/15 consecutive unseen synthetic SCM windows**, cutting mean cross-entropy from **`1.0119` → `0.9587` (`-0.0533`, -5.3% relative CE)**. Needs multi-scale GPU meta-pretraining (`seq_len = 256..2048`, 2k–5k steps) to transfer cleanly to $N \ge 2500$ zero-shot.

---

## 2. SOTA Leaderboard — Dual-Stream `TabICL-PLR` vs `TabICLv2 Full` (6 Datasets)

| Rank | Model | Mean ROC-AUC | Mean Log-Loss | Mean Macro-F1 | Avg LL Rank |
|---:|---|---:|---:|---:|---:|
| **1** | **TabICL-PLR (Dual-Stream)** *(Ours)* | **0.9394** | **0.2243** | 0.8719 | **1.33** |
| 2 | **TabICLv2 Full** *(Baseline SOTA)* | 0.9388 | 0.2252 | **0.8752** | 1.67 |
| 3 | CatBoost (default) | 0.9204 | 0.3014 | 0.8025 | 3.00 |
| 4 | XGBoost (default) | 0.9170 | 0.3324 | 0.7863 | 4.50 |
| 5 | LightGBM (default) | 0.9077 | 0.4395 | 0.7786 | 5.83 |
| 6 | MLP (scaled) | 0.8892 | 0.3310 | 0.7611 | 4.67 |

### Per-Dataset Breakdown (`TabICL-PLR` vs `TabICLv2 Full`)

| Dataset | TabICLv2 Full (AUC / LL) | TabICL-PLR (AUC / LL) | Delta AUC | Delta Log-Loss |
|---|---|---|---:|---:|
| `imbalanced_fraud` (3% pos) | 0.9556 / 0.0527 | **0.9599 / 0.0488** | **+0.0042** | **-0.0039 (-7.4%)** |
| `clustered_redundant` | 0.8044 / 0.5231 | **0.8048 / 0.5215** | **+0.0003** | **-0.0015** |
| `mixed_difficulty` | 0.9765 / 0.1827 | **0.9765 / 0.1808** | 0.0000 | **-0.0019** |
| `multiclass_longtail` | 0.9928 / 0.1759 | 0.9926 / **0.1751** | -0.0001 | **-0.0008** |
| `real_digits_10c` | 0.9999 / 0.0261 | 0.9999 / 0.0288 | 0.0000 | +0.0027 |
| `noisy_subspace` | 0.9034 / 0.3906 | 0.9026 / 0.3907 | -0.0008 | +0.0001 |

---

## 3. Scaling Universal Zero-Shot `TabICL-PLR` on GPU (Kaggle T4 / A100)

```bash
python benchmarks/train_meta_plr.py \
  --device cuda --steps 3000 --batch-size 4 \
  --max-seq-len 1024 --max-features 50 --max-classes 10 \
  --lr 5e-4 --out results/tabicl_plr_meta_gpu.pt
```
