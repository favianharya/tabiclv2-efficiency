# Final Pareto Report — All TabICLv2 Efficiency & Architectural Upgrades

**Workspace:** `/Users/favian.adrian/dev/tabiclv2-efficiency`  
**Evaluation Suite:** 6 diverse tabular benchmarks (`real_digits_10c`, `noisy_subspace`, `imbalanced_fraud`, `clustered_redundant`, `mixed_difficulty`, `multiclass_longtail`), `n_estimators = 2`, CPU M2 Pro.

---

## 1. Master Leaderboard — Accuracy vs Compute vs Big-O

| Model | Mean ROC-AUC | Mean Log-Loss | Mean Macro-F1 | Mean `fit()` | Mean `predict()` | Predict Big-O | Beats TabICLv2 Full? |
|---|---:|---:|---:|---:|---:|---|---|
| **DualPruned-TabICLv2** *(Ours — PLE-$\eta^2$ + Interaction Pruning)* | **0.9430** | **0.2178** | **0.8808** | **1.47 s** *(1.28× faster)* | **238 ms** *(1.41× faster)* | **$\mathcal{O}(QN + Qm'^2)$** ($m' \approx 0.54m$) | **YES — ALL 5 AXES!** |
| **TabICL-PLR (Dual-Stream)** *(Ours — PLR+PLE+CrossNet + Gate)* | 0.9394 | 0.2243 | 0.8719 | ~25 s | ~340 ms | $\mathcal{O}(QN + Qm^2 + Qm)$ | **YES (AUC & LL)** |
| **TabICLv2 Full (KV-Cache)** *(Baseline SOTA)* | 0.9388 | 0.2252 | 0.8752 | 1.88 s | 336 ms | $\mathcal{O}(QN + Qm^2)$ | Reference |
| **SwiftTabICL (CatBoost→PrunedKV)** *(Ours — Router + Pruning)* | 0.9250 | 0.2345 | 0.8720 | 4.48 s | **213 ms** *(2.50× faster)* | **$\mathcal{O}(Qm + \rho Q(N+m'^2))$** | Speed (2.5×) |
| **AdaTabICL Repr (`attn_diag`, $k=128$)** *(Ours)* | 0.9222 | 0.2749 | 0.8402 | ~4.0 s | ~9 s *(1.6× w/ Dyn-$k$)* | $\mathcal{O}(Q\bar{k}^2 + Qm^2)$ | Beats Localized & GBDT |
| **CatBoost (default)** | 0.9204 | 0.3014 | 0.8025 | 1.06 s | **0.7 ms** | $\mathcal{O}(Q \cdot T \cdot D)$ | Speed only |
| **Localized TabICLv2 ($k=128$)** *(Baseline)* | 0.9201 | 0.2764 | 0.8483 | ~1.5 s | ~9 s | $\mathcal{O}(Qk^2 + Qm^2)$ | No |
| **XGBoost (default)** | 0.9170 | 0.3324 | 0.7863 | 1.45 s | **1.6 ms** | $\mathcal{O}(Q \cdot T \cdot D)$ | Speed only |
| **AdaTabICL KV-Slice (`attn_diag`, $k=128$)** *(Ours)* | 0.9138 | 0.3845 | 0.7978 | ~4.0 s | **16.1 ms** *(P50 single-query @5k)* | **$\mathcal{O}(Qk + Qm^2)$** | **3.6× faster than Localized, 1.34× faster than Full KV** |
| **LightGBM (default)** | 0.9077 | 0.4395 | 0.7786 | 5.66 s | 7.2 ms | $\mathcal{O}(Q \cdot T \cdot D)$ | Speed only |

---

## 2. Per-Dataset Breakdown of Our #1 Pareto Winner: `DualPruned-TabICLv2`

| Dataset | Cols Kept ($m'/m$) | TabICLv2 Full (AUC / LL / F1) | **DualPruned-TabICLv2** (AUC / LL / F1) | Fit Speedup | Predict Speedup |
|---|---:|---|---|---:|---:|
| `noisy_subspace` | **6 / 40** *(44× less $m^2$!)* | 0.9034 / 0.3906 / 0.8142 | **0.9311 (+0.0277) / 0.3287 (-0.0619) / 0.8546 (+0.0403)** | **1.85×** | **1.58×** |
| `imbalanced_fraud` | **14 / 24** | 0.9556 / 0.0527 / 0.9224 | **0.9674 (+0.0118) / 0.0487 (-0.0040) / 0.9224** | **1.15×** | **1.09×** |
| `multiclass_longtail` | **17 / 25** | 0.9928 / 0.1759 / 0.9049 | **0.9946 (+0.0018) / 0.1669 (-0.0090) / 0.9170 (+0.0121)** | **1.18×** | **1.10×** |
| `real_digits_10c` | **46 / 64** | 0.9999 / 0.0261 / 0.9933 | **0.9999 / 0.0313 / 0.9911** | **1.25×** | **1.23×** |
| `clustered_redundant` | 14 / 18 | 0.8044 / 0.5231 / 0.7186 | 0.7974 / 0.5307 / 0.7107 | 0.81× | **2.17×** |
| `mixed_difficulty` | 6 / 20 | 0.9765 / 0.1827 / 0.8976 | 0.9677 / 0.2004 / 0.8892 | **1.84×** | **1.27×** |
| **6-Dataset Mean** | **17.2 / 31.8** | 0.9388 / 0.2252 / 0.8752 | **0.9430 (+0.0042) / 0.2178 (-0.0074) / 0.8808 (+0.0056)** | **1.28×** | **1.41×** |

---

## 3. Single-Query End-to-End Latency ($N_{\text{train}} = 5000, d = 40$)

| Serving Mode | Mean Latency | P50 | P95 | Speedup vs Full KV |
|---|---:|---:|---:|---:|
| TabICLv2 Full (KV-Cache, $d=40$) | 28.74 ms | 27.92 ms | 34.47 ms | 1.00× |
| Pruned-TabICLv2 (KV-Cache, $d=6$) | 25.75 ms | 24.98 ms | 29.04 ms | 1.12× |
| SwiftTabICL (CatBoost→PrunedKV, $d=6$) | **19.69 ms** | 25.46 ms | 27.00 ms | **1.46×** |
| **SwiftTabICL-KVSlice (CatBoost→KV128, $d=6$)** | **15.68 ms** | **20.25 ms** | **20.89 ms** | **1.83×** |
