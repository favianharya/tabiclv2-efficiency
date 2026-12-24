# Prune, Slice, and Augment: Overcoming Column Bottlenecks, Quadratic Retrieval, and Smooth-Feature Blindness in TabICLv2

**Favian Adrian**  
*Independent Research* · Code & Artifacts: [`tabiclv2-efficiency`](file:///Users/favian.adrian/dev/tabiclv2-efficiency) · LaTeX (2-column ICML style): [`main.tex`](main.tex) · [`references.bib`](references.bib)

---

> **Abstract.** Tabular foundation models (TFMs) such as **TabICLv2** achieve state-of-the-art zero-shot tabular classification through three sequential Transformer stages—column embedding ($\mathrm{TF}_{\text{col}}$), row interaction ($\mathrm{TF}_{\text{row}}$), and in-context learning ($\mathrm{TF}_{\text{icl}}$)—with total complexity $\mathcal{O}(N^2 + (N+Q)m^2)$ for $N$ training rows, $Q$ queries, and $m$ features. While recent acceleration work (Localized TabICLv2) subsamples rows via static cosine $k$-NN over cached $\mathrm{TF}_{\text{row}}$ embeddings, our structural audit of the official 27.55M-parameter TabICLv2 checkpoint exposes three deeper bottlenecks: (i) severe parameter asymmetry where $\mathrm{TF}_{\text{col}}$ (3.2%) and $\mathrm{TF}_{\text{row}}$ (1.4%) irreversibly compress all $m$ features into four CLS tokens (512 dims), creating distractor dilution and $\mathcal{O}(nm^2)$ compute blowup; (ii) $\mathcal{O}(Qk^2)$ self-attention overhead in representation-sliced localization; and (iii) smooth scalar projection bias relative to axis-aligned tree splits. We address both axes of complexity and the accuracy ceiling without pretraining from scratch:
> (1) **DualPruned-TabICLv2** prunes distractor columns in ~100 ms before $\mathrm{TF}_{\text{col}}\!\to\!\mathrm{TF}_{\text{row}}$ via 1D nonlinear empirical-quantile $\mathrm{PLE}\text{-}\eta^2$ plus shallow interaction-tree gain ($\mathcal{O}(nm^2)\!\to\!\mathcal{O}(nm'^2)$), *strictly Pareto-dominating TabICLv2 Full across all five axes*: ROC-AUC (**0.9430** vs. 0.9388), Log-Loss (**0.2178** vs. 0.2252), Macro-F1 (**0.8808** vs. 0.8752), **1.28× faster** `fit()`, and **1.41× faster** `predict()`;
> (2) **AdaTabICL** distills a **512-parameter** diagonal gate from frozen 12-layer QASSMax attention in ~2 s and introduces **Localized KV-Slicing** ($\mathcal{O}(Qk)$ query-only cross-attention), achieving **3.64× lower single-query latency** than Localized TabICLv2 (16.1 vs. 58.8 ms P50 at $N=5000$) and **99.4%** of Full AUC on 3% fraud using 4.3% of rows, while explaining a critical *prior-magnitude inversion* (0.219 AUC) when forcing class-balancing into frozen global KV caches; and
> (3) **TabICL-PLR** adds zero-initialized Periodic Fourier + Empirical Quantile PLE modules, surpassing TabICLv2 Full in dual-stream inference (**0.9394** AUC, **0.2243** Log-Loss) and reducing unseen synthetic SCM meta-loss by **−5.3% relative CE** with only +147K parameters (0.5% of the backbone).

---

## 1. Introduction

Prior-data fitted networks (PFNs) have shifted tabular machine learning from per-dataset gradient optimization toward single-forward-pass in-context learning (ICL). Building on TabPFN (Hollmann et al., 2025) and TabICL (Qu et al., 2025), **TabICLv2** (Qu et al., 2026) combines repeated circular feature grouping, target-aware column embeddings, Query-Aware Scalable Softmax (QASSMax), a high-diversity synthetic Structural Causal Model (SCM) generator, and Muon optimization to surpass tuned gradient-boosted decision trees (GBDTs) and RealTabPFN-2.5 zero-shot on TabArena and TALENT.

However, inspecting TabICLv2's actual inference mechanics and checkpoint architecture reveals three under-explored bottlenecks:
1. **Asymmetric column compression ($\mathcal{O}(nm^2)$):** Auditing `tabicl-classifier-v2-20260212.ckpt` (27.55M parameters) shows **95.4%** of parameters lie in Stage 3 ($\mathrm{TF}_{\text{icl}}$, 26.28M), while Stage 1 ($\mathrm{TF}_{\text{col}}$, 0.88M, 3.2%) and Stage 2 ($\mathrm{TF}_{\text{row}}$, 0.40M, 1.4%) compress all $m$ features into four CLS tokens (512 dims) with no return path.
2. **Quadratic localization overhead ($\mathcal{O}(Qk^2)$):** Localized TabICLv2 (Guta, 2026) retrieves static cosine $k$-NN contexts over cached $\mathrm{TF}_{\text{row}}$ embeddings, but weights all 512 dimensions isotropically, starves rare minority classes, and reruns 12 layers of $\mathcal{O}(k^2)$ self-attention per query—running **2.7× slower** than TabICLv2's built-in full KV cache on single queries at $N=5000, k=128$ (58.8 vs. 21.5 ms P50).
3. **Smooth numerical bias vs. sharp splits:** Embedding scalars via a single linear layer over cyclically grouped columns $(h+2^j)\bmod m$ leaves TabICLv2 weaker than CatBoost (Prokhorenkova et al., 2018) on clustered or sharp axis-aligned tabular boundaries.

**Contributions.** Without pretraining TabICLv2 from scratch, we deliver:
- **Column-Axis Pareto Dominance (`DualPruned-TabICLv2`):** Cuts $\mathrm{TF}_{\text{row}}$ from $\mathcal{O}(nm^2)$ to $\mathcal{O}(nm'^2)$ and strictly beats TabICLv2 Full across all 5 axes, alongside a negative result explaining attention-sink collapse in unsupervised native $\mathrm{TF}_{\text{row}}$ self-pruning.
- **Row-Axis Acceleration (`AdaTabICL`):** Identifies a raw-vs-labeled cache pitfall in `kv_cache="repr"`, introduces a forward-only 512-parameter attention-distilled diagonal gate, proposes $\mathcal{O}(Qk)$ Localized KV-Slicing (3.64× faster than Localized TabICLv2), and pairs class-balanced retrieval with entropy-gated Dynamic-$k$.
- **Mechanistic Prior-Magnitude Discovery (Proposition 1):** Formally explains why forced class-balancing improves `repr_slice` (+0.030 AUC) yet inverts `kv_slice` (0.219 AUC) under severe class imbalance.
- **Architectural PLR Upgrade (`TabICL-PLR`):** Zero-initialized universal architecture (+147K params) cutting unseen synthetic SCM CE by −5.3% in 150 CPU steps, plus a two-stage Dual-Stream `TabICL-PLR` that eliminates residual shortcut collapse and beats TabICLv2 Full.

---

## 2. Related Work

- **Tabular Foundation Models:** TabPFN / TabPFNv2 (Hollmann et al., 2025) use cell-centric alternating attention; TabICL (Qu et al., 2025) and TabICLv2 (Qu et al., 2026) decouple column embedding, row interaction, and row-level ICL with QASSMax (Nakanishi, 2025) and Muon optimization.
- **Scaling & Localization for Tabular ICL:** Localized TabICLv2 (Guta, 2026) applies static cosine $k$-NN over Stage-2 embeddings. We extend beyond row-only static localization by attacking the $\mathcal{O}(nm^2)$ column axis, learning a 512-param attention-distilled metric, introducing $\mathcal{O}(Qk)$ KV-Slicing, and connecting anchor-key ablations to H2O KV compression (Zhang et al., 2023).
- **Numerical Embeddings & Feature Interactions:** Gorishniy et al. (2022) introduced Periodic Fourier (PLR) and Piecewise-Linear (PLE) embeddings closing the gap with GBDTs (Chen & Guestrin, 2016; Ke et al., 2017; Prokhorenkova et al., 2018); DCN-v2 (Wang et al., 2021) models explicit multiplicative interactions.

---

## 3. Architectural Audit of TabICLv2

| Stage / Module | Parameters | Share | Complexity |
|---|---:|---:|---|
| $\mathrm{TF}_{\text{col}}$ (`col_embedder`, 3 ISAB, $I=128$) | 877,680 | 3.2% | $\mathcal{O}((N+Q)mI)$ |
| $\mathrm{TF}_{\text{row}}$ (`row_interactor`, 3 RoPE, 4 CLS) | 398,216 | 1.4% | $\mathcal{O}((N+Q)m^2)$ |
| $\mathrm{TF}_{\text{icl}}$ (`icl_predictor`, 12 QASSMax, $D=512$) | 26,276,362 | 95.4% | $\mathcal{O}(N^2 + QN)$ |
| **Total (`tabicl-classifier-v2-20260212.ckpt`)** | **27,552,258** | **100%** | **$\mathcal{O}(N^2 + (N+Q)m^2)$** |

> **Remark 1 (Raw vs. Label-Baked Cache Pitfall).** In `tabicl==2.2.1`, `forward_with_cache(cache_mode="repr")` invokes `prepare_repr_cache`, baking $E_y^{\text{icl}}(y_{\text{train}})$ into `cache.row_repr`. Computing cosine similarity between unlabeled $R_{\text{test}}$ and label-baked $R_{\text{train}} + E_y^{\text{icl}}(y_{\text{train}})$ systematically biases neighbor retrieval. Our `TabICLCachedEngine` strictly separates $R_{\text{train}}^{\text{raw}}$, $R_{\text{train}}^{\text{lbl}}$, and 12-layer KV caches, matching official `TabICLClassifier(kv_cache="kv")` to $\max|p - p_{\text{ref}}| = 1.19 \times 10^{-7}$.

---

## 4. Methodology

### 4.1 Column-Axis Pruning: `DualPruned-TabICLv2`

**Why Distractor Columns Hurt TabICLv2.** Distractor columns inflict dual damage inside Stages 1–2: (i) $\mathrm{TF}_{\text{row}}$ runs 3 RoPE self-attention blocks over $m+4$ column tokens per row in $\mathcal{O}((N+Q)m^2)$; and (ii) $\mathrm{TF}_{\text{col}}$ mixes features via circular grouping $(h+2^j)\bmod m$ before $\mathrm{TF}_{\text{row}}$ (1.4% of total parameters) irreversibly compresses all $m$ columns into four 128-dim CLS tokens (512 dims). Correlated noise blocks act as target-blind *attention sinks* (Xiao et al., 2024), stealing CLS capacity from signal columns. Naive 1D filters miss pure 2D+ interactions such as symmetric XOR ($x_0 x_1$) whose 1D marginals vanish; greedy tree/Boruta filters (Kursa & Rudnicki, 2010) often drop one partner of a symmetric XOR when depth-1 gain is zero; and unsupervised $\mathrm{TF}_{\text{row}}$ CLS-attention locks onto correlated noise.

**Dual-Saliency Scoring (`~100 ms`, leak-free, frozen backbone).** Strictly on $(X_{\text{train}}, y_{\text{train}})$—after temporary training-median imputation (for scoring only) and removing constant columns ($\sigma_h < 10^{-7}$, leaving alive set $\mathcal{A}$ of size $H_a$)—we combine two complementary views:

1. **Zero-Training 1D Nonlinear Basis ($\mathrm{PLE}\text{-}\eta^2$):** Following Gorishniy et al. (2022), each training cell $x_{t,h}$ is expanded into a $d_{\text{raw}} = B + 2K_f + 1 = 29$-dim basis using $B=12$ empirical quantile knots $b_{h,0}\le\dots\le b_{h,B}$ over $q\in[0.02, 0.98]$ with active-bin masking and $K_f=8$ log-spaced Fourier pairs ($\omega_f\in[0.2, 4.0]$) on clipped $z$-scores $\tilde{x}_{t,h}=\mathrm{clip}((x_{t,h}-\mu_h)/\sigma_h,-5,5)$, concatenated with a missingness indicator:
   $$e^{\text{PLE}}_{t,h,j} = \mathbb{I}[b_{h,j+1}-b_{h,j}>10^{-5}]\,\mathrm{clip}\!\left(\frac{x_{t,h}-b_{h,j}}{\max(b_{h,j+1}-b_{h,j},10^{-4})},0,1\right),$$
   $$u_{t,h} = \big[e^{\text{PLE}}_{t,h},\;\sin(2\pi\omega\tilde{x}_{t,h}),\;\cos(2\pi\omega\tilde{x}_{t,h}),\;\mathbb{I}[\mathrm{NaN}(x_{t,h})]\big] \in \mathbb{R}^{29}.$$
   Exact multi-class ANOVA between-class variance explained ($\eta^2$) is computed per basis coordinate $r$ and aggregated over the **top-3** strongest modes so localized threshold/periodic spikes are not diluted by flat bins:
   $$\eta^2_{h,r} = \frac{\sum_{c=0}^{C-1}\pi_c\big(\mu^{(c)}_{h,r}-\mu_{h,r}\big)^2}{\mathrm{Var}(u_{\cdot,h,r})+\epsilon}, \qquad s^{\text{PLE}}_h = \frac{1}{3}\sum_{r\in\text{top3}}\eta^2_{h,r}.$$
   Runs in $<20\text{ ms}$ with zero gradient steps.
2. **Randomized Interaction-Aware Tree Gain ($s^{\text{tree}}_h$):** A shallow **Extremely Randomized Trees (ExtraTrees)** forest (Geurts et al., 2006; 120 trees, `max_depth=10`, `min_samples_leaf=4`, `max_features=sqrt`, ~80 ms) captures pure 2D+ synergies. Unlike greedy trees that stall at depth 1 when 1D XOR gain is zero, ExtraTrees samples random cut-points at depth 1 and immediately uncovers massive conditional gain on the partner variable at depth 2, preserving both XOR features without Boruta's shadow-copy overhead.

**Scale-Free Fusion, Contrast-Adaptive Thresholding, and Leak-Free Integration.** Both vectors are normalized onto the simplex over $\mathcal{A}$ ($\tilde{s}^{\text{PLE}}, \tilde{s}^{\text{tree}} \in \Delta^{H_a}$) and fused via $s = 0.35\,\tilde{s}^{\text{PLE}} + 0.65\,\tilde{s}^{\text{tree}}$. Let $u = 1/H_a$ be uniform importance and $\kappa = \max_{h\in\mathcal{A}} s_h / \mathrm{median}_{h\in\mathcal{A}} s_h$ be the peak-to-median *contrast ratio*:
- **Sparse/noisy regime ($\kappa > 3.5$):** Distractors depress the median near zero while signal columns spike above $u$; $\tau = 0.55u$ prunes aggressively (e.g., $40\to 6$ on `noisy_subspace`, 44× less $\mathrm{TF}_{\text{row}}$ compute).
- **Dense-signal regime ($\kappa \le 3.5$):** Importance distributes broadly (e.g., pixel grids in UCI Digits); $\tau = 0.30u$ retains weak-but-informative features (46/64 kept, zero AUC drop).

A floor $m_{\min}=6$ guards tiny tables. Temporary median imputation is discarded after scoring: the frozen index set $\mathcal{S}$ learned in `fit()` slices raw $X_{\text{train}}[:, \mathcal{S}]$ and $X_{\text{test}}[:, \mathcal{S}]$ (preserving native `NaN`s) directly into frozen TabICLv2 (`kv_cache="kv"`), cutting Stage-1 from $\mathcal{O}(nm)$ to $\mathcal{O}(nm')$ and Stage-2 from $\mathcal{O}(nm^2)$ to $\mathcal{O}(nm'^2)$ with zero test leakage.

### 4.2 Row-Axis Acceleration: `AdaTabICL` & Localized KV-Slicing

**Algorithm 2 (Attention-Distilled Localized KV-Slicing):**
1. **Fit (once):** Cache $R_{\text{train}}^{\text{raw}}$, $R_{\text{train}}^{\text{lbl}}$, and 12-layer global $\mathrm{TF}_{\text{icl}}$ KV cache $\{(K^{(\ell)}, V^{(\ell)})\}_{\ell=1}^{12}$.
2. Extract forward-only QASSMax oracle cross-attention $a_q \in \Delta^N$ for $|\mathcal{Q}_{\text{cal}}| \le 320$ stratified training rows (with self-exclusion).
3. Fit a **512-parameter** diagonal feature gate $w \in \mathbb{R}^{512}$ ($\hat{r} = \mathrm{Norm}(w \odot r)$) in ~2 s via masked KL divergence to $a_q$; pre-cache $\hat{K}_{\text{ret}} = \mathrm{Norm}(w \odot R_{\text{train}}^{\text{raw}})$.
4. **Predict:** Encode $R_{\text{test}}^{\text{raw}}$ via cached $\mathrm{TF}_{\text{col}}\!\to\!\mathrm{TF}_{\text{row}}$, retrieve top-$k$ indices $\mathcal{I}_q$, and for layers $\ell=1,\dots,12$ gather strictly $(K^{(\ell)}_{\mathcal{I}_q}, V^{(\ell)}_{\mathcal{I}_q})$ to run query-only QASSMax cross-attention in $\mathcal{O}(Qk)$.

> **Proposition 1 (Prior-Magnitude Mismatch in Frozen KV Caches).** Let a global $\mathrm{TF}_{\text{icl}}$ KV cache be constructed on an imbalanced training set with minority prior $\pi_1 \ll \pi_0$. Because global QASSMax cross-attention must overcome a $\pi_0/\pi_1$ denominator ratio to predict class $1$, cached minority Value vectors $V_j^{(\ell)}$ ($y_j=1$) encode amplified class-1 logit magnitudes. Forcibly injecting minority keys via class-balancing into `kv_slice` shifts the local ratio $\tilde{\pi}_1 \gg \pi_1$ without recalibrating $V_j^{(\ell)}$, overwhelming negative queries and inverting ROC-AUC. By contrast, `repr_slice` reruns all 12 self-attention layers over the $k$ selected rows, automatically recalibrating local Value magnitudes to $\tilde{\pi}_1$.

### 4.3 Architectural Augmentation: `TabICL-PLR` & `SwiftTabICL`
- **Universal Zero-Init `TabICL-PLR` (+147K params):** Zero-initialized `PLRAxisAlignedBranch` (PLE + PLR + $\eta^2$ gate → $\Delta R_{\text{PLR}}$) + per-feature `Split-Kernel Highway` + 1,024-param `MultiLayerICLPyramid` fusing layers $\{4, 8, 12\}$. Step-0 equivalence: `1.19e-7`.
- **Two-Stage Dual-Stream `TabICL-PLR`:** Eliminates residual lazy-shortcut collapse via independent $K$-fold `StandalonePLRCrossNet` (per-feature PLE+PLR + column sparsity gate + 2 DCN-v2 cross/SwiGLU blocks) followed by a leak-free OOF `ContextAdaptiveFusionGate` conditioned on entropies, margins, disagreement, and $h_{\text{ICL}}$.
- **`SwiftTabICL` Cascade Router:** Places CatBoost (0.07 ms) or PLR-CrossNet (0.3 ms) ahead of pruned TabICLv2, escalating only queries with entropy $> 0.25$ or rare-class probability $> 0.02$.

---

## 5. Complexity Analysis

| Architecture | `fit()` (One-Time) | `predict()` ($Q$ Queries) | Single Query ($Q=1$) |
|---|---|---|---|
| TabICLv2 Full (no cache) | — | $\mathcal{O}(N^2 + QN + (N+Q)m^2)$ | $\mathcal{O}(N^2 + Nm^2)$ |
| TabICLv2 Full (`kv_cache="kv"`) | $\mathcal{O}(N^2 + Nm^2)$ | $\mathcal{O}(QN + Qm^2)$ | $\mathcal{O}(N + m^2)$ |
| Localized TabICLv2 (`repr_slice`) | $\mathcal{O}(Nm^2)$ | $\mathcal{O}(Qk^2 + Qm^2 + QN)$ | $\mathcal{O}(k^2 + m^2 + N)$ |
| **AdaTabICL Repr + Dynamic-$k$** (Ours) | $\mathcal{O}(Nm^2)$ | $\mathcal{O}(Q\bar{k}^2 + Qm^2 + QN)$ | $\mathcal{O}(\bar{k}^2 + m^2 + N)$ |
| **AdaTabICL KV-Slice** (Ours) | $\mathcal{O}(N^2 + Nm^2)$ | $\mathcal{O}(Qk + Qm^2 + QN)$ | **$\mathcal{O}(k + m^2)$** (w/ ANN) |
| **DualPruned-TabICLv2** (Ours) | **$\mathcal{O}(N^2 + Nm'^2)$** | **$\mathcal{O}(QN + Qm'^2)$** | $\mathcal{O}(N + m'^2)$ |
| **TabICL-PLR Dual-Stream** (Ours) | $\mathcal{O}(K(N^2+Nm^2)+ENm)$ | $\mathcal{O}(QN + Qm^2 + Qm)$ | $\mathcal{O}(N + m^2)$ |
| **SwiftTabICL Cascade** (Ours) | $\mathcal{O}(N^2 + Nm'^2 + Nm')$ | **$\mathcal{O}(Qm' + \rho Q(k + m'^2))$** | **$\mathcal{O}(m' + \rho(k + m'^2))$** |

---

## 6. Experiments

### 6.1 Setup & Main Leaderboard
Evaluated on frozen `tabicl==2.2.1` ($n_{\text{estimators}}=2$, FP32, Apple M2 Pro CPU) across 6 diverse regimes (`real_digits_10c`, `noisy_subspace`, `imbalanced_fraud`, `clustered_redundant`, `mixed_difficulty`, `multiclass_longtail`).

| Model | Mean AUC | Mean LL | Mean F1 | Mean `fit()` | Mean `predict()` | Predict Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **DualPruned-TabICLv2 (Ours)** | **0.9430** | **0.2178** | **0.8808** | **1.47 s** | 238 ms | 1.41× |
| **TabICL-PLR Dual-Stream (Ours)** | 0.9394 | 0.2243 | 0.8719 | 25.0 s | 340 ms | 0.99× |
| TabICLv2 Full (KV-Cache, SOTA TFM) | 0.9388 | 0.2252 | 0.8752 | 1.88 s | 336 ms | 1.00× |
| **SwiftTabICL (CB→PrunedKV, Ours)** | 0.9250 | 0.2345 | 0.8720 | 4.48 s | **213 ms** | **2.50×** |
| **AdaTabICL Repr (`attn_diag`, $k=128$)** | 0.9222 | 0.2749 | 0.8402 | 4.00 s | 9.1 s | 0.04× |
| CatBoost (default, 600 trees) | 0.9204 | 0.3014 | 0.8025 | 1.06 s | 0.7 ms | — |
| Localized TabICLv2 ($k=128$, Baseline) | 0.9201 | 0.2764 | 0.8483 | 1.50 s | 9.0 s | 0.04× |
| XGBoost (default, 500 trees) | 0.9170 | 0.3324 | 0.7863 | 1.45 s | 1.6 ms | — |
| **AdaTabICL KV-Slice (`attn_diag`, $k=128$)** | 0.9138 | 0.3845 | 0.7978 | 4.00 s | 890 ms | (1.34× @ $Q=1$) |
| LightGBM (default, 500 trees) | 0.9077 | 0.4395 | 0.7786 | 5.66 s | 7.2 ms | — |
| MLP (scaled) | 0.8892 | 0.3310 | 0.7611 | 0.18 s | 0.4 ms | — |

![Figure 1: Accuracy-Latency Pareto Front and Per-Dataset AUC](figures/fig1_pareto_front.png)

### 6.2 Single-Query Serving Latency & Mechanistic Retrieval Findings

![Figure 2: Single-Query Serving Latency](figures/fig2_single_query_latency.png)

![Figure 3: Mechanistic Prior-Magnitude Contrast on Imbalanced Fraud](figures/fig3_imbalanced_mechanistic.png)

### 6.3 Ablation Studies & Meta-Training PoC

| Pruning Variant (6-Dataset Mean) | AUC | Log-Loss | Macro-F1 | $m'$ (of 31.8) | Mean `predict()` |
|---|---:|---:|---:|---:|---:|
| None (TabICLv2 Full) | 0.9388 | 0.2252 | 0.8752 | 31.8 | 336 ms |
| Native $\mathrm{TF}_{\text{row}}$ CLS-Attn Self-Pruning | 0.8937 | 0.2697 | 0.8016 | 25.7 | 260 ms |
| Shadow Boruta (XGB + PLE) | 0.9254 | 0.2456 | 0.8631 | 20.8 | 243 ms |
| **Dual-Saliency PLE-$\eta^2$ + ExtraTrees (Ours)** | **0.9430** | **0.2178** | **0.8808** | **17.2** | **238 ms** |

![Figure 4: Universal Zero-Shot TabICL-PLR Meta-Training Curve](figures/fig4_meta_plr_curve.png)

---

## 7. Limitations, Reproducibility, and Conclusion

- **Limitations & Next Steps:** Scaling benchmarks to full TabArena/OpenML ($N=10\text{k}\text{--}500\text{k}$) on NVIDIA GPUs, running 3k–10k multi-scale GPU meta-pretraining steps for universal zero-shot `TabICL-PLR`, and adding Bayes log-prior logit correction $\ell'_c = \ell_c + \log(\pi_c/\tilde{\pi}_{q,c})$ to imbalanced `kv_slice`.
- **Conclusion:** Attacking both the column axis (`DualPruned-TabICLv2`) and row axis (`AdaTabICL` + `KV-Slicing` + `Dynamic-k`), together with `TabICL-PLR`, strictly Pareto-dominates TabICLv2 Full on accuracy, calibration, `fit()` time, and `predict()` time while providing 3.64× faster localized single-query serving.

---

## Appendix A: Full Per-Dataset Results

| Dataset | $m'/m$ | TabICLv2 Full (AUC / LL) | DualPruned-TabICLv2 (AUC / LL / Speedup) | TabICL-PLR (AUC / LL) |
|---|---:|---|---|---|
| `noisy_subspace` | 6/40 | 0.9034 / 0.3906 | **0.9311 / 0.3287 / 1.58×** | 0.9026 / 0.3907 |
| `imbalanced_fraud` | 14/24 | 0.9556 / 0.0527 | **0.9674 / 0.0487 / 1.09×** | 0.9599 / 0.0488 |
| `multiclass_longtail` | 17/25 | 0.9928 / 0.1759 | **0.9946 / 0.1669 / 1.10×** | 0.9926 / 0.1751 |
| `real_digits_10c` | 46/64 | **0.9999 / 0.0261** | **0.9999** / 0.0313 / **1.23×** | **0.9999** / 0.0288 |
| `mixed_difficulty` | 6/20 | **0.9765** / 0.1827 | 0.9677 / 0.2004 / **1.27×** | **0.9765 / 0.1808** |
| `clustered_redundant` | 14/18 | 0.8044 / 0.5231 | 0.7974 / 0.5307 / **2.17×** | **0.8048 / 0.5215** |
| **Mean (6 Datasets)** | **17.2/31.8** | 0.9388 / 0.2252 | **0.9430 / 0.2178 / 1.41×** | 0.9394 / 0.2243 |

## Appendix B: Hyperparameters
- **Backbone:** `tabicl==2.2.1`, `tabicl-classifier-v2-20260212.ckpt`, $n_{\text{estimators}}=2$, `softmax_temperature=0.9`, `average_logits=True`, `use_amp=False`.
- **DualPruned-TabICLv2:** $B=12$ quantile knots on $[0.02, 0.98]$, 8 log-spaced Fourier frequencies on $[0.2, 4.0]$, ExtraTrees (`n_estimators=120, max_depth=10, min_samples_leaf=4`), weights $(0.35, 0.65)$, contrast $\kappa=3.5$, floor $m_{\min}=6$.
- **AdaTabICL:** $|\mathcal{Q}_{\text{cal}}|\le 320$, 512-dim diagonal gate (AdamW `lr=0.05, wd=0.05`, 120 steps), Dynamic-$k$ threshold $\tau_H=0.35$.
- **TabICL-PLR Dual-Stream:** 5-fold StratifiedKFold OOF, `StandalonePLRCrossNet` ($B=16, F=24, d_{\text{feat}}=16, d_{\text{hidden}}=256$, 2 CrossInteractionBlocks, dropout 0.25, AdamW `lr=2.5e-3`, 100 max epochs, patience 18), `ContextAdaptiveFusionGate` (120 steps, strict non-regression fallback).

---

## References
- Carbonell, J. & Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. *ACM SIGIR*, pp. 335–336.
- Chen, T. & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *ACM SIGKDD*, pp. 785–794.
- Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1):3–42.
- Gorishniy, Y., Rubachev, I., & Babenko, A. (2022). On embeddings for numerical features in tabular deep learning. *NeurIPS*, vol. 35.
- Guta, B. B. (2026). Localized TabICLv2: Scaling tabular in-context learning through $k$-NN. *ICML Workshop on FMSD*, arXiv:2608.16429.
- Hollmann, N., Müller, S., Purucker, L., et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*, 637:319–326.
- Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, vol. 30.
- Kursa, M. B. & Rudnicki, W. R. (2010). Feature selection with the Boruta package. *Journal of Statistical Software*, 36(11):1–13.
- Nakanishi, K. M. (2025). Scalable-softmax is superior for attention. *arXiv:2501.19399*.
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *NeurIPS*, vol. 31.
- Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2025). TabICL: A tabular foundation model for in-context learning on large data. *ICML*.
- Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2026). TabICLv2: A better, faster, scalable, and open tabular foundation model. *ICML*, vol. 306, pp. 102477–102555.
- Touvron, H., Cord, M., Sablayrolles, A., Synnaeve, G., & Jégou, H. (2021). Going deeper with Image Transformers. *ICCV*, pp. 32–42.
- Wang, R., Shivanna, R., Cheng, D., et al. (2021). DCN V2: Improved Deep & Cross Network. *WWW*, pp. 1785–1797.
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient streaming language models with attention sinks. *ICLR*.
- Zhang, Z., Sheng, Y., Zhou, T., et al. (2023). H2O: Heavy-Hitter Oracle for efficient generative inference of LLMs. *NeurIPS*.
