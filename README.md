# Prune, Slice, and Augment: Making TabICLv2 Faster & More Accurate

Research codebase, benchmarks, and preprint for **Prune, Slice, and Augment: Overcoming Column Bottlenecks, Quadratic Retrieval, and Smooth-Feature Blindness in TabICLv2**.

- **Paper (PDF):** [`paper/TabICLv2_Efficiency_Paper.pdf`](paper/TabICLv2_Efficiency_Paper.pdf)
- **LaTeX Source:** [`paper/main.tex`](paper/main.tex) & [`paper/references.bib`](paper/references.bib)
- **Markdown Version:** [`paper/PAPER.md`](paper/PAPER.md)

---

## Overview

Auditing the official **27.55M-parameter TabICLv2 checkpoint** (`tabicl-classifier-v2-20260212.ckpt`) reveals three bottlenecks limiting both speed and predictive accuracy:

1. **Asymmetric column compression ($\mathcal{O}(nm^2)$):** 95.4% of parameters sit in Stage 3 ($\mathrm{TF}_{\text{icl}}$), while only **4.6%** ($\mathrm{TF}_{\text{col}}$ + $\mathrm{TF}_{\text{row}}$) irreversibly compress all $m$ columns into 4 CLS tokens (512 dims). Distractor columns inflate compute quadratically and dilute the row bottleneck.
2. **Quadratic localization overhead ($\mathcal{O}(Qk^2)$):** Static cosine $k$-NN localization (Localized TabICLv2) reruns 12 layers of $\mathcal{O}(k^2)$ self-attention per query—often running slower than TabICLv2's built-in full KV-cache on single queries.
3. **Smooth-feature bias:** Scalar linear projections over cyclically grouped columns lag GBDTs on sharp axis-aligned splits.

Without pretraining TabICLv2 from scratch, we introduce three complementary methods:

- **`DualPruned-TabICLv2`** ([`src/tabicl_eff/swift_tabicl.py`](src/tabicl_eff/swift_tabicl.py)): Target-aware dual-saliency column pruning (~100 ms) combining 1D nonlinear empirical-quantile $\mathrm{PLE}\text{-}\eta^2$ with shallow randomized `ExtraTrees` interaction gain and contrast-adaptive thresholding ($\mathcal{O}(nm^2) \to \mathcal{O}(nm'^2)$). **Strictly Pareto-dominates TabICLv2 Full across all 5 metrics** (ROC-AUC, Log-Loss, Macro-F1, `fit()`, and `predict()`) with zero weight changes.
- **`AdaTabICL` & Localized KV-Slicing** ([`src/tabicl_eff/engine.py`](src/tabicl_eff/engine.py), [`src/tabicl_eff/retrievers.py`](src/tabicl_eff/retrievers.py), [`src/tabicl_eff/learned.py`](src/tabicl_eff/learned.py)): 512-parameter diagonal feature gate distilled forward-only from 12-layer QASSMax attention (~2 s) + $\mathcal{O}(Qk)$ query-only Localized KV-Slicing (**3.64× faster** than Localized TabICLv2 at $N=5000$), plus class-balanced / MMR / entropy-gated Dynamic-$k$ policies and a mechanistic proof of *prior-magnitude inversion* in frozen imbalanced KV caches.
- **`TabICL-PLR`** ([`src/tabicl_eff/tabicl_plr.py`](src/tabicl_eff/tabicl_plr.py), [`src/tabicl_eff/plr_residual.py`](src/tabicl_eff/plr_residual.py)): Zero-initialized Periodic Fourier + Empirical Quantile PLE architectural modules (+147K params = 0.5% backbone) reducing unseen synthetic SCM meta-loss by **−5.3%** across 15/15 windows in 150 CPU steps, plus a leak-free two-stage Dual-Stream architecture surpassing TabICLv2 Full.

---

## Key Results

![Accuracy-Latency Pareto Front and Per-Dataset AUC](paper/figures/fig1_pareto_front.png)

### Unified 6-Dataset Leaderboard (Apple M2 Pro CPU, Default Hyperparameters)

| Model | Mean AUC | Mean Log-Loss | Mean Macro-F1 | Mean `fit()` | Mean `predict()` | Predict Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **DualPruned-TabICLv2 (Ours)** | **0.9430** | **0.2178** | **0.8808** | **1.47 s** | 238 ms | **1.41×** |
| **TabICL-PLR Dual-Stream (Ours)** | 0.9394 | 0.2243 | 0.8719 | 25.0 s | 340 ms | 0.99× |
| TabICLv2 Full (KV-Cache, SOTA TFM) | 0.9388 | 0.2252 | 0.8752 | 1.88 s | 336 ms | 1.00× |
| **SwiftTabICL (CB → PrunedKV, Ours)** | 0.9250 | 0.2345 | 0.8720 | 4.48 s | **213 ms** | **2.50×†** |
| **AdaTabICL Repr (`attn_diag`, $k=128$)** | 0.9222 | 0.2749 | 0.8402 | 4.00 s | 9.1 s | 0.04× |
| CatBoost (default, 600 trees) | 0.9204 | 0.3014 | 0.8025 | 1.06 s | 0.7 ms | — |
| Localized TabICLv2 ($k=128$, Baseline) | 0.9201 | 0.2764 | 0.8483 | 1.50 s | 9.0 s | 0.04× |
| XGBoost (default, 500 trees) | 0.9170 | 0.3324 | 0.7863 | 1.45 s | 1.6 ms | — |
| **AdaTabICL KV-Slice (`attn_diag`, $k=128$)** | 0.9138 | 0.3845 | 0.7978 | 4.00 s | 890 ms | 1.34× ($Q=1$) |
| LightGBM (default, 500 trees) | 0.9077 | 0.4395 | 0.7786 | 5.66 s | 7.2 ms | — |
| MLP (scaled, 256-128) | 0.8892 | 0.3310 | 0.7611 | 0.18 s | 0.4 ms | — |

<sub>†Mean per-dataset speedup vs. matched TabICLv2 Full run.</sub>

### Single-Query Serving Latency ($N=5000$)

![Single-Query Serving Latency](paper/figures/fig2_single_query_latency.png)

---

## Repository Structure

```text
tabiclv2-efficiency/
├── src/tabicl_eff/
│   ├── engine.py          # TabICLCachedEngine (raw/labeled repr + 12-layer KV-Slicing)
│   ├── retrievers.py      # Static, Class-Balanced, MMR, Dynamic-k retrievers
│   ├── learned.py         # 512-param AttentionDistilledRetriever & E2E ICL retriever
│   ├── swift_tabicl.py    # DualPruned-TabICLv2 (select_salient_columns) & SwiftTabICL cascade
│   ├── tabicl_plr.py      # Universal zero-init TabICL-PLR (+147K params)
│   ├── plr_residual.py    # Two-stage Dual-Stream TabICL-PLR + ContextAdaptiveFusionGate
│   └── datasets.py        # 6-dataset multi-regime benchmark suite
├── benchmarks/            # Reproducible benchmark & ablation scripts
├── tests/                 # Exact 1.19e-7 equivalence tests vs official tabicl==2.2.1
├── results/               # Saved CSV/JSON benchmark logs, PoC checkpoints & reports
└── paper/                 # PDF paper, LaTeX source, BibTeX, and figure generator scripts
```

---

## Quickstart

```bash
# Install in a Python 3.12 virtual environment
python3.12 -m venv .venv
.venv/bin/pip install -e .

# 1. Verify exact equivalence (<1e-5) to official TabICLClassifier
.venv/bin/python -c "import tests.test_engine as t; t.test_engine_matches_official_tabicl(); t.test_retrievers_shapes_and_uniqueness(); print('OK')"

# 2. Run DualPruned-TabICLv2 & SwiftTabICL benchmarks
.venv/bin/python benchmarks/benchmark_swift.py

# 3. Run AdaTabICL retrieval & single-query latency suite
.venv/bin/python benchmarks/run_benchmark.py --n-estimators 2 --k-values 64 128 --out-dir results

# 4. Run SOTA GBDT/MLP baselines & TabICL-PLR benchmarks
.venv/bin/python benchmarks/compare_sota.py
.venv/bin/python benchmarks/benchmark_plr.py
.venv/bin/python benchmarks/train_meta_plr.py

# 5. Regenerate paper figures & PDF
.venv/bin/python paper/generate_figures.py
.venv/bin/python paper/build_pdf.py
```

---

## Citation

```bibtex
@article{adrian2026tabiclv2efficiency,
  title   = {Prune, Slice, and Augment: Overcoming Column Bottlenecks, Quadratic Retrieval, and Smooth-Feature Blindness in TabICLv2},
  author  = {Adrian, Favian},
  year    = {2026},
  note    = {Preprint}
}
```
