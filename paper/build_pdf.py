"""Build a publication-grade two-column ICML-style PDF of the paper using WeasyPrint."""

from __future__ import annotations

from pathlib import Path
import weasyprint

ROOT = Path("/Users/favian.adrian/dev/tabiclv2-efficiency")
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"

HTML_CONTENT = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Prune, Slice, and Augment: Efficient TabICLv2</title>
<style>
  @page {{
    size: letter;
    margin: 0.78in 0.62in 0.78in 0.62in;
    @top-center {{
      content: "Prune, Slice, and Augment: Overcoming Bottlenecks in TabICLv2";
      font-family: "Times New Roman", "STIXGeneral", Georgia, serif;
      font-size: 8.2pt;
      font-style: italic;
      color: #444;
      border-bottom: 0.4pt solid #bbb;
      padding-bottom: 3pt;
      margin-bottom: 8pt;
      width: 100%;
    }}
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", "STIXGeneral", Georgia, serif;
      font-size: 9pt;
      color: #222;
    }}
  }}
  @page :first {{
    @top-center {{ content: none; border-bottom: none; }}
  }}

  * {{ box-sizing: border-box; }}

  body {{
    font-family: "Times New Roman", "STIXGeneral", Georgia, serif;
    font-size: 9.3pt;
    line-height: 1.34;
    color: #111;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}

  .title-block {{
    text-align: center;
    margin-bottom: 10pt;
  }}
  .title-rule-top {{
    border: none;
    border-top: 1.6pt solid #111;
    margin: 0 0 8pt 0;
  }}
  .title-rule-bot {{
    border: none;
    border-top: 0.7pt solid #111;
    margin: 8pt 0 10pt 0;
  }}
  h1.paper-title {{
    font-size: 15.5pt;
    line-height: 1.22;
    font-weight: 700;
    margin: 0;
    text-align: center;
  }}
  .authors {{
    font-size: 10.5pt;
    font-weight: 700;
    margin: 2pt 0 2pt 0;
  }}
  .affiliation {{
    font-size: 9pt;
    color: #333;
    margin: 0 0 10pt 0;
  }}
  .abstract-box {{
    width: 89%;
    margin: 0 auto 12pt auto;
    font-size: 8.8pt;
    line-height: 1.32;
    text-align: justify;
  }}
  .abstract-title {{
    font-size: 9.5pt;
    font-weight: 700;
    text-align: center;
    margin-bottom: 4pt;
    letter-spacing: 0.3pt;
  }}

  .two-col {{
    column-count: 2;
    column-gap: 0.24in;
  }}

  .span-all {{
    margin: 7pt 0 9pt 0;
    break-inside: avoid;
  }}

  h2 {{
    font-size: 11pt;
    font-weight: 700;
    margin: 10pt 0 4pt 0;
    break-after: avoid;
    text-align: left;
  }}
  h3 {{
    font-size: 9.8pt;
    font-weight: 700;
    margin: 7pt 0 3pt 0;
    break-after: avoid;
    text-align: left;
  }}
  p {{
    margin: 0 0 5.5pt 0;
  }}
  ul, ol {{
    margin: 2pt 0 6pt 0;
    padding-left: 15pt;
  }}
  li {{
    margin-bottom: 3pt;
  }}
  code, .tt {{
    font-family: "Menlo", "Courier New", monospace;
    font-size: 8.1pt;
    color: #1a1a1a;
  }}
  sub, sup {{
    line-height: 0;
    font-size: 0.72em;
  }}
  .math {{
    font-style: italic;
  }}
  .rm {{
    font-style: normal;
  }}

  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5pt 0 6pt 0;
    break-inside: avoid;
  }}
  .eq-body {{
    flex: 1;
    text-align: center;
    font-size: 9.1pt;
  }}
  .eq-num {{
    font-size: 8.8pt;
    color: #333;
    padding-left: 6pt;
  }}

  .thm-box {{
    margin: 6pt 0 7pt 0;
    padding: 5pt 7pt;
    border-left: 2pt solid #2c4a7c;
    background: #f7f9fc;
    font-size: 8.9pt;
    break-inside: avoid;
  }}
  .thm-box .thm-head {{
    font-weight: 700;
    font-style: normal;
    color: #1b345c;
  }}
  .thm-box p {{
    margin: 0;
    font-style: italic;
  }}

  .algo-box {{
    margin: 6pt 0 8pt 0;
    border-top: 1.2pt solid #111;
    border-bottom: 1.2pt solid #111;
    padding: 4pt 0 5pt 0;
    font-size: 8.3pt;
    line-height: 1.28;
    break-inside: avoid;
    text-align: left;
  }}
  .algo-title {{
    font-weight: 700;
    border-bottom: 0.6pt solid #444;
    padding-bottom: 2.5pt;
    margin-bottom: 3.5pt;
    font-size: 8.6pt;
  }}
  .algo-box ol {{
    margin: 2pt 0 0 0;
    padding-left: 14pt;
  }}
  .algo-box li {{
    margin-bottom: 1.8pt;
  }}
  .kw {{
    font-weight: 700;
  }}

  table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.1pt;
    line-height: 1.24;
    margin: 3pt 0 2pt 0;
    text-align: left;
  }}
  table.booktabs th, table.booktabs td {{
    padding: 2.8pt 4pt;
    vertical-align: middle;
  }}
  table.booktabs thead tr {{
    border-top: 1.2pt solid #111;
    border-bottom: 0.6pt solid #111;
  }}
  table.booktabs tbody tr:last-child {{
    border-bottom: 1.2pt solid #111;
  }}
  table.booktabs tr.midrule td {{
    border-top: 0.5pt solid #888;
  }}
  table.booktabs .num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  table.booktabs .ctr {{
    text-align: center;
  }}
  table.booktabs tr.highlight {{
    background: #eef7f3;
  }}

  .tbl-wrap {{
    margin: 6pt 0 8pt 0;
    break-inside: avoid;
  }}
  .tbl-caption {{
    font-size: 8.3pt;
    line-height: 1.26;
    margin-bottom: 3.5pt;
    text-align: justify;
  }}

  .fig-wrap {{
    margin: 6pt 0 8pt 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig-wrap img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto 3.5pt auto;
  }}
  .fig-caption {{
    font-size: 8.3pt;
    line-height: 1.26;
    text-align: justify;
  }}

  .refs {{
    font-size: 8.1pt;
    line-height: 1.28;
    text-align: left;
  }}
  .refs p {{
    padding-left: 14pt;
    text-indent: -14pt;
    margin-bottom: 3pt;
  }}

  .appendix-header {{
    border-top: 0.8pt solid #999;
    padding-top: 8pt;
    margin-top: 10pt;
    break-inside: avoid;
  }}
</style>
</head>
<body>

<div class="title-block">
  <hr class="title-rule-top">
  <h1 class="paper-title">Prune, Slice, and Augment: Overcoming Column Bottlenecks,<br>Quadratic Retrieval, and Smooth-Feature Blindness in TabICLv2</h1>
  <hr class="title-rule-bot">
  <div class="authors">Favian Adrian</div>
  <div class="affiliation">Independent Research &nbsp;&middot;&nbsp; Code &amp; Artifacts: <span class="tt">tabiclv2-efficiency</span> &nbsp;&middot;&nbsp; December 2026</div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  Tabular foundation models (TFMs) such as <b>TabICLv2</b> achieve state-of-the-art zero-shot tabular classification through three sequential Transformer stages&mdash;column embedding (TF<sub>col</sub>), row interaction (TF<sub>row</sub>), and in-context learning (TF<sub>icl</sub>)&mdash;with total complexity <i>O</i>(<i>N</i><sup>2</sup> + (<i>N</i>+<i>Q</i>)<i>m</i><sup>2</sup>) for <i>N</i> training rows, <i>Q</i> queries, and <i>m</i> features. While recent acceleration work (Localized TabICLv2) subsamples rows via static cosine <i>k</i>-NN over cached TF<sub>row</sub> embeddings, our structural audit of the official 27.55M-parameter TabICLv2 checkpoint exposes three deeper bottlenecks: (i) severe parameter asymmetry where TF<sub>col</sub> (3.2%) and TF<sub>row</sub> (1.4%) irreversibly compress all <i>m</i> features into four CLS tokens (512 dims), causing distractor dilution and <i>O</i>(<i>nm</i><sup>2</sup>) compute blowup; (ii) <i>O</i>(<i>Qk</i><sup>2</sup>) self-attention overhead in representation-sliced localization; and (iii) smooth scalar projection bias relative to axis-aligned tree splits. We address both axes of complexity and the accuracy ceiling without pretraining from scratch:
  (1) <b>DualPruned-TabICLv2</b> prunes distractor columns in ~100&nbsp;ms before TF<sub>col</sub>&rarr;TF<sub>row</sub> via 1D nonlinear empirical-quantile PLE-&eta;<sup>2</sup> plus shallow interaction-tree gain (<i>O</i>(<i>nm</i><sup>2</sup>)&rarr;<i>O</i>(<i>nm</i>'<sup>2</sup>)), <i>strictly Pareto-dominating TabICLv2 Full across all five axes</i>: ROC-AUC (<b>0.9430</b> vs. 0.9388), Log-Loss (<b>0.2178</b> vs. 0.2252), Macro-F1 (<b>0.8808</b> vs. 0.8752), <b>1.28&times; faster</b> <span class="tt">fit()</span>, and <b>1.41&times; faster</b> <span class="tt">predict()</span>;
  (2) <b>AdaTabICL</b> distills a <b>512-parameter</b> diagonal gate from frozen 12-layer QASSMax attention in ~2&nbsp;s and introduces <b>Localized KV-Slicing</b> (<i>O</i>(<i>Qk</i>) query-only cross-attention), achieving <b>3.64&times; lower single-query latency</b> than Localized TabICLv2 (16.1 vs. 58.8&nbsp;ms P50 at <i>N</i>=5000) and <b>99.4%</b> of Full AUC on 3% fraud using 4.3% of rows, while explaining a critical <i>prior-magnitude inversion</i> (0.219 AUC) when forcing class-balancing into frozen global KV caches; and
  (3) <b>TabICL-PLR</b> adds zero-initialized Periodic Fourier + Empirical Quantile PLE modules, surpassing TabICLv2 Full in dual-stream inference (<b>0.9394</b> AUC, <b>0.2243</b> Log-Loss) and reducing unseen synthetic SCM meta-loss by <b>&minus;5.3% relative CE</b> with only +147K parameters (0.5% of the backbone).
</div>

<div class="two-col">

<h2>1. Introduction</h2>
<p>Prior-data fitted networks (PFNs) have shifted tabular machine learning from per-dataset gradient optimization toward single-forward-pass in-context learning (ICL). Building on TabPFN (Hollmann et al., 2025) and TabICL (Qu et al., 2025), <b>TabICLv2</b> (Qu et al., 2026) combines repeated circular feature grouping, target-aware column embeddings, Query-Aware Scalable Softmax (QASSMax), a high-diversity synthetic Structural Causal Model (SCM) generator, and Muon optimization to surpass tuned gradient-boosted decision trees (GBDTs) and RealTabPFN-2.5 zero-shot on TabArena and TALENT.</p>

<p>However, inspecting TabICLv2&rsquo;s inference mechanics and official checkpoint architecture reveals three under-explored bottlenecks that limit both efficiency and predictive accuracy:</p>

<ol>
  <li><b>Asymmetric column compression (<i>O</i>(<i>nm</i><sup>2</sup>)).</b> Auditing <span class="tt">tabicl-classifier-v2-20260212.ckpt</span> (27.55M parameters) shows that <b>95.4%</b> of parameters reside in Stage 3 (TF<sub>icl</sub>, 26.28M), while Stage 1 (TF<sub>col</sub>, 0.88M, 3.2%) and Stage 2 (TF<sub>row</sub>, 0.40M, 1.4%) irreversibly compress all <i>m</i> features into four CLS tokens (512 dims). On wide tables with distractor columns, TF<sub>row</sub> incurs quadratic <i>O</i>(<i>nm</i><sup>2</sup>) compute while compressing noise into the 512-dim bottleneck.</li>
  <li><b>Quadratic localization overhead (<i>O</i>(<i>Qk</i><sup>2</sup>)).</b> Localized TabICLv2 (Guta, 2026) mitigates row scaling via static cosine <i>k</i>-NN over cached TF<sub>row</sub> embeddings. Yet isotropic cosine weights noisy and informative CLS dims equally, starves rare minority classes, and reruns 12 layers of <i>O</i>(<i>k</i><sup>2</sup>) self-attention per query&mdash;running <b>2.7&times; slower</b> than TabICLv2&rsquo;s built-in full KV cache on single queries at <i>N</i>=5000, <i>k</i>=128 (58.8 vs. 21.5&nbsp;ms P50).</li>
  <li><b>Smooth numerical bias vs. sharp splits.</b> Embedding scalars via a single linear projection over cyclically grouped columns (<i>h</i> + 2<sup><i>j</i></sup>) mod <i>m</i> leaves TabICLv2 weaker than CatBoost (Prokhorenkova et al., 2018) on clustered or sharp axis-aligned numerical boundaries.</li>
</ol>

<p><b>Contributions.</b> Without pretraining TabICLv2 from scratch, we make four concrete contributions:</p>
<ul>
  <li><b>Column-Axis Pareto Dominance (DualPruned-TabICLv2):</b> Combining 1D nonlinear empirical-quantile PLE-&eta;<sup>2</sup> (Gorishniy et al., 2022) with randomized shallow interaction-tree saliency (Geurts et al., 2006) in ~100&nbsp;ms cuts TF<sub>row</sub> from <i>O</i>(<i>nm</i><sup>2</sup>) to <i>O</i>(<i>nm</i>'<sup>2</sup>) and strictly beats TabICLv2 Full across ROC-AUC, Log-Loss, Macro-F1, <span class="tt">fit()</span>, and <span class="tt">predict()</span> simultaneously. We also document why unsupervised native TF<sub>row</sub> CLS-attention self-pruning suffers attention-sink collapse (Xiao et al., 2024) on correlated distractors.</li>
  <li><b>Row-Axis Acceleration (AdaTabICL):</b> We catch a subtle label-baking pitfall in <span class="tt">kv_cache="repr"</span>, introduce a forward-only <b>512-parameter attention-distilled diagonal gate</b>, propose <b>Localized KV-Slicing</b> (<i>O</i>(<i>Qk</i>) query-only cross-attention, 3.64&times; faster than Localized TabICLv2), and pair class-balanced retrieval with entropy-gated <b>Dynamic-<i>k</i></b> (1.62&times; faster and +0.020 AUC on 3% fraud).</li>
  <li><b>Mechanistic Prior-Magnitude Discovery:</b> We explain why forced class-balancing improves <span class="tt">repr_slice</span> (+0.030 AUC) yet catastrophically inverts <span class="tt">kv_slice</span> (0.219 AUC) under severe class imbalance, establishing exact deployment rules.</li>
  <li><b>Architectural PLR Upgrade (TabICL-PLR):</b> We design a zero-initialized universal architecture (+147K params = 0.5% backbone) cutting unseen synthetic SCM CE by &minus;5.3% in 150 CPU meta-steps, plus a two-stage Dual-Stream TabICL-PLR that eliminates residual shortcut collapse and beats TabICLv2 Full in AUC and Log-Loss.</li>
</ul>

<h2>2. Related Work</h2>
<p><b>Tabular Foundation Models.</b> TabPFN and TabPFNv2 (Hollmann et al., 2025) pioneered synthetic-prior ICL via cell-centric alternating attention. TabICL (Qu et al., 2025) and TabICLv2 (Qu et al., 2026) decouple column embedding, row interaction, and row-level ICL using QASSMax (Nakanishi, 2025) and Muon optimization to scale toward million-row tables.</p>
<p><b>Scaling &amp; Localization for Tabular ICL.</b> Localized TabICLv2 (Guta, 2026) reduces Stage-3 cost via static cosine <i>k</i>-NN over Stage-2 embeddings. Our work advances beyond static row-only localization by (i) pruning the <i>O</i>(<i>nm</i><sup>2</sup>) column axis, (ii) replacing isotropic cosine with a 512-parameter attention-distilled metric, (iii) introducing <i>O</i>(<i>Qk</i>) Localized KV-Slicing, and (iv) analyzing anchor-token and prior-magnitude dynamics analogous to H2O KV compression in LLMs (Zhang et al., 2023).</p>
<p><b>Numerical Embeddings &amp; Interactions.</b> Gorishniy et al. (2022) showed Periodic Fourier (PLR) and Piecewise-Linear (PLE) embeddings close the gap between neural nets and GBDTs (Chen &amp; Guestrin, 2016; Ke et al., 2017; Prokhorenkova et al., 2018). DCN-v2 (Wang et al., 2021) models explicit multiplicative interactions. We integrate both into TabICLv2 via zero-initialized residual pathways.</p>

<h2>3. Architectural Audit of TabICLv2</h2>
<p>Given <i>X</i> = [<i>X</i><sub>train</sub>; <i>X</i><sub>test</sub>] &isin; &Ropf;<sup>(<i>N</i>+<i>Q</i>)&times;<i>m</i></sup> and training labels <i>y</i><sub>train</sub> &isin; {{0,&hellip;,<i>C</i>&minus;1}}<sup><i>N</i></sup>, TabICLv2 executes three sequential stages (Table&nbsp;1): (1) TF<sub>col</sub> groups columns cyclically via (<i>h</i>+2<sup><i>j</i></sup>) mod <i>m</i>, injects training targets, and runs 3 ISAB blocks (<i>I</i>=128) in <i>O</i>((<i>N</i>+<i>Q</i>)<i>mI</i>); (2) TF<sub>row</sub> prepends 4 learnable CLS tokens and runs 3 RoPE blocks in <i>O</i>((<i>N</i>+<i>Q</i>)<i>m</i><sup>2</sup>), outputting <i>R</i> &isin; &Ropf;<sup>(<i>N</i>+<i>Q</i>)&times;512</sup>; and (3) TF<sub>icl</sub> adds label embeddings <i>E<sub>y</sub></i>(<i>y</i><sub>train</sub>) to training rows, runs 12 QASSMax blocks, and decodes only layer&nbsp;12.</p>

<div class="tbl-wrap">
  <div class="tbl-caption"><b>Table 1.</b> Parameter and complexity audit of the official TabICLv2 checkpoint (<span class="tt">tabicl-classifier-v2-20260212.ckpt</span>). Only 4.6% of parameters handle all column and row compression.</div>
  <table class="booktabs">
    <thead>
      <tr><th>Stage / Module</th><th class="num">Params</th><th class="num">Share</th><th>Complexity</th></tr>
    </thead>
    <tbody>
      <tr><td>TF<sub>col</sub> (<span class="tt">col_embedder</span>)</td><td class="num">877,680</td><td class="num">3.2%</td><td><i>O</i>((<i>N</i>+<i>Q</i>)<i>mI</i>)</td></tr>
      <tr><td>TF<sub>row</sub> (<span class="tt">row_interactor</span>)</td><td class="num">398,216</td><td class="num">1.4%</td><td><i>O</i>((<i>N</i>+<i>Q</i>)<i>m</i><sup>2</sup>)</td></tr>
      <tr><td>TF<sub>icl</sub> (<span class="tt">icl_predictor</span>)</td><td class="num">26,276,362</td><td class="num">95.4%</td><td><i>O</i>(<i>N</i><sup>2</sup> + <i>QN</i>)</td></tr>
      <tr class="midrule"><td><b>Total</b></td><td class="num"><b>27,552,258</b></td><td class="num"><b>100%</b></td><td><i>O</i>(<i>N</i><sup>2</sup>+(<i>N</i>+<i>Q</i>)<i>m</i><sup>2</sup>)</td></tr>
    </tbody>
  </table>
</div>

<div class="thm-box">
  <p><span class="thm-head">Remark 1 (Raw vs. Label-Baked Cache Pitfall).</span> In <span class="tt">tabicl==2.2.1</span>, <span class="tt">forward_with_cache(cache_mode="repr")</span> calls <span class="tt">prepare_repr_cache</span>, baking <i>E<sub>y</sub></i>(<i>y</i><sub>train</sub>) into <span class="tt">cache.row_repr</span>. Computing cosine similarity between unlabeled <i>R</i><sub>test</sub> and label-baked <i>R</i><sub>train</sub> + <i>E<sub>y</sub></i>(<i>y</i><sub>train</sub>) biases neighbor retrieval. Our <span class="tt">TabICLCachedEngine</span> strictly separates raw <i>R</i><sub>train</sub><sup>raw</sup> from labeled <i>R</i><sub>train</sub><sup>lbl</sup> and 12-layer KV caches, matching official <span class="tt">TabICLClassifier(kv_cache="kv")</span> to max|<i>p</i> &minus; <i>p</i><sub>ref</sub>| = 1.19&times;10<sup>&minus;7</sup>.</p>
</div>

<h2>4. Methodology</h2>

<h3>4.1 Column-Axis Pruning: DualPruned-TabICLv2</h3>
<p><b>Why Distractor Columns Hurt TabICLv2.</b> Distractor features inflict dual damage inside Stages&nbsp;1&ndash;2: (i) TF<sub>row</sub> runs 3 RoPE self-attention blocks over all <i>m</i>+4 column tokens per row in <i>O</i>((<i>N</i>+<i>Q</i>)<i>m</i><sup>2</sup>); and (ii) TF<sub>col</sub> mixes features via circular grouping (<i>h</i>+2<sup><i>j</i></sup>) mod <i>m</i> before TF<sub>row</sub> (1.4% of total parameters) irreversibly pools all <i>m</i> columns into four 128-dim CLS tokens (512 dims). Correlated noise blocks act as target-blind <i>attention sinks</i> (Xiao et al., 2024), stealing CLS capacity from signal columns and degrading downstream TF<sub>icl</sub>. Fast pre-pruning for tabular foundation models faces three pitfalls simultaneously: univariate filters miss pure 2D+ interactions such as symmetric XOR (<i>x</i><sub>0</sub><i>x</i><sub>1</sub>) whose 1D marginals vanish; greedy tree/Boruta filters (Kursa &amp; Rudnicki, 2010) often drop one partner of a symmetric XOR when depth-1 gain is zero; and unsupervised native TF<sub>row</sub> CLS-attention collapses onto correlated noise (Section&nbsp;6.4).</p>

<p><b>Dual-Saliency Scoring.</b> We propose <b>DualPruned-TabICLv2</b> (Algorithm&nbsp;1), a target-aware, leak-free column pruner running in ~100&nbsp;ms strictly on (<i>X</i><sub>train</sub>, <i>y</i><sub>train</sub>) without modifying any TabICLv2 weights. After temporarily imputing missing values with training column medians (solely for scoring) and removing constant columns (&sigma;<sub><i>h</i></sub> &lt; 10<sup>&minus;7</sup>, leaving alive set <i>A</i> of size <i>H<sub>a</sub></i>), we compute two complementary saliency views:</p>

<p><b>(1) Zero-Training 1D Nonlinear Basis (PLE-&eta;<sup>2</sup>):</b> Following Gorishniy et al. (2022), each training scalar <i>x<sub>t,h</sub></i> is expanded into a <i>d</i><sub>raw</sub> = <i>B</i> + 2<i>K<sub>f</sub></i> + 1 = 29-dim basis strictly on <i>X</i><sub>train</sub> using <i>B</i>=12 empirical quantile knots <i>b</i><sub><i>h</i>,0</sub> &le; &hellip; &le; <i>b</i><sub><i>h</i>,<i>B</i></sub> over <i>q</i> &isin; [0.02, 0.98] with active-bin masking, <i>K<sub>f</sub></i>=8 log-spaced Fourier pairs (&omega;<sub><i>f</i></sub> &isin; [0.2, 4.0]) on clipped <i>z</i>-scores <i>x&#771;<sub>t,h</sub></i> = clip((<i>x<sub>t,h</sub></i> &minus; &mu;<sub><i>h</i></sub>)/&sigma;<sub><i>h</i></sub>, &minus;5, 5), and a binary missingness flag:</p>
<div class="eq-row">
  <div class="eq-body"><i>e</i><sup>PLE</sup><sub><i>t,h,j</i></sub> = <b>1</b>[<i>b</i><sub><i>h,j</i>+1</sub>&minus;<i>b<sub>h,j</sub></i>&gt;10<sup>&minus;5</sup>] &middot; clip((<i>x<sub>t,h</sub></i>&minus;<i>b<sub>h,j</sub></i>) / max(<i>b</i><sub><i>h,j</i>+1</sub>&minus;<i>b<sub>h,j</sub></i>, 10<sup>&minus;4</sup>), 0, 1),</div>
  <div class="eq-num">(1)</div>
</div>
<div class="eq-row">
  <div class="eq-body"><i>u<sub>t,h</sub></i> = [<i>e</i><sup>PLE</sup><sub><i>t,h</i></sub>, sin(2&pi;&omega;<i>x&#771;<sub>t,h</sub></i>), cos(2&pi;&omega;<i>x&#771;<sub>t,h</sub></i>), <b>1</b>[NaN(<i>x<sub>t,h</sub></i>)]] &isin; &Ropf;<sup>29</sup>.</div>
  <div class="eq-num">(2)</div>
</div>
<p>Active-bin masking zeros collapsed intervals on discrete columns. We evaluate exact multi-class ANOVA between-class variance explained (&eta;<sup>2</sup>) per coordinate <i>r</i> &isin; {{1,&hellip;,29}} and average the <b>top-3</b> strongest modes so localized threshold or periodic spikes (activating only 2&ndash;4 bins) are not diluted by flat intervals:</p>
<div class="eq-row">
  <div class="eq-body">&eta;<sup>2</sup><sub><i>h,r</i></sub> = &Sigma;<sub><i>c</i></sub> &pi;<sub><i>c</i></sub>(&mu;<sup>(<i>c</i>)</sup><sub><i>h,r</i></sub> &minus; &mu;<sub><i>h,r</i></sub>)<sup>2</sup> / (Var(<i>u</i><sub>&middot;,<i>h,r</i></sub>) + &epsilon;), &nbsp; <i>s</i><sup>PLE</sup><sub><i>h</i></sub> = mean(top-3<sub><i>r</i></sub> &eta;<sup>2</sup><sub><i>h,r</i></sub>).</div>
  <div class="eq-num">(3)</div>
</div>
<p>This detects linear, quadratic (<i>x</i><sup>2</sup>), periodic (sin&thinsp;<i>x</i>), multimodal, and missingness signals in &lt;20&nbsp;ms with zero gradient steps.</p>

<p><b>(2) Randomized Interaction-Aware Tree Gain (<i>s</i><sup>tree</sup><sub><i>h</i></sub>):</b> To recover pure 2D+ synergies invisible to 1D marginals, we fit a shallow Extremely Randomized Trees (ExtraTrees) forest (Geurts et al., 2006; 120 trees, depth 10, <span class="tt">min_samples_leaf=4</span>, <span class="tt">max_features=&radic;m</span>, ~80&nbsp;ms) on (<i>X</i><sub>train</sub>, <i>y</i><sub>train</sub>) for mean impurity-decrease importance <i>s</i><sup>tree</sup><sub><i>h</i></sub>. Crucially, unlike greedy trees that stall at depth&nbsp;1 when marginal gain on symmetric XOR (<i>x</i><sub>0</sub><i>x</i><sub>1</sub>) is zero, ExtraTrees samples cut-points uniformly at random at depth&nbsp;1 and immediately unlocks the large conditional gain on the partner variable at depth&nbsp;2&mdash;retaining <i>both</i> XOR partners without Boruta&rsquo;s shadow-copy overhead.</p>

<p><b>Scale-Free Fusion, Contrast-Adaptive Thresholding, &amp; Leak-Free Integration.</b> Both vectors are normalized onto the simplex over alive columns (<i>s&#771;</i><sup>PLE</sup>, <i>s&#771;</i><sup>tree</sup> &isin; &Delta;<sup><i>H<sub>a</sub></i></sup>) and fused via <i>s</i> = 0.35&thinsp;<i>s&#771;</i><sup>PLE</sup> + 0.65&thinsp;<i>s&#771;</i><sup>tree</sup> (weighting ExtraTrees higher since it covers both 1D splits and 2D+ interactions, while PLE-&eta;<sup>2</sup> protects smooth/periodic and rare-class marginals). Let <i>u</i> = 1/<i>H<sub>a</sub></i> be uniform importance and define the peak-to-median <i>contrast ratio</i> &kappa; = max<sub><i>h</i>&isin;<i>A</i></sub> <i>s<sub>h</sub></i> / median<sub><i>h</i>&isin;<i>A</i></sub> <i>s<sub>h</sub></i>: (i) in <b>sparse/noisy tables (&kappa; &gt; 3.5)</b>, distractors depress the median near zero while signal columns spike above <i>u</i>, so &tau; = 0.55<i>u</i> prunes aggressively (e.g., 40&rarr;6 on <span class="tt">noisy_subspace</span>, cutting TF<sub>row</sub> compute 44&times;); (ii) in <b>dense-signal tables (&kappa; &le; 3.5)</b>, importance spreads broadly (e.g., UCI Digits pixels), so &tau; = 0.30<i>u</i> retains weak-but-informative features (46/64 kept, zero AUC loss). A floor <i>m</i><sub>min</sub>=6 guards tiny tables. Temporary median imputation is discarded after scoring: the frozen index set <i>S</i> (<i>m</i>'=|<i>S</i>|&le;<i>m</i>) learned in <span class="tt">fit()</span> slices raw <i>X</i><sub>train</sub>[:, <i>S</i>] and <i>X</i><sub>test</sub>[:, <i>S</i>] (preserving native <span class="tt">NaN</span>s) directly into frozen TabICLv2 (<span class="tt">kv_cache="kv"</span>), cutting Stage&nbsp;1 from <i>O</i>(<i>nm</i>)&rarr;<i>O</i>(<i>nm</i>') and Stage&nbsp;2 from <i>O</i>(<i>nm</i><sup>2</sup>)&rarr;<i>O</i>(<i>nm</i>'<sup>2</sup>) with zero test leakage.</p>

<div class="algo-box">
  <div class="algo-title">Algorithm 1: Dual-Saliency Column Pruning (DualPruned-TabICLv2)</div>
  <ol>
    <li><span class="kw">Require:</span> Training data (<i>X</i><sub>train</sub>, <i>y</i><sub>train</sub>) with <i>m</i> columns; floor <i>m</i><sub>min</sub> = 6.</li>
    <li>Copy <i>X</i><sub>train</sub> and impute <span class="tt">NaN</span>s with training medians (for scoring only).</li>
    <li>Drop constant columns (&sigma;<sub><i>h</i></sub> &lt; 10<sup>&minus;7</sup>); let <i>A</i> be alive indices (<i>H<sub>a</sub></i> = |<i>A</i>|).</li>
    <li>Compute 1D nonlinear PLE-&eta;<sup>2</sup> scores <i>s</i><sup>PLE</sup> via Eqs.&nbsp;(1)&ndash;(3) on (<i>X</i><sub>train</sub>, <i>y</i><sub>train</sub>).</li>
    <li>Fit depth-10 ExtraTrees (120 trees) on (<i>X</i><sub>train</sub>, <i>y</i><sub>train</sub>) for impurity gain <i>s</i><sup>tree</sup>.</li>
    <li>Normalize over <i>A</i> into &Delta;<sup><i>H<sub>a</sub></i></sup>; fuse <i>s</i> = 0.35&thinsp;<i>s&#771;</i><sup>PLE</sup> + 0.65&thinsp;<i>s&#771;</i><sup>tree</sup>.</li>
    <li>Let <i>u</i> = 1/<i>H<sub>a</sub></i> and contrast &kappa; = max(<i>s</i>) / median(<i>s</i>). Set &tau; = 0.55<i>u</i> if &kappa; &gt; 3.5 else 0.30<i>u</i>.</li>
    <li><span class="kw">Return</span> frozen indices <i>S</i> = {{<i>h</i> &isin; <i>A</i> : <i>s<sub>h</sub></i> &ge; &tau;}} (or top-<i>m</i><sub>min</sub>) to slice raw <i>X</i><sub>train</sub>[:, <i>S</i>], <i>X</i><sub>test</sub>[:, <i>S</i>].</li>
  </ol>
</div>

<h3>4.2 Row-Axis Acceleration: AdaTabICL &amp; KV-Slicing</h3>
<p><b>512-Parameter Attention-Distilled Diagonal Metric.</b> Overparameterized 131K-param MLP adapters overfit small calibration sets (Section&nbsp;6.4). We instead fit a <b>512-parameter diagonal gate</b> <i>w</i> &isin; &Ropf;<sup>512</sup> (initialized to <b>1</b>) and scalar temperature &tau;:</p>
<div class="eq-row">
  <div class="eq-body"><i>r&#770;</i> = (<i>w</i> &odot; <i>r</i>) / &#8214;<i>w</i> &odot; <i>r</i>&#8214;<sub>2</sub>, &nbsp;&nbsp;&nbsp; <i>s</i><sub>&theta;</sub>(<i>r<sub>q</sub></i>, <i>r<sub>j</sub></i>) = &tau;&thinsp;&langle;<i>r&#770;<sub>q</sub></i>, <i>r&#770;<sub>j</sub></i>&rangle;.</div>
  <div class="eq-num">(4)</div>
</div>
<p>On a stratified calibration subset |<i>Q</i><sub>cal</sub>| &le; 320, a <i>forward-only</i> pass through frozen TF<sub>icl</sub> (with self-exclusion masks) extracts exact QASSMax cross-attention mass <i>a<sub>q</sub></i> &isin; &Delta;<sup><i>N</i></sup> averaged across all 12 layers and heads. Fitting (<i>w</i>, &tau;) via masked KL divergence takes ~2&nbsp;s on CPU with zero Transformer backpropagation.</p>

<p><b>Localized KV-Slicing (<i>O</i>(<i>Qk</i>)).</b> Rather than rerunning 12 layers of <i>O</i>(<i>k</i><sup>2</sup>) self-attention on <i>k</i> retrieved rows (<span class="tt">repr_slice</span>), AdaTabICL precomputes global training key-value caches (<i>K</i><sup>(&ell;)</sup>, <i>V</i><sup>(&ell;)</sup>) once during <span class="tt">fit()</span>, gathers strictly the top-<i>k</i> slices per query, and runs query-only QASSMax cross-attention in <i>O</i>(<i>LQk</i>) (Algorithm&nbsp;2).</p>

<div class="algo-box">
  <div class="algo-title">Algorithm 2: AdaTabICL Attention-Distilled Localized KV-Slicing</div>
  <ol>
    <li><span class="kw">Fit (once):</span> Cache <i>R</i><sub>train</sub><sup>raw</sup>, <i>R</i><sub>train</sub><sup>lbl</sup>, and 12-layer global KV cache {{(<i>K</i><sup>(&ell;)</sup>, <i>V</i><sup>(&ell;)</sup>)}}<sub>&ell;=1..12</sub>.</li>
    <li>Extract forward-only QASSMax oracle attention <i>a<sub>q</sub></i> on |<i>Q</i><sub>cal</sub>| &le; 320 stratified rows (excluding self).</li>
    <li>Fit 512-param diagonal gate <i>w</i> via masked KL to <i>a<sub>q</sub></i>; pre-cache <i>K&#770;</i><sub>ret</sub> = Norm(<i>w</i> &odot; <i>R</i><sub>train</sub><sup>raw</sup>).</li>
    <li><span class="kw">Predict:</span> Encode <i>R</i><sub>test</sub><sup>raw</sup> via cached TF<sub>col</sub>&rarr;TF<sub>row</sub>; retrieve top-<i>k</i> indices <i>I<sub>q</sub></i> via dot product.</li>
    <li><span class="kw">For</span> &ell; = 1, &hellip;, 12: gather <i>K</i><sup>(&ell;)</sup><sub><i>I<sub>q</sub></i></sub>, <i>V</i><sup>(&ell;)</sup><sub><i>I<sub>q</sub></i></sub>; run query-only QASSMax cross-attention (<i>O</i>(<i>Qk</i>)).</li>
    <li><span class="kw">Return</span> decoded class probabilities.</li>
  </ol>
</div>

<div class="thm-box">
  <p><span class="thm-head">Proposition 1 (Prior-Magnitude Mismatch in Frozen KV Caches).</span> Let a global TF<sub>icl</sub> KV cache be built on an imbalanced training set with minority prior &pi;<sub>1</sub> &ll; &pi;<sub>0</sub>. Because global QASSMax cross-attention over all <i>N</i> keys must overcome a &pi;<sub>0</sub>/&pi;<sub>1</sub> denominator ratio to predict class&nbsp;1, cached minority Value vectors <i>V<sub>j</sub></i><sup>(&ell;)</sup> (<i>y<sub>j</sub></i>=1) encode amplified class-1 logit magnitudes. Slicing the cache via forced class-balancing raises local minority ratio &pi;&#771;<sub>1</sub> &gg; &pi;<sub>1</sub> without re-running self-attention to recalibrate <i>V<sub>j</sub></i><sup>(&ell;)</sup>, causing minority values to overwhelm negative queries and invert ROC-AUC. By contrast, <span class="tt">repr_slice</span> reruns all 12 self-attention blocks over the <i>k</i> selected rows, automatically recalibrating Value magnitudes to &pi;&#771;<sub>1</sub>.</p>
</div>

<p>For <span class="tt">repr_slice</span>, we pair <span class="tt">attn_diagonal</span> with <b>Class-Balanced Retrieval</b> (reserving &alpha;<i>k</i> slots equally across classes), vectorized <b>MMR</b> (Carbonell &amp; Goldstein, 1998), and <b>Dynamic-<i>k</i></b> (Stage-A pass at <i>k</i><sub>small</sub>=32, escalating only queries with normalized entropy <i>H</i>(<i>p<sub>q</sub></i>)/log <i>C</i> &gt; &tau;<sub><i>H</i></sub> to <i>k</i><sub>large</sub>=128).</p>

<h3>4.3 Architectural Augmentation: TabICL-PLR &amp; SwiftTabICL</h3>
<p><b>Universal Zero-Init TabICL-PLR (+147K params, 0.5% backbone).</b> To remain column-count-agnostic while adding axis-aligned numerical geometry, we attach three zero-initialized modules to frozen TabICLv2: (1) <span class="tt">PLRAxisAlignedBranch</span> (PLE + periodic PLR + &eta;<sup>2</sup> saliency gate &rarr; zero-init residual &Delta;<i>R</i><sub>PLR</sub> &isin; &Ropf;<sup>512</sup> added to TF<sub>row</sub>); (2) <span class="tt">Split-Kernel Highway</span> (saliency-weighted per-feature Nadaraya-Watson kernel bypassing the 512-dim choke); and (3) <span class="tt">MultiLayerICLPyramid</span> (1,024 params fusing layers {{4, 8, 12}} via zero-init LayerScale; Touvron et al., 2021). Step-0 equivalence: 1.19&times;10<sup>&minus;7</sup>.</p>
<p><b>Two-Stage Dual-Stream TabICL-PLR.</b> Training a residual head jointly on top of TabICLv2&rsquo;s accurate logits suffers <i>residual lazy-shortcut collapse</i>. We instead train an independent <i>K</i>-fold ensemble of <span class="tt">StandalonePLRCrossNet</span> (per-feature PLE+PLR &rarr; column sparsity gate &rarr; 2 DCN-v2 cross + SwiGLU blocks) first, then fit a <span class="tt">ContextAdaptiveFusionGate</span> on strictly leak-free <i>K</i>-fold OOF predictions conditioned on both streams&rsquo; entropies, top-2 margins, disagreement, and an 8-dim projection of <i>h</i><sub>ICL</sub>.</p>
<p><b>Cascade Router (SwiftTabICL).</b> Places a fast stream (CatBoost at 0.07&nbsp;ms or PLR-CrossNet at 0.3&nbsp;ms) ahead of pruned TabICLv2, escalating only queries with entropy &gt; 0.25 <i>or</i> rare-class probability &gt; 0.02.</p>

</div>
<div class="span-all">
  <div class="tbl-caption"><b>Table 2.</b> Exact asymptotic complexity across TabICLv2 baselines and our proposed methods (<i>N</i>: train rows, <i>Q</i>: queries, <i>m</i>: features, <i>m</i>'&le;<i>m</i>: pruned features, <i>k</i>&ll;<i>N</i>: local context, <i>k&#772;</i>: mean dynamic-<i>k</i>, &rho;: escalation rate, <i>K</i>: OOF folds, <i>E</i>: epochs). Exact retrieval adds <i>O</i>(<i>QN</i>), reducible to <i>O</i>(<i>Q</i> log <i>N</i>) via ANN.</div>
  <table class="booktabs">
    <thead>
      <tr><th>Architecture</th><th><span class="tt">fit()</span> (One-Time)</th><th><span class="tt">predict()</span> (<i>Q</i> Queries)</th><th>Single Query (<i>Q</i>=1)</th></tr>
    </thead>
    <tbody>
      <tr><td>TabICLv2 Full (no cache)</td><td>&mdash;</td><td><i>O</i>(<i>N</i><sup>2</sup> + <i>QN</i> + (<i>N</i>+<i>Q</i>)<i>m</i><sup>2</sup>)</td><td><i>O</i>(<i>N</i><sup>2</sup> + <i>Nm</i><sup>2</sup>)</td></tr>
      <tr><td>TabICLv2 Full (<span class="tt">kv_cache="kv"</span>)</td><td><i>O</i>(<i>N</i><sup>2</sup> + <i>Nm</i><sup>2</sup>)</td><td><i>O</i>(<i>QN</i> + <i>Qm</i><sup>2</sup>)</td><td><i>O</i>(<i>N</i> + <i>m</i><sup>2</sup>)</td></tr>
      <tr><td>Localized TabICLv2 (<span class="tt">repr_slice</span>)</td><td><i>O</i>(<i>Nm</i><sup>2</sup>)</td><td><i>O</i>(<i>Qk</i><sup>2</sup> + <i>Qm</i><sup>2</sup> + <i>QN</i>)</td><td><i>O</i>(<i>k</i><sup>2</sup> + <i>m</i><sup>2</sup> + <i>N</i>)</td></tr>
      <tr class="midrule"><td><b>AdaTabICL Repr + Dynamic-<i>k</i></b> (Ours)</td><td><i>O</i>(<i>Nm</i><sup>2</sup>)</td><td><i>O</i>(<i>Qk&#772;</i><sup>2</sup> + <i>Qm</i><sup>2</sup> + <i>QN</i>)</td><td><i>O</i>(<i>k&#772;</i><sup>2</sup> + <i>m</i><sup>2</sup> + <i>N</i>)</td></tr>
      <tr><td><b>AdaTabICL KV-Slice</b> (Ours)</td><td><i>O</i>(<i>N</i><sup>2</sup> + <i>Nm</i><sup>2</sup>)</td><td><i>O</i>(<i>Qk</i> + <i>Qm</i><sup>2</sup> + <i>QN</i>)</td><td><b><i>O</i>(<i>k</i> + <i>m</i><sup>2</sup>)</b> (w/ ANN)</td></tr>
      <tr class="highlight"><td><b>DualPruned-TabICLv2</b> (Ours)</td><td><b><i>O</i>(<i>N</i><sup>2</sup> + <i>Nm</i>'<sup>2</sup>)</b></td><td><b><i>O</i>(<i>QN</i> + <i>Qm</i>'<sup>2</sup>)</b></td><td><i>O</i>(<i>N</i> + <i>m</i>'<sup>2</sup>)</td></tr>
      <tr><td><b>TabICL-PLR Dual-Stream</b> (Ours)</td><td><i>O</i>(<i>K</i>(<i>N</i><sup>2</sup>+<i>Nm</i><sup>2</sup>)+<i>ENm</i>)</td><td><i>O</i>(<i>QN</i> + <i>Qm</i><sup>2</sup> + <i>Qm</i>)</td><td><i>O</i>(<i>N</i> + <i>m</i><sup>2</sup>)</td></tr>
      <tr><td><b>SwiftTabICL Cascade</b> (Ours)</td><td><i>O</i>(<i>N</i><sup>2</sup> + <i>Nm</i>'<sup>2</sup> + <i>Nm</i>')</td><td><b><i>O</i>(<i>Qm</i>' + &rho;<i>Q</i>(<i>k</i> + <i>m</i>'<sup>2</sup>))</b></td><td><b><i>O</i>(<i>m</i>' + &rho;(<i>k</i> + <i>m</i>'<sup>2</sup>))</b></td></tr>
    </tbody>
  </table>
</div>
<div class="two-col">

<h2>5. Complexity Analysis</h2>
<p>Table&nbsp;2 contrasts exact asymptotic complexity. While Localized TabICLv2 cuts cache memory ~24&times;, its <i>O</i>(<i>Qk</i><sup>2</sup>) Stage-3 self-attention dominates single-query serving until <i>N</i> &gg; <i>k</i><sup>2</sup>. DualPruned-TabICLv2 cuts the <i>O</i>(<i>nm</i><sup>2</sup>) column term quadratically in both <span class="tt">fit()</span> and <span class="tt">predict()</span>, AdaTabICL KV-Slice reduces Stage-3 attention to <i>O</i>(<i>Qk</i>), and SwiftTabICL gates the slow path by &rho; &ll; 1.</p>

<h2>6. Experiments</h2>

<h3>6.1 Experimental Setup</h3>
<p>All experiments run on frozen <span class="tt">tabicl==2.2.1</span> (<span class="tt">tabicl-classifier-v2-20260212.ckpt</span>, <i>n</i><sub>estimators</sub>=2, FP32) on an Apple M2 Pro (16&nbsp;GB unified memory, CPU). Our 6-dataset multi-regime suite stresses distinct bottlenecks: <span class="tt">real_digits_10c</span> (UCI Digits, 10c, 64f, 1347/450); <span class="tt">noisy_subspace</span> (nonlinear + XOR on 6f + 34 correlated distractors, 2500/500); <span class="tt">imbalanced_fraud</span> (3% positive multimodal fraud, 24f, 3000/600); <span class="tt">clustered_redundant</span> (Zipf-clustered near-duplicates, 18f, 2500/500); <span class="tt">mixed_difficulty</span> (75% linear + 25% XOR, 20f, 2500/500); and <span class="tt">multiclass_longtail</span> (6c, 42%&rarr;4% imbalance, 25f, 2500/500). Baselines include TabICLv2 Full, Localized TabICLv2, CatBoost (600 trees), XGBoost (500 trees), LightGBM (500 trees), and scaled MLP (256-128), all with default hyperparameters.</p>

<h3>6.2 Main Results: Master Pareto Leaderboard</h3>
<p>Table&nbsp;3 and Figure&nbsp;1 show the unified 6-dataset results. <b>DualPruned-TabICLv2</b> strictly Pareto-dominates <b>TabICLv2 Full</b> across all five axes: +0.0042 mean ROC-AUC (0.9430 vs. 0.9388), &minus;0.0074 Log-Loss (0.2178 vs. 0.2252), +0.0056 Macro-F1 (0.8808 vs. 0.8752), <b>1.28&times; faster</b> <span class="tt">fit()</span> (1.47 vs. 1.88&nbsp;s, including ~100&nbsp;ms pruning), and <b>1.41&times; faster</b> batch <span class="tt">predict()</span> (238 vs. 336&nbsp;ms). On <span class="tt">noisy_subspace</span>, pruning 40&rarr;6 columns cuts TF<sub>row</sub> compute 44&times; while lifting ROC-AUC by <b>+0.0277</b> (0.9034&rarr;0.9311) and Macro-F1 by <b>+0.0403</b>. On <span class="tt">imbalanced_fraud</span> (24&rarr;14 columns), AUC rises by <b>+0.0118</b> (0.9556&rarr;0.9674). <b>TabICL-PLR (Dual-Stream)</b> ranks #2 overall (0.9394 AUC, 0.2243 Log-Loss), also beating TabICLv2 Full.</p>

<h3>6.3 Single-Query Latency &amp; Mechanistic Findings</h3>
<p><b>Single-Query Serving (<i>N</i>=5000).</b> Figure&nbsp;2 shows Localized TabICLv2&rsquo;s <i>O</i>(<i>k</i><sup>2</sup>) representation slicing (31.5&ndash;58.8&nbsp;ms P50) is slower than Full KV-Cache (21.5&nbsp;ms). <b>AdaTabICL KV-Slice</b> (<i>O</i>(<i>k</i>)) runs in <b>14.9&ndash;16.1&nbsp;ms P50</b>&mdash;<b>3.64&times; faster</b> than Localized TabICLv2 and <b>1.34&times; faster</b> than Full KV-Cache. Combining pruning + CatBoost routing (<span class="tt">SwiftTabICL-KVSlice</span>) cuts end-to-end single-query latency on <i>d</i>=40 from 28.7&nbsp;ms to <b>15.7&nbsp;ms (1.83&times; faster)</b>.</p>

<p><b>Prior-Magnitude Mismatch &amp; Dynamic-<i>k</i>.</b> Figure&nbsp;3 verifies Proposition&nbsp;1 on <span class="tt">imbalanced_fraud</span> (3% positive). Prior-preserving <span class="tt">attn_diagonal</span> in <span class="tt">kv_slice</span> (<i>k</i>=128) hits <b>0.9497 AUC</b> (<b>99.4%</b> of Full TabICLv2 using 4.3% of rows, +0.0443 over static cosine), while forced class-balancing collapses to 0.219 AUC. In <span class="tt">repr_slice</span>, <span class="tt">dyn_repr_attn+bal</span> (32&rarr;128) reaches <b>0.9292 AUC (+0.0198)</b>, <b>0.0792 Log-Loss (&minus;0.0356)</b>, and <b>0.8611 F1 (+0.0343)</b> at <b>1.62&times; speedup</b> over fixed <span class="tt">repr_static(128)</span>.</p>

</div>
<div class="span-all">
  <div class="tbl-caption"><b>Table 3.</b> Unified 6-dataset SOTA leaderboard (Apple M2 Pro CPU, default hyperparameters). <b>DualPruned-TabICLv2</b> strictly Pareto-dominates TabICLv2 Full across ROC-AUC, Log-Loss, Macro-F1, <span class="tt">fit()</span>, and <span class="tt">predict()</span> simultaneously. (&dagger;Mean per-dataset speedup vs. matched TabICLv2 Full run.)</div>
  <table class="booktabs">
    <thead>
      <tr><th>Model</th><th class="num">Mean AUC</th><th class="num">Mean LL</th><th class="num">Mean F1</th><th class="num">Mean <span class="tt">fit()</span></th><th class="num">Mean <span class="tt">predict()</span></th><th class="ctr">Speedup</th></tr>
    </thead>
    <tbody>
      <tr class="highlight"><td><b>DualPruned-TabICLv2 (Ours)</b></td><td class="num"><b>0.9430</b></td><td class="num"><b>0.2178</b></td><td class="num"><b>0.8808</b></td><td class="num"><b>1.47&nbsp;s</b></td><td class="num">238&nbsp;ms</td><td class="ctr"><b>1.41&times;</b></td></tr>
      <tr><td><b>TabICL-PLR Dual-Stream (Ours)</b></td><td class="num">0.9394</td><td class="num">0.2243</td><td class="num">0.8719</td><td class="num">25.0&nbsp;s</td><td class="num">340&nbsp;ms</td><td class="ctr">0.99&times;</td></tr>
      <tr><td>TabICLv2 Full (KV-Cache, SOTA TFM)</td><td class="num">0.9388</td><td class="num">0.2252</td><td class="num">0.8752</td><td class="num">1.88&nbsp;s</td><td class="num">336&nbsp;ms</td><td class="ctr">1.00&times;</td></tr>
      <tr><td><b>SwiftTabICL (CB&rarr;PrunedKV, Ours)</b></td><td class="num">0.9250</td><td class="num">0.2345</td><td class="num">0.8720</td><td class="num">4.48&nbsp;s</td><td class="num"><b>213&nbsp;ms</b></td><td class="ctr"><b>2.50&times;&dagger;</b></td></tr>
      <tr><td><b>AdaTabICL Repr (<span class="tt">attn_diag</span>, <i>k</i>=128)</b></td><td class="num">0.9222</td><td class="num">0.2749</td><td class="num">0.8402</td><td class="num">4.00&nbsp;s</td><td class="num">9.1&nbsp;s</td><td class="ctr">0.04&times;</td></tr>
      <tr><td>CatBoost (default, 600 trees)</td><td class="num">0.9204</td><td class="num">0.3014</td><td class="num">0.8025</td><td class="num">1.06&nbsp;s</td><td class="num">0.7&nbsp;ms</td><td class="ctr">&mdash;</td></tr>
      <tr><td>Localized TabICLv2 (<i>k</i>=128, Baseline)</td><td class="num">0.9201</td><td class="num">0.2764</td><td class="num">0.8483</td><td class="num">1.50&nbsp;s</td><td class="num">9.0&nbsp;s</td><td class="ctr">0.04&times;</td></tr>
      <tr><td>XGBoost (default, 500 trees)</td><td class="num">0.9170</td><td class="num">0.3324</td><td class="num">0.7863</td><td class="num">1.45&nbsp;s</td><td class="num">1.6&nbsp;ms</td><td class="ctr">&mdash;</td></tr>
      <tr><td><b>AdaTabICL KV-Slice (<span class="tt">attn_diag</span>, <i>k</i>=128)</b></td><td class="num">0.9138</td><td class="num">0.3845</td><td class="num">0.7978</td><td class="num">4.00&nbsp;s</td><td class="num">890&nbsp;ms</td><td class="ctr">1.34&times; (<i>Q</i>=1)</td></tr>
      <tr><td>LightGBM (default, 500 trees)</td><td class="num">0.9077</td><td class="num">0.4395</td><td class="num">0.7786</td><td class="num">5.66&nbsp;s</td><td class="num">7.2&nbsp;ms</td><td class="ctr">&mdash;</td></tr>
      <tr><td>MLP (scaled, 256-128)</td><td class="num">0.8892</td><td class="num">0.3310</td><td class="num">0.7611</td><td class="num">0.18&nbsp;s</td><td class="num">0.4&nbsp;ms</td><td class="ctr">&mdash;</td></tr>
    </tbody>
  </table>
</div>

<div class="span-all fig-wrap">
  <img src="{(FIG_DIR / 'fig1_pareto_front.png').as_uri()}" alt="Pareto Front">
  <div class="fig-caption"><b>Figure 1.</b> (a) Accuracy&ndash;latency Pareto front across 6 datasets: <span class="tt">DualPruned-TabICLv2</span> lies strictly inside the dominance quadrant over <span class="tt">TabICLv2 Full</span>. (b) Per-dataset ROC-AUC comparing <span class="tt">TabICLv2 Full</span>, <span class="tt">DualPruned-TabICLv2</span>, and <span class="tt">CatBoost</span>.</div>
</div>

<div class="span-all fig-wrap">
  <img src="{(FIG_DIR / 'fig2_single_query_latency.png').as_uri()}" alt="Single Query Latency">
  <div class="fig-caption"><b>Figure 2.</b> (a) Stage-3 single-query latency (<i>N</i>=5000, <i>E</i>=2): <span class="tt">AdaTabICL KV-Slice</span> (<i>O</i>(<i>k</i>)) is 3.6&times; faster than Localized TabICLv2 (<i>O</i>(<i>k</i><sup>2</sup>)) and 1.34&times; faster than Full KV-Cache. (b) End-to-end single-query latency (<i>N</i>=5000, <i>d</i>=40).</div>
</div>

<div class="span-all fig-wrap">
  <img src="{(FIG_DIR / 'fig3_imbalanced_mechanistic.png').as_uri()}" alt="Mechanistic Contrast">
  <div class="fig-caption"><b>Figure 3.</b> Empirical verification of Proposition&nbsp;1 on <span class="tt">imbalanced_fraud</span> (3% positive): forced class-balancing helps <span class="tt">repr_slice</span> yet causes prior-magnitude inversion in frozen global <span class="tt">kv_slice</span>, whereas prior-preserving <span class="tt">attn_diagonal</span> achieves 99.4% of Full AUC using 4.3% of rows.</div>
</div>
<div class="two-col">

<h3>6.4 Ablation Studies &amp; Zero-Shot Meta-Training</h3>
<p><b>Column Pruning Ablation.</b> Table&nbsp;4 contrasts three pruning strategies across the 6 datasets. Native unsupervised TF<sub>row</sub> CLS-attention improves <span class="tt">mixed_difficulty</span> (+0.0018 AUC) and <span class="tt">imbalanced_fraud</span> (+0.0020 AUC), but collapses on correlated noise blocks in <span class="tt">noisy_subspace</span> (0.9034&rarr;0.6279) due to attention-sink capture (Xiao et al., 2024). Shadow Boruta (Kursa &amp; Rudnicki, 2010; XGB+PLE) avoids the sink but misses one symmetric XOR column on <span class="tt">noisy_subspace</span> (0.8367). Our Dual-Saliency pruner resolves both failure modes (0.9430 AUC).</p>

<div class="tbl-wrap">
  <div class="tbl-caption"><b>Table 4.</b> Column pruning ablation across 6 datasets (kept cols <i>m</i>' out of mean 31.8).</div>
  <table class="booktabs">
    <thead>
      <tr><th>Pruning Variant</th><th class="num">AUC</th><th class="num">LL</th><th class="num">F1</th><th class="num"><i>m</i>'</th><th class="num">Pred</th></tr>
    </thead>
    <tbody>
      <tr><td>None (TabICLv2 Full)</td><td class="num">0.9388</td><td class="num">0.2252</td><td class="num">0.8752</td><td class="num">31.8</td><td class="num">336&nbsp;ms</td></tr>
      <tr><td>Native TF<sub>row</sub> CLS-Attn</td><td class="num">0.8937</td><td class="num">0.2697</td><td class="num">0.8016</td><td class="num">25.7</td><td class="num">260&nbsp;ms</td></tr>
      <tr><td>Shadow Boruta (XGB+PLE)</td><td class="num">0.9254</td><td class="num">0.2456</td><td class="num">0.8631</td><td class="num">20.8</td><td class="num">243&nbsp;ms</td></tr>
      <tr class="highlight"><td><b>Dual-Saliency (Ours)</b></td><td class="num"><b>0.9430</b></td><td class="num"><b>0.2178</b></td><td class="num"><b>0.8808</b></td><td class="num"><b>17.2</b></td><td class="num"><b>238&nbsp;ms</b></td></tr>
    </tbody>
  </table>
</div>

<p><b>Metric Capacity Ablation.</b> On <span class="tt">noisy_subspace</span> (<i>N</i>=1200, <i>k</i>=64), a 131K-param asymmetric MLP adapter overfits calibration rows, whereas our 512-param diagonal gate across all 12 layers gains +0.0361 AUC in <span class="tt">kv_slice</span> and +0.0042 in <span class="tt">repr_slice</span>.</p>

<p><b>Universal Zero-Shot TabICL-PLR Meta-Training PoC.</b> Running 150 CPU steps (73&nbsp;s) of universal zero-init TabICL-PLR (+147K params) on fresh synthetic SCM tables from <span class="tt">tabicl.prior</span> (<i>N</i>&le;256, <i>m</i>&le;36, <i>C</i>&le;10) beat frozen TabICLv2 Full across <b>15/15 consecutive out-of-sample windows</b> (Figure&nbsp;4), cutting mean CE from <b>1.0119 to 0.9587 (&minus;0.0533, &minus;5.3% relative)</b>. Evaluating this short <i>N</i>&le;256 checkpoint zero-shot on <i>N</i>=2500 tables gave 0.9315 vs. 0.9388 AUC due to the 10&times; sequence-length shift, motivating multi-scale GPU meta-pretraining (<i>N</i> &isin; [256, 2048]).</p>

</div>
<div class="span-all fig-wrap">
  <img src="{(FIG_DIR / 'fig4_meta_plr_curve.png').as_uri()}" alt="Meta PLR Curve">
  <div class="fig-caption"><b>Figure 4.</b> 150-step (73&nbsp;s CPU) meta-training PoC of universal zero-init <span class="tt">TabICL-PLR</span> (+147K params) on fresh synthetic SCM tables from <span class="tt">tabicl.prior</span>: consistent out-of-sample CE reduction in 15/15 windows (mean &Delta;CE = &minus;0.0533).</div>
</div>
<div class="two-col">

<h2>7. Limitations &amp; Conclusion</h2>
<p><b>Limitations &amp; Future Work.</b> Current benchmarks span one real UCI dataset and five controlled multi-regime stress tests on CPU (<i>n</i><sub>estimators</sub>=2). Scaling evaluation to full TabArena/OpenML (<i>N</i>=10k&ndash;500k) on NVIDIA GPUs, running 3k&ndash;10k multi-scale GPU meta-training steps for universal zero-shot TabICL-PLR, and adding Bayes log-prior logit correction &ell;'<sub><i>c</i></sub> = &ell;<sub><i>c</i></sub> + log(&pi;<sub><i>c</i></sub>/&pi;&#771;<sub><i>q,c</i></sub>) to imbalanced <span class="tt">kv_slice</span> are immediate priorities.</p>
<p><b>Conclusion.</b> Auditing TabICLv2 exposes bottlenecks along <i>both</i> table axes: a 4.6%-capacity TF<sub>col</sub>&rarr;TF<sub>row</sub> bottleneck (<i>O</i>(<i>nm</i><sup>2</sup>)) and <i>O</i>(<i>Qk</i><sup>2</sup>) localization overhead on rows. <b>DualPruned-TabICLv2</b> resolves the column axis to strictly Pareto-dominate TabICLv2 Full across all five accuracy and latency metrics. <b>AdaTabICL</b> resolves the row axis via a 512-param attention-distilled metric, <i>O</i>(<i>Qk</i>) Localized KV-Slicing (3.64&times; faster than Localized TabICLv2), and Dynamic-<i>k</i> cascades while establishing the prior-magnitude law of frozen KV caches. Finally, <b>TabICL-PLR</b> shows that zero-initialized periodic and piecewise-linear geometry pushes accuracy beyond TabICLv2 Full in both dual-stream and synthetic meta-training regimes.</p>

<h2>References</h2>
<div class="refs">
  <p>Carbonell, J. and Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. In <i>Proc. ACM SIGIR</i>, pp. 335&ndash;336.</p>
  <p>Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In <i>Proc. ACM SIGKDD</i>, pp. 785&ndash;794.</p>
  <p>Geurts, P., Ernst, D., and Wehenkel, L. (2006). Extremely randomized trees. <i>Machine Learning</i>, 63(1):3&ndash;42.</p>
  <p>Gorishniy, Y., Rubachev, I., and Babenko, A. (2022). On embeddings for numerical features in tabular deep learning. In <i>NeurIPS</i>, vol. 35.</p>
  <p>Guta, B. B. (2026). Localized TabICLv2: Scaling tabular in-context learning through <i>k</i>-NN. In <i>ICML Workshop on FMSD</i>, arXiv:2608.16429.</p>
  <p>Hollmann, N., M&uuml;ller, S., Purucker, L., et al. (2025). Accurate predictions on small data with a tabular foundation model. <i>Nature</i>, 637:319&ndash;326.</p>
  <p>Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. In <i>NeurIPS</i>, vol. 30.</p>
  <p>Kursa, M. B. and Rudnicki, W. R. (2010). Feature selection with the Boruta package. <i>Journal of Statistical Software</i>, 36(11):1&ndash;13.</p>
  <p>Nakanishi, K. M. (2025). Scalable-softmax is superior for attention. <i>arXiv:2501.19399</i>.</p>
  <p>Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., and Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. In <i>NeurIPS</i>, vol. 31.</p>
  <p>Qu, J., Holzm&uuml;ller, D., Varoquaux, G., and Le Morvan, M. (2025). TabICL: A tabular foundation model for in-context learning on large data. In <i>ICML</i>.</p>
  <p>Qu, J., Holzm&uuml;ller, D., Varoquaux, G., and Le Morvan, M. (2026). TabICLv2: A better, faster, scalable, and open tabular foundation model. In <i>ICML</i>, vol. 306, pp. 102477&ndash;102555.</p>
  <p>Touvron, H., Cord, M., Sablayrolles, A., Synnaeve, G., and J&eacute;gou, H. (2021). Going deeper with Image Transformers. In <i>Proc. IEEE/CVF ICCV</i>, pp. 32&ndash;42.</p>
  <p>Wang, R., Shivanna, R., Cheng, D., et al. (2021). DCN V2: Improved Deep &amp; Cross Network. In <i>Proc. WWW</i>, pp. 1785&ndash;1797.</p>
  <p>Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. (2024). Efficient streaming language models with attention sinks. In <i>ICLR</i>.</p>
  <p>Zhang, Z., Sheng, Y., Zhou, T., et al. (2023). H2O: Heavy-Hitter Oracle for efficient generative inference of LLMs. In <i>NeurIPS</i>.</p>
</div>

</div>

<div class="appendix-header">
  <h2>Appendix A: Full Per-Dataset Results &amp; Hyperparameters</h2>
  <div class="tbl-caption"><b>Table 5.</b> Per-dataset comparison of <b>TabICLv2 Full</b>, <b>DualPruned-TabICLv2</b>, and <b>TabICL-PLR (Dual-Stream)</b> across all 6 benchmarks.</div>
  <table class="booktabs">
    <thead>
      <tr>
        <th>Dataset</th><th class="ctr"><i>m</i>'/<i>m</i></th>
        <th class="num">Full AUC</th><th class="num">Full LL</th>
        <th class="num">DualPruned AUC</th><th class="num">DualPruned LL</th><th class="ctr">Speedup</th>
        <th class="num">PLR AUC</th><th class="num">PLR LL</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><span class="tt">noisy_subspace</span></td><td class="ctr">6/40</td><td class="num">0.9034</td><td class="num">0.3906</td><td class="num"><b>0.9311</b></td><td class="num"><b>0.3287</b></td><td class="ctr"><b>1.58&times;</b></td><td class="num">0.9026</td><td class="num">0.3907</td></tr>
      <tr><td><span class="tt">imbalanced_fraud</span></td><td class="ctr">14/24</td><td class="num">0.9556</td><td class="num">0.0527</td><td class="num"><b>0.9674</b></td><td class="num"><b>0.0487</b></td><td class="ctr"><b>1.09&times;</b></td><td class="num">0.9599</td><td class="num">0.0488</td></tr>
      <tr><td><span class="tt">multiclass_longtail</span></td><td class="ctr">17/25</td><td class="num">0.9928</td><td class="num">0.1759</td><td class="num"><b>0.9946</b></td><td class="num"><b>0.1669</b></td><td class="ctr"><b>1.10&times;</b></td><td class="num">0.9926</td><td class="num">0.1751</td></tr>
      <tr><td><span class="tt">real_digits_10c</span></td><td class="ctr">46/64</td><td class="num"><b>0.9999</b></td><td class="num"><b>0.0261</b></td><td class="num"><b>0.9999</b></td><td class="num">0.0313</td><td class="ctr"><b>1.23&times;</b></td><td class="num"><b>0.9999</b></td><td class="num">0.0288</td></tr>
      <tr><td><span class="tt">mixed_difficulty</span></td><td class="ctr">6/20</td><td class="num"><b>0.9765</b></td><td class="num">0.1827</td><td class="num">0.9677</td><td class="num">0.2004</td><td class="ctr"><b>1.27&times;</b></td><td class="num"><b>0.9765</b></td><td class="num"><b>0.1808</b></td></tr>
      <tr><td><span class="tt">clustered_redundant</span></td><td class="ctr">14/18</td><td class="num">0.8044</td><td class="num">0.5231</td><td class="num">0.7974</td><td class="num">0.5307</td><td class="ctr"><b>2.17&times;</b></td><td class="num"><b>0.8048</b></td><td class="num"><b>0.5215</b></td></tr>
      <tr class="midrule highlight"><td><b>Mean (6 Datasets)</b></td><td class="ctr"><b>17.2/31.8</b></td><td class="num">0.9388</td><td class="num">0.2252</td><td class="num"><b>0.9430</b></td><td class="num"><b>0.2178</b></td><td class="ctr"><b>1.41&times;</b></td><td class="num">0.9394</td><td class="num">0.2243</td></tr>
    </tbody>
  </table>
  <p style="margin-top:6pt;font-size:8.4pt;"><b>Hyperparameters.</b> <i>Backbone:</i> <span class="tt">tabicl==2.2.1</span>, <i>n</i><sub>estimators</sub>=2, temperature 0.9, FP32. <i>DualPruned:</i> <i>B</i>=12 knots on [0.02, 0.98], 8 log-spaced Fourier freqs on [0.2, 4.0], ExtraTrees (120 trees, depth 10, min_leaf 4), weights (0.35, 0.65), &kappa;=3.5. <i>AdaTabICL:</i> |<i>Q</i><sub>cal</sub>|&le;320, 512-dim diagonal gate (AdamW lr=0.05, wd=0.05, 120 steps), Dynamic-<i>k</i> &tau;<sub><i>H</i></sub>=0.35. <i>TabICL-PLR Dual-Stream:</i> 5-fold StratifiedKFold OOF, <span class="tt">StandalonePLRCrossNet</span> (<i>B</i>=16, <i>F</i>=24, <i>d</i><sub>feat</sub>=16, <i>d</i><sub>hidden</sub>=256, 2 CrossInteractionBlocks, dropout 0.25, AdamW lr=2.5&times;10<sup>&minus;3</sup>, patience 18), <span class="tt">ContextAdaptiveFusionGate</span> (120 steps, strict TabICLv2 Full fallback).</p>
</div>
</body>
</html>
"""

html_path = PAPER_DIR / "main.html"
pdf_path = PAPER_DIR / "TabICLv2_Efficiency_Paper.pdf"
html_path.write_text(HTML_CONTENT, encoding="utf-8")
weasyprint.HTML(filename=str(html_path), base_url=str(PAPER_DIR)).write_pdf(str(pdf_path))
print(f"Compiled PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
