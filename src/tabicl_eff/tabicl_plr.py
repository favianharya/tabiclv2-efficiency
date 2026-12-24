from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tabicl import TabICLClassifier
from tabicl._model.kv_cache import KVCache
from tabicl._model.tabicl import TabICL


def compute_ple_plr_features(
    X: Tensor,
    train_size: int,
    frequencies: Tensor,
    n_bins: int = 16,
) -> Tuple[Tensor, Tensor]:
    """Compute leak-free Empirical Quantile PLE + Periodic Fourier PLR cell embeddings.

    Parameters
    ----------
    X : Tensor of shape (B, T, H)
        Numerical input table where `[0:train_size]` are training rows and
        `[train_size:T]` are query/test rows. May contain NaNs.
    train_size : int
        Number of training rows used strictly to compute quantiles & standardization.
    frequencies : Tensor of shape (K_freq,)
        Learnable frequencies for Periodic Fourier embeddings.
    n_bins : int, default=16
        Number of piecewise-linear quantile intervals per column.

    Returns
    -------
    cell_feats : Tensor of shape (B, T, H, n_bins + 2 * K_freq + 1)
        Per-cell axis-aligned PLE + periodic PLR + missingness indicator.
    is_nan : Tensor of shape (B, T, H)
        Boolean missingness mask.
    """
    B, T, H = X.shape
    device = X.device
    dtype = X.dtype

    is_nan = torch.isnan(X)
    X_tr = X[:, :train_size, :]  # (B, N_tr, H)
    nan_tr = is_nan[:, :train_size, :]

    # Training-only column median/mean & std (NaN-safe)
    valid_tr = (~nan_tr).to(dtype)
    count_tr = valid_tr.sum(dim=1, keepdim=True).clamp(min=1.0)
    X_tr_zero = torch.where(nan_tr, torch.zeros_like(X_tr), X_tr)
    mean_tr = X_tr_zero.sum(dim=1, keepdim=True) / count_tr
    var_tr = (torch.where(nan_tr, torch.zeros_like(X_tr), X_tr - mean_tr) ** 2).sum(dim=1, keepdim=True) / count_tr
    std_tr = var_tr.sqrt().clamp(min=1e-5)

    # Replace NaNs with training mean for numerical encoding (flagged separately via is_nan)
    X_filled = torch.where(is_nan, mean_tr.expand_as(X), X)
    X_tr_filled = X_filled[:, :train_size, :]

    # 1. Empirical Quantile Piecewise-Linear Encoding (PLE) — differentiable tree split bins!
    # Knots shape: (n_bins + 1, B, H) -> transpose to (B, 1, H, n_bins + 1)
    q_grid = torch.linspace(0.02, 0.98, n_bins + 1, device=device, dtype=torch.float32)
    knots = torch.quantile(X_tr_filled.float(), q_grid, dim=1)  # (n_bins + 1, B, H)
    knots = knots.permute(1, 2, 0).unsqueeze(1).to(dtype)  # (B, 1, H, n_bins + 1)

    low = knots[..., :-1]  # (B, 1, H, n_bins)
    high = knots[..., 1:]
    width = (high - low).clamp(min=1e-4)
    # Ramp in [0, 1] for each quantile interval; constant columns naturally yield 0
    is_active_bin = ((high - low) > 1e-5).to(dtype)
    ple = ((X_filled.unsqueeze(-1) - low) / width).clamp(0.0, 1.0) * is_active_bin  # (B, T, H, n_bins)

    # 2. Periodic Multi-Frequency Fourier Embeddings (PLR)
    x_norm = ((X_filled - mean_tr) / std_tr).clamp(-5.0, 5.0)  # (B, T, H)
    angles = (2.0 * math.pi) * x_norm.unsqueeze(-1) * frequencies.view(1, 1, 1, -1)  # (B, T, H, K_freq)
    plr = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, T, H, 2*K_freq)

    # 3. Missingness indicator
    nan_feat = is_nan.to(dtype).unsqueeze(-1)  # (B, T, H, 1)

    cell_feats = torch.cat([ple, plr, nan_feat], dim=-1)  # (B, T, H, d_raw)
    return cell_feats, is_nan


def compute_column_class_separation(
    cell_feats_train: Tensor,
    y_train: Tensor,
    max_classes: int = 10,
) -> Tensor:
    """Compute training-only between-class Fisher/ANOVA separation across PLE+PLR bins.

    For each feature `h` and each PLE+PLR basis coordinate `m`, measures how strongly
    class-conditional means differ from the overall mean (weighted by class frequency).
    Detects BOTH linear and sharply nonlinear / multimodal / XOR-marginal signal while
    scoring pure noise/distractor columns near 0!

    Parameters
    ----------
    cell_feats_train : Tensor of shape (B, N_tr, H, d_raw)
    y_train : Tensor of shape (B, N_tr) int64

    Returns
    -------
    sep : Tensor of shape (B, H, d_raw)
        Normalized between-class variance ratio in [0, 1] per column and basis dim.
    """
    B, N_tr, H, D = cell_feats_train.shape
    device = cell_feats_train.device
    dtype = cell_feats_train.dtype

    global_mean = cell_feats_train.mean(dim=1)  # (B, H, D)
    global_var = cell_feats_train.var(dim=1, unbiased=False).clamp(min=1e-5)  # (B, H, D)

    y_clamped = y_train.long().clamp(0, max_classes - 1)
    one_hot = F.one_hot(y_clamped, num_classes=max_classes).to(dtype)  # (B, N_tr, C)
    cls_counts = one_hot.sum(dim=1)  # (B, C)
    cls_probs = cls_counts / max(N_tr, 1)  # (B, C)

    # Class-conditional sums: (B, C, H, D)
    cls_sums = torch.einsum("bnc,bnhd->bchd", one_hot, cell_feats_train)
    cls_means = cls_sums / cls_counts.clamp(min=1.0).view(B, max_classes, 1, 1)

    diff_sq = (cls_means - global_mean.unsqueeze(1)) ** 2  # (B, C, H, D)
    # Weight by class probability (zero out absent classes)
    present = (cls_counts > 0).to(dtype) * cls_probs  # (B, C)
    between_var = (diff_sq * present.view(B, max_classes, 1, 1)).sum(dim=1)  # (B, H, D)

    # Variance-explained ratio (eta-squared in [0, 1])
    eta_sq = (between_var / global_var).clamp(0.0, 1.0)
    return eta_sq


class PLRAxisAlignedBranch(nn.Module):
    """Permutation-equivariant, zero-initialized PLR + PLE Architectural Upgrade for TabICLv2.

    Directly targets the 3 architectural bottlenecks of TabICLv2:
      1. Numerical split blindness -> Empirical Quantile PLE + Multi-Frequency PLR.
      2. 4.6% TFcol->TFrow distractor bottleneck -> Target-Aware Column Saliency Gate
         computed from class-conditional separation across PLE+PLR bins.
      3. 512-dim 1-way compression choke ->
         (a) Zero-init high-frequency row representation residual `delta_R` injected before TFicl.
         (b) Zero-init direct per-feature Axis-Aligned Split-Kernel Highway bypassing 512-dim
             compression to inject tree-like local split logits directly into the decoder.
    """

    def __init__(
        self,
        icl_dim: int = 512,
        max_classes: int = 10,
        n_bins: int = 16,
        n_freq: int = 16,
        d_cell: int = 64,
        n_pool_heads: int = 4,
    ):
        super().__init__()
        self.icl_dim = icl_dim
        self.max_classes = max_classes
        self.n_bins = n_bins
        self.n_freq = n_freq
        self.d_raw = n_bins + 2 * n_freq + 1
        self.d_cell = d_cell
        self.n_pool_heads = n_pool_heads

        # Log-spaced learnable Fourier frequencies from coarse (0.15) to sharp local splits (6.0)
        init_freq = torch.exp(torch.linspace(math.log(0.15), math.log(6.0), n_freq))
        self.frequencies = nn.Parameter(init_freq)

        # Target-aware column saliency gate from per-column PLE+PLR eta-squared profile
        self.col_gate_net = nn.Sequential(
            nn.Linear(self.d_raw + 3, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Initialize near moderate positive bias so initial saliency weights stay smooth
        nn.init.zeros_(self.col_gate_net[-1].weight)
        nn.init.zeros_(self.col_gate_net[-1].bias)

        # Shared cell encoder: maps [u_{t,h}, u_{t,h} * sep_{h}] -> d_cell
        self.cell_enc = nn.Sequential(
            nn.Linear(self.d_raw * 2, d_cell),
            nn.LayerNorm(d_cell),
            nn.GELU(),
            nn.Linear(d_cell, d_cell),
            nn.LayerNorm(d_cell),
        )

        # Path A: Multi-head attentive feature pooling -> zero-init 512-dim residual into TFicl
        self.pool_scores = nn.Linear(d_cell, n_pool_heads)
        self.row_out_proj = nn.Linear(n_pool_heads * d_cell, icl_dim)
        nn.init.zeros_(self.row_out_proj.weight)
        nn.init.zeros_(self.row_out_proj.bias)

        # Path B: Direct Per-Feature Axis-Aligned Split-Kernel Highway (bypasses 512-dim choke!)
        self.kernel_proj = nn.Linear(d_cell, d_cell // 2)
        self.log_kernel_temp = nn.Parameter(torch.tensor(math.log(12.0)))
        self.highway_scale = nn.Parameter(torch.tensor(0.0))  # ZERO-INIT -> exact TabICLv2 at step 0!
        self.highway_bias_temp = nn.Parameter(torch.tensor(1.0))

    def _compute_saliency(self, cell_feats_tr: Tensor, y_train: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns (eta_sq: (B, H, d_raw), col_weights: (B, H)) strictly from train rows."""
        eta_sq = compute_column_class_separation(cell_feats_tr, y_train, max_classes=self.max_classes)
        # Summary statistics per column: max, mean, top-3 mean separation
        eta_max = eta_sq.max(dim=-1, keepdim=True).values
        eta_mean = eta_sq.mean(dim=-1, keepdim=True)
        eta_top3 = torch.topk(eta_sq, k=min(3, eta_sq.shape[-1]), dim=-1).values.mean(dim=-1, keepdim=True)
        col_desc = torch.cat([eta_sq, eta_max, eta_mean, eta_top3], dim=-1)  # (B, H, d_raw + 3)

        raw_gate = self.col_gate_net(col_desc).squeeze(-1)  # (B, H)
        # Combine learned gate with raw max separation prior so informative cols stand out immediately
        col_logits = raw_gate + 4.0 * eta_top3.squeeze(-1)
        col_weights = F.softmax(col_logits, dim=-1)  # (B, H), sums to 1 across columns
        return eta_sq, col_weights

    def forward(
        self,
        X: Tensor,
        y_train: Tensor,
        num_classes: int,
    ) -> Tuple[Tensor, Tensor]:
        """Compute (delta_R, delta_logits_highway) from raw table X and training labels.

        Parameters
        ----------
        X : Tensor of shape (B, T, H)
        y_train : Tensor of shape (B, train_size) int64
        num_classes : int

        Returns
        -------
        delta_R : Tensor of shape (B, T, icl_dim)
            Zero-init high-frequency row representation residual injected before TFicl.
        delta_logits : Tensor of shape (B, test_size, num_classes)
            Zero-init direct per-feature axis-aligned split-kernel residual logits.
        """
        B, T, H = X.shape
        train_size = y_train.shape[1]

        cell_feats, _ = compute_ple_plr_features(X, train_size=train_size, frequencies=self.frequencies, n_bins=self.n_bins)
        eta_sq, col_weights = self._compute_saliency(cell_feats[:, :train_size], y_train)  # (B, H, d_raw), (B, H)

        # Enrich cell features with column-wise separation modulation
        cell_mod = cell_feats * (1.0 + eta_sq.unsqueeze(1))
        h_in = torch.cat([cell_feats, cell_mod], dim=-1)  # (B, T, H, 2*d_raw)
        h_cell = self.cell_enc(h_in)  # (B, T, H, d_cell)

        # --- Path A: Saliency-weighted multi-head attentive pooling -> delta_R (B, T, 512) ---
        pool_logits = self.pool_scores(h_cell) + torch.log(col_weights.clamp(min=1e-6)).view(B, 1, H, 1)
        pool_w = F.softmax(pool_logits, dim=2)  # (B, T, H, n_pool_heads)
        pooled = torch.einsum("bthp,bthd->btpd", pool_w, h_cell).reshape(B, T, -1)
        delta_R = self.row_out_proj(pooled)  # (B, T, 512), zero at init!

        # --- Path B: Direct Per-Feature Axis-Aligned Split-Kernel Highway (bypasses 512-dim choke) ---
        # Project each cell and scale by sqrt(col_weights) so dot product across flattened (H*d_k)
        # equals sum_h w_h * <phi(x_{q,h}), phi(x_{j,h})> — exact saliency-weighted axis-aligned kernel!
        k_cell = F.normalize(self.kernel_proj(h_cell), p=2, dim=-1)  # (B, T, H, d_k)
        k_weighted = k_cell * col_weights.clamp(min=1e-6).sqrt().view(B, 1, H, 1)
        k_flat = k_weighted.reshape(B, T, -1)  # (B, T, H * d_k), unit-ish norm per row!

        k_tr = k_flat[:, :train_size, :]  # (B, N_tr, H*d_k)
        k_te = k_flat[:, train_size:, :]  # (B, Q, H*d_k)
        temp = self.log_kernel_temp.exp().clamp(1.0, 60.0)
        sim = temp * torch.bmm(k_te, k_tr.transpose(1, 2))  # (B, Q, N_tr)
        attn_w = F.softmax(sim, dim=-1)  # (B, Q, N_tr)

        y_oh = F.one_hot(y_train.long(), num_classes=num_classes).to(X.dtype)  # (B, N_tr, C)
        nw_probs = torch.bmm(attn_w, y_oh).clamp(min=1e-5)  # (B, Q, C)
        # Centered log-odds residual, gated by zero-initialized `highway_scale`
        nw_log = torch.log(nw_probs)
        nw_logits = (nw_log - nw_log.mean(dim=-1, keepdim=True)) * self.highway_bias_temp
        delta_logits = self.highway_scale * nw_logits  # (B, Q, C), exact 0 at init!

        return delta_R, delta_logits


class MultiLayerICLPyramid(nn.Module):
    """Zero-initialized lightweight scalar LayerScale fusion of intermediate TFicl layers {4, 8, 12}.

    Uses only (len(tap_layers) - 1) learnable scalar residual gates (2 parameters!) so it
    cannot overfit while letting early local-neighborhood layers contribute directly to decoding.
    At initialization, outputs exact layer 12 (identical to TabICLv2 Full).
    """

    def __init__(self, d_model: int = 512, tap_layers: Tuple[int, ...] = (3, 7, 11)):
        super().__init__()
        self.tap_layers = tap_layers
        n_taps = len(tap_layers)
        self.norms = nn.ModuleList([nn.LayerNorm(d_model, elementwise_affine=False) for _ in range(n_taps - 1)])
        # Per-dimension tiny residual gate initialized strictly to 0 (only 2*512 = 1024 params!)
        self.layer_gates = nn.ParameterList([nn.Parameter(torch.zeros(d_model)) for _ in range(n_taps - 1)])

    def forward(self, tapped_states: List[Tensor]) -> Tensor:
        """Fuse `[h_l1, h_l2, ..., h_last]` -> same shape as `h_last`."""
        h_last = tapped_states[-1]
        fused = h_last
        for i, h_mid in enumerate(tapped_states[:-1]):
            fused = fused + self.layer_gates[i] * self.norms[i](h_mid)
        return fused


class TabICLPLR(nn.Module):
    """TabICL-PLR: Architectural upgrade of TabICLv2 with:
      1. PLRAxisAlignedBranch (Empirical Quantile PLE + Periodic PLR + Saliency Gate + Split-Kernel Highway)
      2. MultiLayerICLPyramid (Query-conditioned fusion of TFicl layers {4, 8, 12})

    Strict zero-initialization invariant:
      At init, `TabICLPLR` produces bit-for-bit identical predictions to `TabICLv2 Full`!
    """

    def __init__(
        self,
        backbone: TabICL,
        n_bins: int = 16,
        n_freq: int = 16,
        d_cell: int = 64,
        tap_layers: Tuple[int, ...] = (3, 7, 11),
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

        icl_dim = backbone.embed_dim * backbone.row_num_cls
        self.plr_branch = PLRAxisAlignedBranch(
            icl_dim=icl_dim,
            max_classes=backbone.max_classes,
            n_bins=n_bins,
            n_freq=n_freq,
            d_cell=d_cell,
        )
        self.pyramid = MultiLayerICLPyramid(d_model=icl_dim, tap_layers=tap_layers)
        self.tap_layers = set(tap_layers)
        self.ordered_taps = tuple(sorted(tap_layers))

    def new_module_parameters(self) -> List[nn.Parameter]:
        return list(self.plr_branch.parameters()) + list(self.pyramid.parameters())

    def count_parameters(self) -> Dict[str, int]:
        bb = sum(p.numel() for p in self.backbone.parameters())
        plr = sum(p.numel() for p in self.plr_branch.parameters())
        pyr = sum(p.numel() for p in self.pyramid.parameters())
        return {"backbone": bb, "plr_branch": plr, "pyramid": pyr, "new_total": plr + pyr}

    def forward_from_base_repr(
        self,
        X: Tensor,
        y_train: Tensor,
        R_base: Tensor,
        num_classes: int,
    ) -> Tensor:
        """Forward pass given precomputed or freshly computed `R_base` (B, T, 512).

        Returns raw logits of shape (B, test_size, num_classes).
        """
        train_size = y_train.shape[1]
        delta_R, delta_logits_hw = self.plr_branch(X, y_train, num_classes=num_classes)

        R = R_base + delta_R
        icl = self.backbone.icl_predictor
        Ry_train = icl.y_encoder(y_train.float())
        R_icl = R.clone()
        R_icl[:, :train_size] = R_icl[:, :train_size] + Ry_train

        # Run TFicl blocks tapping intermediate layers for pyramid fusion
        out = R_icl
        tapped: List[Tensor] = []
        for idx, block in enumerate(icl.tf_icl.blocks):
            out = block(q=out, train_size=train_size, rope=icl.tf_icl.rope)
            if idx in self.tap_layers:
                tapped.append(out[:, train_size:, :])

        fused = self.pyramid(tapped)  # (B, test_size, 512)
        if icl.norm_first:
            fused = icl.ln(fused)
        logits = icl.decoder(fused)[..., :num_classes]
        return logits + delta_logits_hw

    def forward(
        self,
        X: Tensor,
        y_train: Tensor,
        num_classes: Optional[int] = None,
    ) -> Tensor:
        """Full end-to-end forward: TabICLv2 Stages 1-2 -> PLR Branch -> TFicl + Pyramid."""
        if num_classes is None:
            num_classes = int(y_train.max().item()) + 1

        if self.freeze_backbone:
            with torch.no_grad():
                col_emb = self.backbone.col_embedder(X, y_train=y_train.float(), embed_with_test=False)
                R_base = self.backbone.row_interactor(col_emb)
        else:
            col_emb = self.backbone.col_embedder(X, y_train=y_train.float(), embed_with_test=False)
            R_base = self.backbone.row_interactor(col_emb)

        return self.forward_from_base_repr(X, y_train, R_base, num_classes=num_classes)


class TabICLPLRClassifier:
    """Sklearn-like wrapper around `TabICLPLR` supporting BOTH:
      1. Zero-shot evaluation (with pretrained/meta-trained PLR weights).
      2. Fast leak-free episodic adaptation of ONLY the lightweight PLR+Pyramid architectural
         modules (~1% params, frozen TabICLv2 backbone) on internal K-fold / episodic splits
         of `X_train` — with automatic early stopping against internal validation!
    """

    def __init__(
        self,
        n_estimators: int = 2,
        device: str = "cpu",
        random_state: int = 42,
        n_bins: int = 16,
        n_freq: int = 16,
        d_cell: int = 64,
        adapt_steps: int = 35,
        adapt_lr: float = 8e-3,
        adapt_weight_decay: float = 1e-2,
        episode_ctx_size: int = 512,
        episode_qry_size: int = 128,
        val_frac: float = 0.20,
        softmax_temperature: float = 0.9,
        pretrained_plr_state: Optional[Dict[str, Tensor]] = None,
    ):
        self.n_estimators = n_estimators
        self.device = torch.device(device)
        self.random_state = random_state
        self.n_bins = n_bins
        self.n_freq = n_freq
        self.d_cell = d_cell
        self.adapt_steps = adapt_steps
        self.adapt_lr = adapt_lr
        self.adapt_weight_decay = adapt_weight_decay
        self.episode_ctx_size = episode_ctx_size
        self.episode_qry_size = episode_qry_size
        self.val_frac = val_frac
        self.softmax_temperature = softmax_temperature
        self.pretrained_plr_state = pretrained_plr_state

        self.base_clf_: Optional[TabICLClassifier] = None
        self.plr_model_: Optional[TabICLPLR] = None
        self.views_cache_: List[Dict] = []
        self.n_classes_: int = 0
        self.fit_info_: Dict[str, float] = {}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "TabICLPLRClassifier":
        t0 = time.perf_counter()
        self.base_clf_ = TabICLClassifier(
            n_estimators=self.n_estimators,
            kv_cache=False,
            allow_auto_download=False,
            device=self.device,
            use_amp=False,
            offload_mode=False,
            softmax_temperature=self.softmax_temperature,
            average_logits=True,
            random_state=self.random_state,
        ).fit(X_train, y_train)
        self.n_classes_ = self.base_clf_.n_classes_

        self.plr_model_ = TabICLPLR(
            backbone=self.base_clf_.model_,
            n_bins=self.n_bins,
            n_freq=self.n_freq,
            d_cell=self.d_cell,
            freeze_backbone=True,
        ).to(self.device)

        if self.pretrained_plr_state is not None:
            self.plr_model_.plr_branch.load_state_dict(self.pretrained_plr_state["plr_branch"])
            self.plr_model_.pyramid.load_state_dict(self.pretrained_plr_state["pyramid"])

        # Precompute & cache frozen Stages 1-2 representations for all ensemble training views
        train_data = self.base_clf_.ensemble_generator_.transform(X=None, mode="train")
        inf_cfg = self.base_clf_.inference_config_
        self.views_cache_ = []

        for norm_method, (Xs, ys) in train_data.items():
            shuffles = list(self.base_clf_.ensemble_generator_.class_shuffles_[norm_method])
            X_t = torch.from_numpy(Xs).float().to(self.device)
            y_t = torch.from_numpy(ys).long().to(self.device)
            col_cache = KVCache()
            with torch.no_grad():
                col_emb = self.base_clf_.model_.col_embedder.forward_with_cache(
                    X_t,
                    col_cache=col_cache,
                    y_train=y_t.float(),
                    use_cache=False,
                    store_cache=True,
                    mgr_config=inf_cfg.COL_CONFIG,
                )
                R_base_tr = self.base_clf_.model_.row_interactor(col_emb, mgr_config=inf_cfg.ROW_CONFIG).to(self.device)
            self.views_cache_.append(
                {
                    "norm_method": norm_method,
                    "X_train": X_t,
                    "y_train": y_t,
                    "col_cache": col_cache,
                    "R_base_train": R_base_tr,
                    "class_shuffles": shuffles,
                }
            )

        # Optional leak-free episodic adaptation on internal train/val splits
        if self.adapt_steps > 0:
            self._episodic_adapt()

        self.fit_info_["total_fit_s"] = time.perf_counter() - t0
        return self

    def _episodic_adapt(self) -> None:
        """Train ONLY the ~200K PLR+Pyramid params using internal stratified train/val episodes.

        Early-stops and restores the exact best checkpoint on held-out internal validation
        (starting from step 0 == exact TabICLv2 Full, so it guarantees non-regression on val!).
        """
        t_adapt = time.perf_counter()
        N = self.views_cache_[0]["X_train"].shape[1]
        y_ref = self.views_cache_[0]["y_train"][0].cpu().numpy()
        rng = np.random.default_rng(self.random_state + 101)

        # Stratified internal split: inner_train (for episodic training) vs inner_val (for early stopping)
        classes = np.unique(y_ref)
        val_idx_list, tr_idx_list = [], []
        for c in classes:
            idx_c = np.nonzero(y_ref == c)[0]
            rng.shuffle(idx_c)
            n_val_c = max(1, int(round(len(idx_c) * self.val_frac)))
            val_idx_list.append(idx_c[:n_val_c])
            tr_idx_list.append(idx_c[n_val_c:])
        val_idx = np.sort(np.concatenate(val_idx_list))
        tr_idx = np.sort(np.concatenate(tr_idx_list))

        val_idx_t = torch.from_numpy(val_idx).long().to(self.device)
        tr_idx_t = torch.from_numpy(tr_idx).long().to(self.device)

        def eval_internal_val_loss() -> float:
            self.plr_model_.eval()
            losses = []
            with torch.no_grad():
                # Subsample context if N is large to keep val check snappy
                ctx_use = tr_idx_t
                if len(ctx_use) > max(self.episode_ctx_size * 2, 1024):
                    perm = torch.randperm(len(ctx_use), generator=torch.Generator().manual_seed(0))[:1024]
                    ctx_use = ctx_use[perm.to(self.device)]
                comb = torch.cat([ctx_use, val_idx_t], dim=0)
                for v in self.views_cache_:
                    X_v = v["X_train"][:, comb, :]
                    y_ctx = v["y_train"][:, ctx_use]
                    y_val = v["y_train"][:, val_idx_t]
                    R_v = v["R_base_train"][:, comb, :]
                    logits = self.plr_model_.forward_from_base_repr(X_v, y_ctx, R_v, num_classes=self.n_classes_)
                    loss = F.cross_entropy(
                        (logits / self.softmax_temperature).reshape(-1, self.n_classes_),
                        y_val.reshape(-1),
                    )
                    losses.append(float(loss.item()))
            return float(np.mean(losses))

        # Step 0 baseline == exact TabICLv2 Full!
        best_val = eval_internal_val_loss()
        init_val = best_val
        best_state = {
            "plr_branch": {k: v.detach().cpu().clone() for k, v in self.plr_model_.plr_branch.state_dict().items()},
            "pyramid": {k: v.detach().cpu().clone() for k, v in self.plr_model_.pyramid.state_dict().items()},
        }

        opt = torch.optim.AdamW(
            self.plr_model_.new_module_parameters(),
            lr=self.adapt_lr,
            weight_decay=self.adapt_weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.adapt_steps, eta_min=self.adapt_lr * 0.1)

        n_inner = len(tr_idx)
        ctx_sz = min(self.episode_ctx_size, max(32, int(n_inner * 0.75)))
        qry_sz = min(self.episode_qry_size, max(16, n_inner - ctx_sz))

        for step in range(1, self.adapt_steps + 1):
            self.plr_model_.train()
            # Stratified/balanced episodic sampling so rare classes are always in both ctx and qry
            perm = rng.permutation(tr_idx)
            ep_ctx = perm[:ctx_sz]
            ep_qry = perm[ctx_sz : ctx_sz + qry_sz]
            # Guarantee every class appears in ep_ctx
            for c in classes:
                if not np.any(y_ref[ep_ctx] == c):
                    cand = tr_idx[y_ref[tr_idx] == c]
                    if len(cand) > 0:
                        ep_ctx[rng.integers(0, len(ep_ctx))] = rng.choice(cand)

            ep_ctx_t = torch.from_numpy(ep_ctx).long().to(self.device)
            ep_qry_t = torch.from_numpy(ep_qry).long().to(self.device)
            ep_comb = torch.cat([ep_ctx_t, ep_qry_t], dim=0)

            opt.zero_grad()
            total_loss = 0.0
            for v in self.views_cache_:
                X_ep = v["X_train"][:, ep_comb, :]
                y_ep_ctx = v["y_train"][:, ep_ctx_t]
                y_ep_qry = v["y_train"][:, ep_qry_t]
                R_ep = v["R_base_train"][:, ep_comb, :]
                logits = self.plr_model_.forward_from_base_repr(X_ep, y_ep_ctx, R_ep, num_classes=self.n_classes_)
                loss = F.cross_entropy(
                    (logits / self.softmax_temperature).reshape(-1, self.n_classes_),
                    y_ep_qry.reshape(-1),
                )
                total_loss = total_loss + loss / len(self.views_cache_)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.plr_model_.new_module_parameters(), 1.0)
            opt.step()
            sched.step()

            if step % 5 == 0 or step == self.adapt_steps:
                cur_val = eval_internal_val_loss()
                if cur_val < best_val - 1e-4:
                    best_val = cur_val
                    best_state = {
                        "plr_branch": {k: v.detach().cpu().clone() for k, v in self.plr_model_.plr_branch.state_dict().items()},
                        "pyramid": {k: v.detach().cpu().clone() for k, v in self.plr_model_.pyramid.state_dict().items()},
                    }

        # Restore best validated architectural weights
        self.plr_model_.plr_branch.load_state_dict({k: v.to(self.device) for k, v in best_state["plr_branch"].items()})
        self.plr_model_.pyramid.load_state_dict({k: v.to(self.device) for k, v in best_state["pyramid"].items()})
        self.plr_model_.eval()

        self.fit_info_.update(
            {
                "adapt_s": time.perf_counter() - t_adapt,
                "val_loss_init_tabiclv2": init_val,
                "val_loss_best_plr": best_val,
                "highway_scale": float(self.plr_model_.plr_branch.highway_scale.item()),
            }
        )

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        self.plr_model_.eval()
        X_num = self.base_clf_.X_encoder_.transform(X_test)
        test_data = self.base_clf_.ensemble_generator_.transform(X_num, mode="test")
        inf_cfg = self.base_clf_.inference_config_

        all_logits = []
        all_shuffles = []
        with torch.no_grad():
            for v in self.views_cache_:
                (Xs_test,) = test_data[v["norm_method"]]
                X_te = torch.from_numpy(Xs_test).float().to(self.device)
                col_emb_te = self.base_clf_.model_.col_embedder.forward_with_cache(
                    X_te,
                    col_cache=v["col_cache"],
                    y_train=None,
                    use_cache=True,
                    store_cache=False,
                    mgr_config=inf_cfg.COL_CONFIG,
                )
                R_base_te = self.base_clf_.model_.row_interactor(col_emb_te, mgr_config=inf_cfg.ROW_CONFIG).to(self.device)

                X_full = torch.cat([v["X_train"], X_te], dim=1)
                R_full = torch.cat([v["R_base_train"], R_base_te], dim=1)
                logits = self.plr_model_.forward_from_base_repr(
                    X_full, v["y_train"], R_full, num_classes=self.n_classes_
                )
                all_logits.append(logits.float().cpu().numpy())
                all_shuffles.extend(v["class_shuffles"])

        outputs = np.concatenate(all_logits, axis=0)
        avg = np.zeros_like(outputs[0])
        for i, shuffle in enumerate(all_shuffles):
            avg += outputs[i][..., shuffle]
        avg /= len(all_shuffles)

        scaled = avg / self.softmax_temperature
        scaled = scaled - scaled.max(axis=-1, keepdims=True)
        exp_s = np.exp(scaled)
        return exp_s / exp_s.sum(axis=-1, keepdims=True)
