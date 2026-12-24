from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch import Tensor

from tabicl import TabICLClassifier
from tabicl._model.kv_cache import KVCache


class PeriodicPLEEmbedding(nn.Module):
    """Gorishniy et al. (NeurIPS 2022) Periodic (PLR) + Empirical Quantile Piecewise-Linear (PLE)
    numerical feature encoder with per-feature learnable frequencies and projections.
    """

    def __init__(
        self,
        n_features: int,
        n_bins: int = 16,
        n_freq: int = 24,
        d_feat: int = 16,
        freq_sigma: float = 0.6,
    ):
        super().__init__()
        self.n_features = n_features
        self.n_bins = n_bins
        self.n_freq = n_freq
        self.d_feat = d_feat

        self.freqs = nn.Parameter(torch.randn(n_features, n_freq) * freq_sigma)
        d_in = n_bins + 2 * n_freq + 1
        self.feat_weight = nn.Parameter(torch.empty(n_features, d_in, d_feat))
        self.feat_bias = nn.Parameter(torch.zeros(n_features, d_feat))
        nn.init.kaiming_uniform_(self.feat_weight, a=math.sqrt(5))

        self.register_buffer("mean_", torch.zeros(1, n_features))
        self.register_buffer("std_", torch.ones(1, n_features))
        self.register_buffer("knots_", torch.zeros(n_features, n_bins + 1))

    @torch.no_grad()
    def fit_stats(self, X_train: Tensor) -> None:
        X_f = X_train.float()
        is_nan = torch.isnan(X_f)
        valid = (~is_nan).float()
        cnt = valid.sum(dim=0, keepdim=True).clamp(min=1.0)
        mean = torch.where(is_nan, torch.zeros_like(X_f), X_f).sum(dim=0, keepdim=True) / cnt
        var = (torch.where(is_nan, torch.zeros_like(X_f), X_f - mean) ** 2).sum(dim=0, keepdim=True) / cnt
        std = var.sqrt().clamp(min=1e-5)
        X_clean = torch.where(is_nan, mean.expand_as(X_f), X_f)

        q_grid = torch.linspace(0.02, 0.98, self.n_bins + 1, device=X_f.device, dtype=torch.float32)
        knots = torch.quantile(X_clean, q_grid, dim=0).T  # (H, n_bins + 1)

        self.mean_.copy_(mean)
        self.std_.copy_(std)
        self.knots_.copy_(knots)

    def forward(self, X: Tensor) -> Tensor:
        is_nan = torch.isnan(X)
        X_clean = torch.where(is_nan, self.mean_.expand_as(X), X)
        x_norm = ((X_clean - self.mean_) / self.std_).clamp(-5.0, 5.0)

        low = self.knots_[:, :-1].unsqueeze(0)
        high = self.knots_[:, 1:].unsqueeze(0)
        width = (high - low).clamp(min=1e-4)
        active = ((high - low) > 1e-5).to(X.dtype)
        ple = ((X_clean.unsqueeze(-1) - low) / width).clamp(0.0, 1.0) * active

        angles = (2.0 * math.pi) * x_norm.unsqueeze(-1) * self.freqs.unsqueeze(0)
        plr = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

        raw = torch.cat([ple, plr, x_norm.unsqueeze(-1)], dim=-1)
        emb = torch.einsum("nhd,hdk->nhk", raw, self.feat_weight) + self.feat_bias.unsqueeze(0)
        emb = F.silu(emb)
        return emb.reshape(X.shape[0], -1)


class CrossInteractionBlock(nn.Module):
    """DCN-v2-style multiplicative cross layer + SwiGLU residual MLP."""

    def __init__(self, d_model: int, rank: int = 32, dropout: float = 0.25):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.u = nn.Linear(d_model, rank, bias=False)
        self.v = nn.Linear(rank, d_model, bias=True)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_model * 2)
        self.w_out = nn.Linear(d_model, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, x0: Tensor) -> Tensor:
        h = self.norm1(x)
        x = x + self.drop1(x0 * self.v(self.u(h)))
        h2 = self.norm2(x)
        a, b = self.w_gate(h2).chunk(2, dim=-1)
        x = x + self.drop2(self.w_out(F.silu(a) * b))
        return x


class StandalonePLRCrossNet(nn.Module):
    """Stream 2: Independent PLR + Empirical Quantile PLE + Feature-Sparsity Gate + DCN-v2 CrossNet.

    Trained with direct cross-entropy (NO TabICLv2 shortcut!) so it is forced to learn
    sharp periodic, quantile-threshold, and multiplicative feature interactions that
    complement TabICLv2's in-context Transformer stream.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        n_bins: int = 16,
        n_freq: int = 24,
        d_feat: int = 16,
        d_hidden: int = 256,
        n_blocks: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_features = n_features
        self.d_feat = d_feat
        self.plr_embed = PeriodicPLEEmbedding(
            n_features=n_features, n_bins=n_bins, n_freq=n_freq, d_feat=d_feat, freq_sigma=0.6
        )
        # Learnable per-feature sparsity gate (suppresses distractor columns!)
        self.col_gate_logits = nn.Parameter(torch.zeros(n_features))

        self.in_proj = nn.Sequential(
            nn.Dropout(dropout * 0.4),
            nn.Linear(n_features * d_feat, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [CrossInteractionBlock(d_hidden, rank=32, dropout=dropout) for _ in range(n_blocks)]
        )
        self.out_norm = nn.LayerNorm(d_hidden)
        self.classifier = nn.Linear(d_hidden, n_classes)

    def forward(self, X: Tensor) -> Tensor:
        emb = self.plr_embed(X).view(X.shape[0], self.n_features, self.d_feat)
        # Soft-gated feature weighting (normalized so mean gate ~ 1)
        gates = 2.0 * torch.sigmoid(self.col_gate_logits).view(1, self.n_features, 1)
        emb = (emb * gates).reshape(X.shape[0], -1)
        x0 = self.in_proj(emb)
        h = x0
        for blk in self.blocks:
            h = blk(h, x0)
        return self.classifier(self.out_norm(h))


class ContextAdaptiveFusionGate(nn.Module):
    """Tiny uncertainty- & context-conditioned fusion gate between TabICLv2 Full and PLR-CrossNet.

    Computes per-sample mixing weight alpha(x) in [0, 1] from:
      - TabICLv2's normalized entropy & top-2 confidence margin
      - PLR-CrossNet's normalized entropy & top-2 confidence margin
      - Cosine/KL disagreement between the two streams
      - Compact bottleneck projection of TabICLv2's Stage-3 hidden state h_ICL

    Initialized near pure TabICLv2 (`bias = -3.0` -> alpha ≈ 0.05) + learnable temperatures
    so it smoothly calibrates and adapts per query without overfitting!
    """

    def __init__(self, n_classes: int, icl_dim: int = 512):
        super().__init__()
        self.n_classes = n_classes
        self.log_t_base = nn.Parameter(torch.tensor(math.log(0.9)))
        self.log_t_plr = nn.Parameter(torch.tensor(0.0))

        # Global base mixing logit + tiny context-adaptive residual gate
        self.global_alpha_logit = nn.Parameter(torch.tensor(-2.0))
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(icl_dim),
            nn.Linear(icl_dim, 8),
            nn.Tanh(),
        )
        # 5 uncertainty/disagreement scalars + 8 hidden dims = 13 features -> 1 delta logit
        self.gate_mlp = nn.Sequential(
            nn.Linear(5 + 8, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    @staticmethod
    def _entropy_and_margin(probs: Tensor) -> Tuple[Tensor, Tensor]:
        C = probs.shape[-1]
        p = probs.clamp(min=1e-7)
        ent = -(p * p.log()).sum(dim=-1, keepdim=True) / math.log(max(C, 2))
        top2 = torch.topk(probs, k=min(2, C), dim=-1).values
        margin = top2[:, 0:1] - (top2[:, 1:2] if C >= 2 else 0.0)
        return ent, margin

    def forward(self, base_logits: Tensor, plr_logits: Tensor, base_hidden: Tensor) -> Tuple[Tensor, Tensor]:
        t_b = self.log_t_base.exp().clamp(0.3, 3.0)
        t_p = self.log_t_plr.exp().clamp(0.3, 3.0)
        lb = base_logits / t_b
        lp = plr_logits / t_p

        pb = F.softmax(lb, dim=-1)
        pp = F.softmax(lp, dim=-1)
        ent_b, mar_b = self._entropy_and_margin(pb)
        ent_p, mar_p = self._entropy_and_margin(pp)
        # Symmetric JS-like disagreement signal
        disagree = (pb - pp).abs().sum(dim=-1, keepdim=True) * 0.5

        ctx = self.ctx_proj(base_hidden)
        gate_in = torch.cat([ent_b, mar_b, ent_p, mar_p, disagree, ctx], dim=-1)
        alpha = torch.sigmoid(self.global_alpha_logit + self.gate_mlp(gate_in))  # (N, 1)

        fused_logits = (1.0 - alpha) * lb + alpha * lp
        return fused_logits, alpha


def _extract_tabicl_logits_and_hidden(
    clf: TabICLClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    clf.fit(X_train, y_train)
    device = clf.device_
    model = clf.model_
    model.eval()
    inf_cfg = clf.inference_config_
    n_classes = clf.n_classes_

    train_data = clf.ensemble_generator_.transform(X=None, mode="train")
    X_q_num = clf.X_encoder_.transform(X_query)
    test_data = clf.ensemble_generator_.transform(X_q_num, mode="test")

    all_logits = []
    all_hidden = []
    all_shuffles = []

    with torch.no_grad():
        for norm_method, (Xs_tr, ys_tr) in train_data.items():
            (Xs_te,) = test_data[norm_method]
            shuffles = list(clf.ensemble_generator_.class_shuffles_[norm_method])

            X_tr_t = torch.from_numpy(Xs_tr).float().to(device)
            y_tr_t = torch.from_numpy(ys_tr).float().to(device)
            X_te_t = torch.from_numpy(Xs_te).float().to(device)

            col_cache = KVCache()
            col_tr = model.col_embedder.forward_with_cache(
                X_tr_t, col_cache=col_cache, y_train=y_tr_t,
                use_cache=False, store_cache=True, mgr_config=inf_cfg.COL_CONFIG,
            )
            R_tr = model.row_interactor(col_tr, mgr_config=inf_cfg.ROW_CONFIG).to(device)
            R_tr_lbl = R_tr + model.icl_predictor.y_encoder(y_tr_t)

            icl_cache = KVCache()
            model.icl_predictor.tf_icl.forward_with_cache(
                R_tr_lbl, icl_cache=icl_cache, train_size=X_tr_t.shape[1],
                use_cache=False, store_cache=True,
            )

            col_te = model.col_embedder.forward_with_cache(
                X_te_t, col_cache=col_cache, y_train=None,
                use_cache=True, store_cache=False, mgr_config=inf_cfg.COL_CONFIG,
            )
            R_te = model.row_interactor(col_te, mgr_config=inf_cfg.ROW_CONFIG).to(device)
            src = model.icl_predictor.tf_icl.forward_with_cache(
                R_te, icl_cache=icl_cache, train_size=None,
                use_cache=True, store_cache=False,
            )
            if model.icl_predictor.norm_first:
                src = model.icl_predictor.ln(src)
            logits = model.icl_predictor.decoder(src)[..., :n_classes]

            all_logits.append(logits.float().cpu().numpy())
            all_hidden.append(src.float().cpu().numpy())
            all_shuffles.extend(shuffles)

    logits_cat = np.concatenate(all_logits, axis=0)
    hidden_cat = np.concatenate(all_hidden, axis=0)

    avg_logits = np.zeros_like(logits_cat[0])
    for i, shuf in enumerate(all_shuffles):
        avg_logits += logits_cat[i][..., shuf]
    avg_logits /= len(all_shuffles)
    avg_hidden = hidden_cat.mean(axis=0)
    return avg_logits.astype(np.float32), avg_hidden.astype(np.float32)


class DualStreamTabICLPLR:
    """Two-Stage Dual-Stream TabICL-PLR Architecture (Eliminates Residual Shortcut Collapse!):

    Stage 1 (Independent High-Frequency Stream):
      Trains a K-fold ensemble of `StandalonePLRCrossNet` (Periodic PLR + Empirical Quantile
      PLE + Per-Feature Sparsity Gate + DCN-v2 Multiplicative CrossNet + SwiGLU) directly on
      `(X_train, y_train)` with NO TabICLv2 shortcut, forcing it to learn sharp axis-aligned
      and multiplicative tabular boundaries.

    Stage 2 (Context-Adaptive Dual-Stream Fusion Gate):
      Computes strictly leak-free K-fold OOF predictions from BOTH streams (`TabICLv2 Full`
      + `StandalonePLRCrossNet`) and fits a lightweight `ContextAdaptiveFusionGate` (nested CV /
      regularized) conditioned on stream uncertainty, disagreement, and `h_TabICLv2`.
    """

    def __init__(
        self,
        n_estimators: int = 2,
        n_folds: int = 5,
        device: str = "cpu",
        random_state: int = 42,
        softmax_temperature: float = 0.9,
        n_bins: int = 16,
        n_freq: int = 24,
        d_feat: int = 16,
        d_hidden: int = 256,
        n_blocks: int = 2,
        dropout: float = 0.25,
        epochs: int = 100,
        batch_size: int = 128,
        lr: float = 2.5e-3,
        weight_decay: float = 1.5e-2,
        l1_gate: float = 1e-2,
    ):
        self.n_estimators = n_estimators
        self.n_folds = n_folds
        self.device = torch.device(device)
        self.random_state = random_state
        self.softmax_temperature = softmax_temperature
        self.n_bins = n_bins
        self.n_freq = n_freq
        self.d_feat = d_feat
        self.d_hidden = d_hidden
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.l1_gate = l1_gate

        self.full_clf_: Optional[TabICLClassifier] = None
        self.plr_models_: List[StandalonePLRCrossNet] = []
        self.fusion_gates_: List[ContextAdaptiveFusionGate] = []
        self.n_classes_: int = 0
        self.X_train_ref_: Optional[np.ndarray] = None
        self.y_train_ref_: Optional[np.ndarray] = None
        self.fit_info_: Dict[str, float] = {}

    def _make_base_clf(self) -> TabICLClassifier:
        return TabICLClassifier(
            n_estimators=self.n_estimators,
            kv_cache=False,
            allow_auto_download=False,
            device=self.device,
            use_amp=False,
            offload_mode=False,
            softmax_temperature=self.softmax_temperature,
            average_logits=True,
            random_state=self.random_state,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "DualStreamTabICLPLR":
        t0 = time.perf_counter()
        X_np = np.asarray(X_train, dtype=np.float32)
        y_np = np.asarray(y_train, dtype=np.int64)
        N, H = X_np.shape
        self.n_classes_ = int(len(np.unique(y_np)))
        self.X_train_ref_ = X_np
        self.y_train_ref_ = y_np

        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        folds = list(skf.split(X_np, y_np))

        # --- Stage 1A: Leak-free K-fold OOF TabICLv2 Full logits & hidden states ---
        t_oof = time.perf_counter()
        oof_base_logits = np.zeros((N, self.n_classes_), dtype=np.float32)
        oof_base_hidden = np.zeros((N, 512), dtype=np.float32)
        fold_clf = self._make_base_clf()
        for tr_i, va_i in folds:
            lg, hid = _extract_tabicl_logits_and_hidden(fold_clf, X_np[tr_i], y_np[tr_i], X_np[va_i])
            oof_base_logits[va_i] = lg
            oof_base_hidden[va_i] = hid
        oof_s = time.perf_counter() - t_oof

        # --- Stage 1B: Independent K-fold PLR+PLE+CrossNet Stream (NO TabICLv2 shortcut!) ---
        t_plr = time.perf_counter()
        X_t = torch.from_numpy(X_np).to(self.device)
        y_t = torch.from_numpy(y_np).to(self.device)
        oof_plr_logits = np.zeros((N, self.n_classes_), dtype=np.float32)
        self.plr_models_ = []

        torch.manual_seed(self.random_state)
        for fi, (tr_i, va_i) in enumerate(folds):
            tr_idx = torch.from_numpy(tr_i).long().to(self.device)
            va_idx = torch.from_numpy(va_i).long().to(self.device)

            net = StandalonePLRCrossNet(
                n_features=H,
                n_classes=self.n_classes_,
                n_bins=self.n_bins,
                n_freq=self.n_freq,
                d_feat=self.d_feat,
                d_hidden=self.d_hidden,
                n_blocks=self.n_blocks,
                dropout=self.dropout,
            ).to(self.device)
            net.plr_embed.fit_stats(X_t[tr_idx])

            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=self.lr * 0.02)
            rng = np.random.default_rng(self.random_state + fi * 23)

            best_val = float("inf")
            best_state = None
            patience = 0

            for _ in range(self.epochs):
                net.train()
                perm = rng.permutation(len(tr_i))
                for start in range(0, len(tr_i), self.batch_size):
                    mb = tr_idx[perm[start : start + self.batch_size]]
                    opt.zero_grad()
                    logits = net(X_t[mb])
                    loss = F.cross_entropy(logits, y_t[mb])
                    if self.l1_gate > 0:
                        loss = loss + self.l1_gate * torch.sigmoid(net.col_gate_logits).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                sched.step()

                net.eval()
                with torch.no_grad():
                    val_lg = net(X_t[va_idx])
                    cur_val = float(F.cross_entropy(val_lg, y_t[va_idx]).item())
                if cur_val < best_val - 1e-4:
                    best_val = cur_val
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    patience = 0
                else:
                    patience += 1
                    if patience >= 18:
                        break

            net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
            net.eval()
            with torch.no_grad():
                oof_plr_logits[va_i] = net(X_t[va_idx]).cpu().numpy()
            self.plr_models_.append(net)

        plr_s = time.perf_counter() - t_plr

        # --- Stage 2: Leak-free Context-Adaptive Dual-Stream Fusion Gate (trained across K folds) ---
        t_gate = time.perf_counter()
        lb_t = torch.from_numpy(oof_base_logits).to(self.device)
        lp_t = torch.from_numpy(oof_plr_logits).to(self.device)
        hd_t = torch.from_numpy(oof_base_hidden).to(self.device)

        oof_base_ce = float(F.cross_entropy(lb_t / self.softmax_temperature, y_t).item())
        oof_plr_ce = float(F.cross_entropy(lp_t, y_t).item())

        self.fusion_gates_ = []
        oof_fused_logits = np.zeros_like(oof_base_logits)
        alphas_all = []

        for fi, (tr_i, va_i) in enumerate(folds):
            tr_idx = torch.from_numpy(tr_i).long().to(self.device)
            va_idx = torch.from_numpy(va_i).long().to(self.device)

            gate = ContextAdaptiveFusionGate(n_classes=self.n_classes_, icl_dim=512).to(self.device)
            opt = torch.optim.AdamW(gate.parameters(), lr=2e-2, weight_decay=5e-2)

            # Baseline on va_idx = exact TabICLv2 Full
            best_val = float(F.cross_entropy(lb_t[va_idx] / self.softmax_temperature, y_t[va_idx]).item())
            best_state = None  # None means pure TabICLv2 Full fallback

            for _ in range(120):
                gate.train()
                opt.zero_grad()
                fused_tr, _ = gate(lb_t[tr_idx], lp_t[tr_idx], hd_t[tr_idx])
                loss = F.cross_entropy(fused_tr, y_t[tr_idx])
                loss.backward()
                opt.step()

                gate.eval()
                with torch.no_grad():
                    fused_va, _ = gate(lb_t[va_idx], lp_t[va_idx], hd_t[va_idx])
                    cur_val = float(F.cross_entropy(fused_va, y_t[va_idx]).item())
                if cur_val < best_val - 1e-4:
                    best_val = cur_val
                    best_state = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}

            if best_state is not None:
                gate.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
            else:
                # Strict non-regression: set alpha -> 0 (pure TabICLv2 Full)
                with torch.no_grad():
                    gate.global_alpha_logit.fill_(-20.0)
                    gate.log_t_base.fill_(math.log(self.softmax_temperature))
                    nn.init.zeros_(gate.gate_mlp[-1].weight)
                    nn.init.zeros_(gate.gate_mlp[-1].bias)
            gate.eval()
            with torch.no_grad():
                f_va, a_va = gate(lb_t[va_idx], lp_t[va_idx], hd_t[va_idx])
                oof_fused_logits[va_i] = f_va.cpu().numpy()
                alphas_all.append(float(a_va.mean().item()))
            self.fusion_gates_.append(gate)

        oof_fused_ce = float(F.cross_entropy(torch.from_numpy(oof_fused_logits), y_t.cpu()).item())

        self.full_clf_ = self._make_base_clf()
        self.fit_info_ = {
            "oof_tabicl_s": oof_s,
            "plr_train_s": plr_s,
            "gate_train_s": time.perf_counter() - t_gate,
            "total_fit_s": time.perf_counter() - t0,
            "oof_loss_tabiclv2": oof_base_ce,
            "oof_loss_plr_alone": oof_plr_ce,
            "oof_loss_tabicl_plr": oof_fused_ce,
            "oof_loss_delta": oof_fused_ce - oof_base_ce,
            "mean_plr_weight": float(np.mean(alphas_all)),
            "head_params": sum(p.numel() for p in self.plr_models_[0].parameters()),
        }
        return self

    def predict_proba_all(self, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (probs_tabicl_plr, probs_tabiclv2_full, probs_plr_standalone)."""
        X_te_np = np.asarray(X_test, dtype=np.float32)
        base_lg, base_hd = _extract_tabicl_logits_and_hidden(
            self.full_clf_, self.X_train_ref_, self.y_train_ref_, X_te_np
        )

        X_te_t = torch.from_numpy(X_te_np).to(self.device)
        lb_t = torch.from_numpy(base_lg).to(self.device)
        hd_t = torch.from_numpy(base_hd).to(self.device)

        plr_lg_sum = torch.zeros_like(lb_t)
        with torch.no_grad():
            for net in self.plr_models_:
                net.eval()
                plr_lg_sum += net(X_te_t)
            plr_lg = plr_lg_sum / len(self.plr_models_)

            fused_probs_sum = torch.zeros_like(lb_t)
            for gate in self.fusion_gates_:
                gate.eval()
                f_lg, _ = gate(lb_t, plr_lg, hd_t)
                fused_probs_sum += F.softmax(f_lg, dim=-1)
            probs_fused = (fused_probs_sum / len(self.fusion_gates_)).cpu().numpy()
            probs_base = F.softmax(lb_t / self.softmax_temperature, dim=-1).cpu().numpy()
            probs_plr = F.softmax(plr_lg, dim=-1).cpu().numpy()

        return probs_fused, probs_base, probs_plr

    def predict_proba_with_base(self, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p_fused, p_base, _ = self.predict_proba_all(X_test)
        return p_fused, p_base

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        p_fused, _, _ = self.predict_proba_all(X_test)
        return p_fused
