from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .engine import TabICLCachedEngine, ViewCache
from .retrievers import (
    BaseRetriever,
    select_from_scores_balanced_mmr,
    select_from_scores_class_balanced,
    select_from_scores_mmr,
    select_from_scores_topk,
)


class MetricAdapter(nn.Module):
    """Lightweight learnable metric projection over frozen TFrow embeddings.

    Supports two regimes:
      - `metric_type="diagonal"` (Recommended, 512 params!): learns a per-dimension
        feature gate `w_diag` across the 4 concatenated CLS tokens of TFrow. Cannot
        overfit on small calibration sets and automatically suppresses distractor dims.
      - `metric_type="mlp"` (residual bottleneck adapter): adds low-rank MLP on top of
        the diagonal gate for ablations.
    """

    def __init__(
        self,
        d_in: int = 512,
        d_proj: int = 64,
        init_temp: float = 10.0,
        metric_type: str = "diagonal",
        asymmetric: bool = False,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_proj = d_proj
        self.metric_type = metric_type
        self.asymmetric = asymmetric

        self.diag_gate = nn.Parameter(torch.ones(d_in))
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(init_temp))))

        if metric_type == "mlp":
            self.q_net = nn.Sequential(
                nn.LayerNorm(d_in),
                nn.Linear(d_in, d_proj),
                nn.GELU(),
                nn.Linear(d_proj, d_in),
            )
            nn.init.zeros_(self.q_net[-1].weight)
            nn.init.zeros_(self.q_net[-1].bias)
            if asymmetric:
                self.k_net = nn.Sequential(
                    nn.LayerNorm(d_in),
                    nn.Linear(d_in, d_proj),
                    nn.GELU(),
                    nn.Linear(d_proj, d_in),
                )
                nn.init.zeros_(self.k_net[-1].weight)
                nn.init.zeros_(self.k_net[-1].bias)
            else:
                self.k_net = self.q_net
        else:
            self.q_net = None
            self.k_net = None

    def encode_q(self, r: Tensor) -> Tensor:
        h = r * self.diag_gate
        if self.q_net is not None:
            h = h + self.q_net(r)
        return F.normalize(h, p=2, dim=-1)

    def encode_k(self, r: Tensor) -> Tensor:
        h = r * self.diag_gate
        if self.k_net is not None:
            h = h + self.k_net(r)
        return F.normalize(h, p=2, dim=-1)

    def scores(self, r_q: Tensor, r_k: Tensor) -> Tensor:
        q = self.encode_q(r_q)
        k = self.encode_k(r_k)
        temp = self.log_temp.exp().clamp(1.0, 50.0)
        return temp * torch.matmul(q, k.transpose(-2, -1))


def _stratified_calibration_indices(y: Tensor, n_cal: int, seed: int = 42) -> Tensor:
    """Sample up to `n_cal` calibration indices stratified across classes."""
    N = y.shape[0]
    if n_cal >= N:
        return torch.arange(N, device=y.device)
    y_np = y.detach().cpu().numpy()
    rng = np.random.default_rng(seed)
    classes = np.unique(y_np)
    min_per = min(16, n_cal // max(len(classes) * 2, 1))
    picked = []
    for c in classes:
        idx_c = np.nonzero(y_np == c)[0]
        frac = len(idx_c) / N
        n_c = max(min(min_per, len(idx_c)), int(round(frac * n_cal)))
        n_c = min(n_c, len(idx_c))
        picked.append(rng.choice(idx_c, size=n_c, replace=False))
    all_idx = np.concatenate(picked)
    if len(all_idx) > n_cal:
        all_idx = rng.choice(all_idx, size=n_cal, replace=False)
    all_idx.sort()
    return torch.from_numpy(all_idx).long().to(y.device)


def select_class_balanced_anchors(hh_scores: Tensor, y_train: Tensor, k_anchor: int) -> Tensor:
    """Pick `k_anchor` global heavy-hitter anchor indices balanced across classes."""
    if k_anchor <= 0:
        return torch.empty(0, dtype=torch.long, device=hh_scores.device)
    classes = torch.unique(y_train)
    n_classes = len(classes)
    per_cls = max(1, k_anchor // max(n_classes, 1))
    picked = []
    rem_scores = hh_scores.clone()
    total = 0
    for c in classes:
        cls_idx = torch.nonzero(y_train == c, as_tuple=False).squeeze(-1)
        q = min(per_cls, int(cls_idx.numel()), k_anchor - total)
        if q <= 0:
            continue
        top_local = torch.topk(hh_scores[cls_idx], k=q).indices
        g_idx = cls_idx[top_local]
        picked.append(g_idx)
        rem_scores[g_idx] = float("-inf")
        total += q
    if total < k_anchor:
        extra = torch.topk(rem_scores, k=k_anchor - total).indices
        picked.append(extra)
    return torch.cat(picked, dim=0)


class AttentionDistilledRetriever(BaseRetriever):
    """Phase 2A: Attention-Distilled Diagonal Metric + Optional Heavy-Hitter Anchors.

    Key innovations:
      1. Extracts exact QASSMax cross-attention mass `a_q` from frozen Stage-3 `TFicl`
         via a forward-only calibration pass (zero Transformer backprop).
      2. Fits a 512-parameter diagonal feature gate (`w_diag`) over raw `TFrow` dims
         via masked KL divergence, suppressing distractor columns without overfitting.
      3. Extracts global Heavy-Hitter anchor scores (`mean_q a_q`) so KV-Slice can
         retain a tiny class-balanced set of global sink/anchor keys (e.g., 12.5% of k)
         alongside adaptive local neighbors.
    """

    def __init__(
        self,
        n_cal: int = 320,
        metric_type: str = "diagonal",
        d_proj: int = 64,
        steps: int = 120,
        lr: float = 5e-2,
        weight_decay: float = 5e-2,
        oracle_power: float = 1.0,
        layer_mode: str = "all",  # "all", "first4", "lower_half", "upper_half", "last4"
        asymmetric: bool = False,
        anchor_frac: float = 0.0,
        balance_alpha: float = 0.0,
        mmr_lambda: Optional[float] = None,
        seed: int = 42,
    ):
        self.n_cal = n_cal
        self.metric_type = metric_type
        self.d_proj = d_proj
        self.steps = steps
        self.lr = lr
        self.weight_decay = weight_decay
        self.oracle_power = oracle_power
        self.layer_mode = layer_mode
        self.asymmetric = asymmetric
        self.anchor_frac = anchor_frac
        self.balance_alpha = balance_alpha
        self.mmr_lambda = mmr_lambda
        self.seed = seed

        parts = [f"attn_{metric_type}"]
        if anchor_frac > 0:
            parts.append(f"h2o({anchor_frac:.2f})")
        if balance_alpha > 0:
            parts.append(f"bal({balance_alpha:.2f})")
        if mmr_lambda is not None:
            parts.append(f"mmr({mmr_lambda:.2f})")
        self.name = "+".join(parts)

        self.adapters_: Dict[Tuple[int, int], MetricAdapter] = {}
        self.cached_keys_: Dict[Tuple[int, int], Tensor] = {}
        self.hh_scores_: Dict[Tuple[int, int], Tensor] = {}
        self.fit_time_s_: float = 0.0
        self.fit_stats_: Dict[str, float] = {}

    def clone_policy(
        self,
        anchor_frac: Optional[float] = None,
        balance_alpha: Optional[float] = None,
        mmr_lambda: Optional[float] = None,
    ) -> "AttentionDistilledRetriever":
        """Create a view sharing already-trained adapters & heavy-hitter scores (zero re-fit!)."""
        obj = AttentionDistilledRetriever(
            n_cal=self.n_cal,
            metric_type=self.metric_type,
            d_proj=self.d_proj,
            steps=self.steps,
            lr=self.lr,
            weight_decay=self.weight_decay,
            oracle_power=self.oracle_power,
            layer_mode=self.layer_mode,
            asymmetric=self.asymmetric,
            anchor_frac=self.anchor_frac if anchor_frac is None else anchor_frac,
            balance_alpha=self.balance_alpha if balance_alpha is None else balance_alpha,
            mmr_lambda=self.mmr_lambda if mmr_lambda is None else mmr_lambda,
            seed=self.seed,
        )
        obj.adapters_ = self.adapters_
        obj.cached_keys_ = self.cached_keys_
        obj.hh_scores_ = self.hh_scores_
        obj.fit_time_s_ = self.fit_time_s_
        obj.fit_stats_ = dict(self.fit_stats_)
        return obj

    def _resolve_layers(self, num_layers: int) -> List[int]:
        if self.layer_mode == "all":
            return list(range(num_layers))
        if self.layer_mode == "lower_half":
            return list(range(0, num_layers // 2))
        if self.layer_mode == "first4":
            return list(range(0, min(4, num_layers)))
        if self.layer_mode == "last4":
            return list(range(max(0, num_layers - 4), num_layers))
        return list(range(num_layers // 2, num_layers))

    def fit(self, engine: TabICLCachedEngine) -> "AttentionDistilledRetriever":
        t0 = time.perf_counter()
        num_layers = len(engine.clf_.model_.icl_predictor.tf_icl.blocks)
        layer_indices = self._resolve_layers(num_layers)
        device = engine.device

        init_kls = []
        final_kls = []

        for vi, view in enumerate(engine.views_):
            E_m = view.R_train_raw.shape[0]
            for e in range(E_m):
                R_tr = view.R_train_raw[e].detach().float()
                y_tr = view.y_train[e].detach()
                q_idx = _stratified_calibration_indices(y_tr, self.n_cal, seed=self.seed + vi * 31 + e)

                oracle_attn = engine.extract_oracle_attention(
                    view_idx=vi,
                    est_idx=e,
                    query_indices=q_idx,
                    layer_indices=layer_indices,
                    exclude_self=True,
                )  # (Q_cal, N)

                # Store global heavy-hitter importance per training key
                self.hh_scores_[(vi, e)] = oracle_attn.mean(dim=0).detach()

                Q_cal, N = oracle_attn.shape
                arange_q = torch.arange(Q_cal, device=device)
                self_mask = torch.zeros((Q_cal, N), dtype=torch.bool, device=device)
                self_mask[arange_q, q_idx] = True

                target_p = oracle_attn.masked_fill(self_mask, 0.0)
                if self.oracle_power != 1.0:
                    target_p = target_p.clamp(min=0.0).pow(self.oracle_power).masked_fill(self_mask, 0.0)
                target_p = target_p / target_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)

                adapter = MetricAdapter(
                    d_in=R_tr.shape[-1],
                    d_proj=self.d_proj,
                    init_temp=10.0,
                    metric_type=self.metric_type,
                    asymmetric=self.asymmetric,
                ).to(device)
                opt = torch.optim.AdamW(adapter.parameters(), lr=self.lr, weight_decay=self.weight_decay)

                R_cal = R_tr[q_idx]
                valid_mask = ~self_mask
                safe_target_log_p = torch.where(
                    valid_mask & (target_p > 0),
                    target_p.clamp(min=1e-12).log(),
                    torch.zeros_like(target_p),
                )

                def _masked_kl(scores_mat: Tensor) -> Tuple[Tensor, Tensor]:
                    s_masked = scores_mat.masked_fill(self_mask, float("-inf"))
                    log_pred = F.log_softmax(s_masked, dim=-1)
                    safe_log_pred = torch.where(valid_mask, log_pred, torch.zeros_like(log_pred))
                    ce = -(target_p * safe_log_pred).sum(dim=-1).mean()
                    kl = (target_p * (safe_target_log_p - safe_log_pred)).sum(dim=-1).mean()
                    return ce, kl

                with torch.no_grad():
                    _, kl0 = _masked_kl(adapter.scores(R_cal, R_tr))
                    init_kls.append(float(kl0.item()))

                adapter.train()
                for _ in range(self.steps):
                    opt.zero_grad()
                    ce, _ = _masked_kl(adapter.scores(R_cal, R_tr))
                    ce.backward()
                    opt.step()

                adapter.eval()
                with torch.no_grad():
                    _, klf = _masked_kl(adapter.scores(R_cal, R_tr))
                    final_kls.append(float(klf.item()))
                    self.cached_keys_[(vi, e)] = adapter.encode_k(R_tr)

                self.adapters_[(vi, e)] = adapter

        self.fit_time_s_ = time.perf_counter() - t0
        self.fit_stats_ = {
            "fit_time_s": self.fit_time_s_,
            "init_kl": float(np.mean(init_kls)),
            "final_kl": float(np.mean(final_kls)),
        }
        return self

    def score_view(self, view_idx: int, est_idx: int, view: ViewCache, R_query_e: Tensor) -> Tensor:
        adapter = self.adapters_[(view_idx, est_idx)]
        K_idx = self.cached_keys_[(view_idx, est_idx)]
        with torch.no_grad():
            Q_idx = adapter.encode_q(R_query_e.float())
            return torch.matmul(Q_idx, K_idx.transpose(-2, -1))

    def embed_train_for_mmr(self, view_idx: int, est_idx: int, view: ViewCache) -> Tensor:
        return self.cached_keys_[(view_idx, est_idx)]

    def retrieve(self, engine: TabICLCachedEngine, R_test_list: List[Tensor], k: int) -> List[Tensor]:
        out = []
        for vi, (view, R_test) in enumerate(zip(engine.views_, R_test_list)):
            E_m = R_test.shape[0]
            idx_e = []
            for e in range(E_m):
                scores = self.score_view(vi, e, view, R_test[e])
                Q, N = scores.shape
                k_eff = min(k, N)

                # Optional class-balanced heavy-hitter anchors (great for KV-Slice!)
                k_anc = int(round(k_eff * self.anchor_frac)) if self.anchor_frac > 0 else 0
                if k_anc > 0 and (vi, e) in self.hh_scores_:
                    anc = select_class_balanced_anchors(self.hh_scores_[(vi, e)], view.y_train[e], k_anc)
                    k_anc = int(anc.numel())
                    anc_exp = anc.unsqueeze(0).expand(Q, k_anc)
                    rem_scores = scores.clone()
                    rem_scores[:, anc] = float("-inf")
                    k_local = k_eff - k_anc
                else:
                    anc_exp = None
                    rem_scores = scores
                    k_local = k_eff

                if k_local > 0:
                    if self.mmr_lambda is not None:
                        emb = self.embed_train_for_mmr(vi, e, view)
                        if self.balance_alpha > 0:
                            loc_idx = select_from_scores_balanced_mmr(
                                rem_scores, emb, view.y_train[e], k_local,
                                balance_alpha=self.balance_alpha, lambda_rel=self.mmr_lambda,
                            )
                        else:
                            loc_idx = select_from_scores_mmr(rem_scores, emb, k_local, lambda_rel=self.mmr_lambda)
                    elif self.balance_alpha > 0:
                        loc_idx = select_from_scores_class_balanced(
                            rem_scores, view.y_train[e], k_local, balance_alpha=self.balance_alpha
                        )
                    else:
                        loc_idx = select_from_scores_topk(rem_scores, k_local)

                    idx_full = torch.cat([anc_exp, loc_idx], dim=-1) if anc_exp is not None else loc_idx
                else:
                    idx_full = anc_exp

                idx_e.append(idx_full)
            out.append(torch.stack(idx_e, dim=0))
        return out


class EndToEndICLRetriever(AttentionDistilledRetriever):
    """Phase 2B: End-to-End Stage-3 Cross-Entropy Fine-Tuned Diagonal TFrow Retriever."""

    def __init__(
        self,
        n_cal: int = 240,
        distill_steps: int = 80,
        e2e_steps: int = 12,
        e2e_batch_size: int = 32,
        e2e_candidates: int = 256,
        e2e_lr: float = 2e-2,
        bias_scale: float = 1.5,
        anchor_frac: float = 0.0,
        balance_alpha: float = 0.0,
        seed: int = 42,
    ):
        super().__init__(
            n_cal=n_cal,
            metric_type="diagonal",
            steps=distill_steps,
            anchor_frac=anchor_frac,
            balance_alpha=balance_alpha,
            seed=seed,
        )
        self.e2e_steps = e2e_steps
        self.e2e_batch_size = e2e_batch_size
        self.e2e_candidates = e2e_candidates
        self.e2e_lr = e2e_lr
        self.bias_scale = bias_scale
        self.name = f"e2e_icl_diag{'+h2o' if anchor_frac > 0 else ''}{'+bal' if balance_alpha > 0 else ''}"

    def fit(self, engine: TabICLCachedEngine) -> "EndToEndICLRetriever":
        super().fit(engine)
        t_e2e = time.perf_counter()

        for p in engine.clf_.model_.parameters():
            p.requires_grad_(False)

        device = engine.device
        rng = np.random.default_rng(self.seed + 999)

        for vi, view in enumerate(engine.views_):
            E_m = view.R_train_raw.shape[0]
            for e in range(E_m):
                R_tr = view.R_train_raw[e].detach().float()
                y_tr = view.y_train[e].detach()
                N = R_tr.shape[0]
                q_idx_all = _stratified_calibration_indices(y_tr, self.n_cal, seed=self.seed + 77 + vi * 31 + e)
                q_pool = q_idx_all.cpu().numpy()

                adapter = self.adapters_[(vi, e)]
                adapter.train()
                opt = torch.optim.AdamW(adapter.parameters(), lr=self.e2e_lr, weight_decay=2e-2)

                M = min(self.e2e_candidates, N - 1)
                for _ in range(self.e2e_steps):
                    batch_np = rng.choice(q_pool, size=min(self.e2e_batch_size, len(q_pool)), replace=False)
                    b_idx = torch.from_numpy(batch_np).long().to(device)
                    R_b = R_tr[b_idx]
                    y_b = y_tr[b_idx]

                    opt.zero_grad()
                    all_scores = adapter.scores(R_b, R_tr)
                    arange_b = torch.arange(len(b_idx), device=device)
                    all_scores[arange_b, b_idx] = float("-inf")

                    with torch.no_grad():
                        cand_idx = torch.topk(all_scores, k=M, dim=-1).indices
                    cand_scores = torch.gather(all_scores, dim=1, index=cand_idx)
                    attn_bias = self.bias_scale * F.log_softmax(cand_scores, dim=-1)

                    logits = engine.forward_icl_with_attn_bias(
                        view_idx=vi,
                        est_idx=e,
                        R_query=R_b,
                        attn_bias=attn_bias,
                        candidate_indices=cand_idx,
                    )
                    loss = F.cross_entropy(logits / engine.softmax_temperature, y_b)
                    loss.backward()
                    opt.step()

                adapter.eval()
                with torch.no_grad():
                    self.cached_keys_[(vi, e)] = adapter.encode_k(R_tr)

        e2e_s = time.perf_counter() - t_e2e
        self.fit_time_s_ += e2e_s
        self.fit_stats_["e2e_time_s"] = e2e_s
        self.fit_stats_["fit_time_s"] = self.fit_time_s_
        return self
