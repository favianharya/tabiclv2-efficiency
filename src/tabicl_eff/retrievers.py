from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .engine import TabICLCachedEngine, ViewCache


def _cosine_sim_matrix(R_query: Tensor, R_train: Tensor) -> Tensor:
    """Pairwise cosine similarity: (Q, D) x (N, D) -> (Q, N)."""
    q_norm = F.normalize(R_query.float(), p=2, dim=-1)
    t_norm = F.normalize(R_train.float(), p=2, dim=-1)
    return torch.matmul(q_norm, t_norm.transpose(-2, -1))


def select_random(R_train: Tensor, y_train: Tensor, R_query: Tensor, k: int, seed: int = 42) -> Tensor:
    """Baseline: uniform random subset of size k per query."""
    Q = R_query.shape[0]
    N = R_train.shape[0]
    k = min(k, N)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Independent random subsets per query via random scores
    scores = torch.rand((Q, N), generator=gen)
    return torch.topk(scores, k=k, dim=-1).indices.to(R_train.device)


def select_from_scores_topk(scores: Tensor, k: int) -> Tensor:
    """Standard top-k selection from precomputed (Q, N) similarity scores."""
    N = scores.shape[-1]
    k = min(k, N)
    return torch.topk(scores, k=k, dim=-1, largest=True, sorted=True).indices


def select_from_scores_class_balanced(
    scores: Tensor,
    y_train: Tensor,
    k: int,
    balance_alpha: float = 0.35,
) -> Tensor:
    """Class-balanced retrieval from (Q, N) similarity scores.

    Reserves `floor(k * balance_alpha)` slots equally across all classes (selecting
    each class's top-scoring neighbors per query), then fills remaining slots with
    global top-scoring neighbors (masking out already-picked indices).
    """
    device = scores.device
    Q, N = scores.shape
    k = min(k, N)

    classes = torch.unique(y_train)
    n_classes = len(classes)
    if n_classes <= 1 or balance_alpha <= 0.0:
        return select_from_scores_topk(scores, k)

    k_bal_total = int(round(k * balance_alpha))
    base_quota = max(1, k_bal_total // n_classes)

    selected_chunks: List[Tensor] = []
    remaining_scores = scores.clone()
    total_picked = 0

    for c in classes:
        cls_idx = torch.nonzero(y_train == c, as_tuple=False).squeeze(-1)  # (N_c,)
        quota = min(base_quota, int(cls_idx.numel()), k - total_picked)
        if quota <= 0:
            continue
        cls_scores = scores[:, cls_idx]  # (Q, N_c)
        local_top = torch.topk(cls_scores, k=quota, dim=-1, largest=True).indices  # (Q, quota)
        global_top = cls_idx[local_top]  # (Q, quota)
        selected_chunks.append(global_top)
        # Mask out already-selected indices in remaining_scores
        remaining_scores.scatter_(dim=1, index=global_top, value=float("-inf"))
        total_picked += quota

    rem_k = k - total_picked
    if rem_k > 0:
        rem_idx = torch.topk(remaining_scores, k=rem_k, dim=-1, largest=True).indices
        selected_chunks.append(rem_idx)

    return torch.cat(selected_chunks, dim=-1)


def select_from_scores_mmr(
    scores: Tensor,
    R_train_embed: Tensor,
    k: int,
    lambda_rel: float = 0.7,
    pool_mult: int = 4,
    query_chunk_size: int = 128,
) -> Tensor:
    """Vectorized Maximal Marginal Relevance (MMR) diversity-aware retrieval.

    First narrows to top-M candidates (`M = min(N, max(pool_mult * k, k + 128))`),
    then greedily balances query relevance (`scores`) against redundancy to already
    selected context rows (`max_j sim(cand, selected_j)`).
    """
    device = scores.device
    Q, N = scores.shape
    k = min(k, N)
    M = min(N, max(pool_mult * k, k + 128))

    cand_scores, cand_idx = torch.topk(scores, k=M, dim=-1, largest=True)  # (Q, M)
    R_norm = F.normalize(R_train_embed.float(), p=2, dim=-1)

    out_indices = torch.empty((Q, k), dtype=torch.long, device=device)

    for start in range(0, Q, query_chunk_size):
        end = min(start + query_chunk_size, Q)
        q_c = end - start
        c_idx = cand_idx[start:end]  # (q_c, M)
        c_rel = cand_scores[start:end]  # (q_c, M)

        # Normalize relevance scores to [0, 1] per query so lambda_rel is scale-invariant
        rel_min = c_rel.min(dim=-1, keepdim=True).values
        rel_max = c_rel.max(dim=-1, keepdim=True).values
        c_rel_scaled = (c_rel - rel_min) / (rel_max - rel_min + 1e-6)

        # Pairwise similarity among candidates: (q_c, M, M)
        c_vecs = R_norm[c_idx]  # (q_c, M, D)
        S_cc = torch.bmm(c_vecs, c_vecs.transpose(1, 2))  # (q_c, M, M)

        chosen_mask = torch.zeros((q_c, M), dtype=torch.bool, device=device)
        max_sim_selected = torch.zeros((q_c, M), dtype=torch.float32, device=device)
        arange_q = torch.arange(q_c, device=device)

        # First item: pure max relevance (index 0 since cand_scores is sorted desc)
        pick = torch.zeros(q_c, dtype=torch.long, device=device)
        out_indices[start:end, 0] = c_idx[arange_q, pick]
        chosen_mask[arange_q, pick] = True
        max_sim_selected = S_cc[arange_q, pick, :]  # (q_c, M)

        for step in range(1, k):
            mmr = lambda_rel * c_rel_scaled - (1.0 - lambda_rel) * max_sim_selected
            mmr = mmr.masked_fill(chosen_mask, float("-inf"))
            pick = mmr.argmax(dim=-1)
            out_indices[start:end, step] = c_idx[arange_q, pick]
            chosen_mask[arange_q, pick] = True
            new_sim = S_cc[arange_q, pick, :]
            max_sim_selected = torch.maximum(max_sim_selected, new_sim)

    return out_indices


def select_from_scores_balanced_mmr(
    scores: Tensor,
    R_train_embed: Tensor,
    y_train: Tensor,
    k: int,
    balance_alpha: float = 0.3,
    lambda_rel: float = 0.72,
    pool_mult: int = 4,
) -> Tensor:
    """Combines class-balanced floor with MMR diversity selection for remaining slots."""
    Q, N = scores.shape
    k = min(k, N)
    classes = torch.unique(y_train)
    n_classes = len(classes)
    if n_classes <= 1 or balance_alpha <= 0.0:
        return select_from_scores_mmr(scores, R_train_embed, k, lambda_rel=lambda_rel, pool_mult=pool_mult)

    k_bal_total = int(round(k * balance_alpha))
    base_quota = max(1, k_bal_total // n_classes)

    selected_chunks: List[Tensor] = []
    remaining_scores = scores.clone()
    total_picked = 0

    for c in classes:
        cls_idx = torch.nonzero(y_train == c, as_tuple=False).squeeze(-1)
        quota = min(base_quota, int(cls_idx.numel()), k - total_picked)
        if quota <= 0:
            continue
        cls_scores = scores[:, cls_idx]
        local_top = torch.topk(cls_scores, k=quota, dim=-1, largest=True).indices
        global_top = cls_idx[local_top]
        selected_chunks.append(global_top)
        remaining_scores.scatter_(dim=1, index=global_top, value=float("-inf"))
        total_picked += quota

    rem_k = k - total_picked
    if rem_k > 0:
        rem_idx = select_from_scores_mmr(
            remaining_scores, R_train_embed, rem_k, lambda_rel=lambda_rel, pool_mult=pool_mult
        )
        selected_chunks.append(rem_idx)

    return torch.cat(selected_chunks, dim=-1)


class BaseRetriever:
    """Uniform interface producing per-view context index tensors (E_m, Q, k)."""

    name: str = "base"

    def fit(self, engine: TabICLCachedEngine) -> "BaseRetriever":
        return self

    def score_view(self, view_idx: int, est_idx: int, view: ViewCache, R_query_e: Tensor) -> Tensor:
        """Return (Q, N_train) similarity scores for view_idx, est_idx."""
        return _cosine_sim_matrix(R_query_e, view.R_train_raw[est_idx])

    def embed_train_for_mmr(self, view_idx: int, est_idx: int, view: ViewCache) -> Tensor:
        return view.R_train_raw[est_idx]

    def retrieve(self, engine: TabICLCachedEngine, R_test_list: List[Tensor], k: int) -> List[Tensor]:
        raise NotImplementedError


class RandomRetriever(BaseRetriever):
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.name = "random"

    def retrieve(self, engine: TabICLCachedEngine, R_test_list: List[Tensor], k: int) -> List[Tensor]:
        out = []
        for vi, (view, R_test) in enumerate(zip(engine.views_, R_test_list)):
            E_m = R_test.shape[0]
            idx_e = [
                select_random(view.R_train_raw[e], view.y_train[e], R_test[e], k, seed=self.seed + vi * 100 + e)
                for e in range(E_m)
            ]
            out.append(torch.stack(idx_e, dim=0))
        return out


class StaticCosineRetriever(BaseRetriever):
    """Localized TabICLv2 baseline: static cosine k-NN in raw TFrow space."""

    def __init__(self):
        self.name = "static_cosine"

    def retrieve(self, engine: TabICLCachedEngine, R_test_list: List[Tensor], k: int) -> List[Tensor]:
        out = []
        for vi, (view, R_test) in enumerate(zip(engine.views_, R_test_list)):
            E_m = R_test.shape[0]
            idx_e = []
            for e in range(E_m):
                scores = self.score_view(vi, e, view, R_test[e])
                idx_e.append(select_from_scores_topk(scores, k))
            out.append(torch.stack(idx_e, dim=0))
        return out


class ClassBalancedCosineRetriever(BaseRetriever):
    """Phase 1A: Class-balanced cosine retrieval preserving minority contrast examples."""

    def __init__(self, balance_alpha: float = 0.35):
        self.balance_alpha = balance_alpha
        self.name = f"balanced_cosine(a={balance_alpha:.2f})"

    def retrieve(self, engine: TabICLCachedEngine, R_test_list: List[Tensor], k: int) -> List[Tensor]:
        out = []
        for vi, (view, R_test) in enumerate(zip(engine.views_, R_test_list)):
            E_m = R_test.shape[0]
            idx_e = []
            for e in range(E_m):
                scores = self.score_view(vi, e, view, R_test[e])
                idx_e.append(
                    select_from_scores_class_balanced(scores, view.y_train[e], k, balance_alpha=self.balance_alpha)
                )
            out.append(torch.stack(idx_e, dim=0))
        return out


class DiversityMMRRetriever(BaseRetriever):
    """Phase 1B: Diversity-aware MMR retrieval eliminating redundant cluster clones."""

    def __init__(self, lambda_rel: float = 0.70, balance_alpha: float = 0.0, pool_mult: int = 4):
        self.lambda_rel = lambda_rel
        self.balance_alpha = balance_alpha
        self.pool_mult = pool_mult
        if balance_alpha > 0:
            self.name = f"balanced_mmr(a={balance_alpha:.2f},lam={lambda_rel:.2f})"
        else:
            self.name = f"mmr(lam={lambda_rel:.2f})"

    def retrieve(self, engine: TabICLCachedEngine, R_test_list: List[Tensor], k: int) -> List[Tensor]:
        out = []
        for vi, (view, R_test) in enumerate(zip(engine.views_, R_test_list)):
            E_m = R_test.shape[0]
            idx_e = []
            for e in range(E_m):
                scores = self.score_view(vi, e, view, R_test[e])
                emb = self.embed_train_for_mmr(vi, e, view)
                if self.balance_alpha > 0:
                    idx_e.append(
                        select_from_scores_balanced_mmr(
                            scores,
                            emb,
                            view.y_train[e],
                            k,
                            balance_alpha=self.balance_alpha,
                            lambda_rel=self.lambda_rel,
                            pool_mult=self.pool_mult,
                        )
                    )
                else:
                    idx_e.append(
                        select_from_scores_mmr(
                            scores, emb, k, lambda_rel=self.lambda_rel, pool_mult=self.pool_mult
                        )
                    )
            out.append(torch.stack(idx_e, dim=0))
        return out


@dataclass
class DynamicKResult:
    probs: np.ndarray
    effective_k: float
    escalation_rate: float
    escalated_mask: np.ndarray


def predict_dynamic_k(
    engine: TabICLCachedEngine,
    retriever: BaseRetriever,
    R_test_list: List[Tensor],
    k_small: int = 32,
    k_large: int = 256,
    entropy_threshold: float = 0.35,
    mode: str = "kv_slice",
    escalate_to_full_kv: bool = False,
) -> DynamicKResult:
    """Phase 1C: Confidence-Adaptive Dynamic-k two-stage inference.

    1. Run fast Stage-A prediction with tiny context `k_small` for all Q queries.
    2. Compute normalized predictive entropy H(p_q) / log(C) in [0, 1].
    3. Escalate ONLY uncertain queries (H_norm > entropy_threshold) to `k_large`
       (or full KV cache when `escalate_to_full_kv=True`).
    """
    Q = R_test_list[0].shape[1]
    C = engine.n_classes_

    idx_small = retriever.retrieve(engine, R_test_list, k=k_small)
    if mode == "kv_slice":
        probs_a, _ = engine.predict_kv_slice_from_repr(R_test_list, idx_small)
    elif mode == "repr_slice":
        probs_a, _ = engine.predict_repr_slice_from_repr(R_test_list, idx_small)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Normalized entropy in [0, 1]
    p_clip = np.clip(probs_a, 1e-8, 1.0)
    ent = -(p_clip * np.log(p_clip)).sum(axis=-1) / np.log(max(C, 2))
    esc_mask = ent > entropy_threshold
    n_esc = int(esc_mask.sum())
    esc_rate = n_esc / max(Q, 1)

    probs_final = probs_a.copy()
    if n_esc > 0:
        esc_idx_np = np.nonzero(esc_mask)[0]
        esc_idx_t = torch.from_numpy(esc_idx_np).long().to(engine.device)
        R_esc = [R[:, esc_idx_t, :] for R in R_test_list]

        if escalate_to_full_kv:
            probs_b, _ = engine.predict_full_kv_from_repr(R_esc)
            k_b = engine.n_train_
        else:
            idx_large = retriever.retrieve(engine, R_esc, k=k_large)
            if mode == "kv_slice":
                probs_b, _ = engine.predict_kv_slice_from_repr(R_esc, idx_large)
            else:
                probs_b, _ = engine.predict_repr_slice_from_repr(R_esc, idx_large)
            k_b = min(k_large, engine.n_train_)

        probs_final[esc_idx_np] = probs_b
    else:
        k_b = engine.n_train_ if escalate_to_full_kv else min(k_large, engine.n_train_)

    eff_k = float(k_small) + esc_rate * float(k_b)
    return DynamicKResult(
        probs=probs_final,
        effective_k=eff_k,
        escalation_rate=esc_rate,
        escalated_mask=esc_mask,
    )
