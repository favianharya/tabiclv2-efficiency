from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from tabicl import TabICLClassifier
from tabicl._model.kv_cache import KVCache, KVCacheEntry, TabICLCache


@dataclass
class ViewCache:
    """Per-normalization-method cached tensors for TabICLv2."""

    norm_method: str
    col_cache: KVCache
    R_train_raw: Tensor  # (E_m, N_train, D) BEFORE y_encoder
    R_train_labeled: Tensor  # (E_m, N_train, D) AFTER y_encoder
    y_train: Tensor  # (E_m, N_train) int64 (class-shuffled labels per view)
    icl_cache: Optional[KVCache] = None  # Each layer: key/val (E_m, nhead, N_train, head_dim)
    class_shuffles: List[np.ndarray] = field(default_factory=list)


class TabICLCachedEngine:
    """Clean research engine wrapping a frozen TabICLv2 classifier.

    Exposes:
      1. Raw `TFrow` representations (BEFORE `y_encoder`) for accurate similarity retrieval.
      2. Labeled `TFrow` representations (AFTER `y_encoder`) for Repr-Slice Stage 3.
      3. Full 12-layer `TFicl` KV cache for Full-KV baseline, Localized KV-Slice (O(L*Q*k)),
         oracle attention extraction, and differentiable end-to-end retriever training.
    """

    def __init__(
        self,
        n_estimators: int = 4,
        device: str = "cpu",
        random_state: int = 42,
        softmax_temperature: float = 0.9,
        average_logits: bool = True,
        build_icl_kv_cache: bool = True,
        batch_size: Optional[int] = 8,
    ):
        self.n_estimators = n_estimators
        self.device = torch.device(device)
        self.random_state = random_state
        self.softmax_temperature = softmax_temperature
        self.average_logits = average_logits
        self.build_icl_kv_cache = build_icl_kv_cache
        self.batch_size = batch_size

        self.clf_: Optional[TabICLClassifier] = None
        self.views_: List[ViewCache] = []
        self.n_classes_: int = 0
        self.n_train_: int = 0
        self.embed_dim_: int = 0
        self.fit_timings_: Dict[str, float] = {}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "TabICLCachedEngine":
        t0 = time.perf_counter()
        self.clf_ = TabICLClassifier(
            n_estimators=self.n_estimators,
            kv_cache=False,
            allow_auto_download=False,
            device=self.device,
            use_amp=False,
            offload_mode=False,
            softmax_temperature=self.softmax_temperature,
            average_logits=self.average_logits,
            batch_size=self.batch_size,
            random_state=self.random_state,
        )
        self.clf_.fit(X_train, y_train)
        t_setup = time.perf_counter() - t0

        self.n_classes_ = self.clf_.n_classes_
        self.n_train_ = X_train.shape[0]
        model = self.clf_.model_
        model.eval()
        inf_cfg = self.clf_.inference_config_

        train_data = self.clf_.ensemble_generator_.transform(X=None, mode="train")
        self.views_ = []

        t_stage12 = 0.0
        t_stage3_kv = 0.0

        for norm_method, (Xs, ys) in train_data.items():
            shuffles = list(self.clf_.ensemble_generator_.class_shuffles_[norm_method])
            X_t = torch.from_numpy(Xs).float().to(self.device)
            y_t = torch.from_numpy(ys).long().to(self.device)

            # Stages 1 & 2: ColEmbedding (storing col_cache) -> RowInteraction
            t_a = time.perf_counter()
            col_cache = KVCache()
            with torch.no_grad():
                col_emb = model.col_embedder.forward_with_cache(
                    X_t,
                    col_cache=col_cache,
                    y_train=y_t.float(),
                    use_cache=False,
                    store_cache=True,
                    mgr_config=inf_cfg.COL_CONFIG,
                )
                R_raw = model.row_interactor(col_emb, mgr_config=inf_cfg.ROW_CONFIG)
                R_raw = R_raw.to(self.device)
                # Labeled representations for Stage 3
                Ry = model.icl_predictor.y_encoder(y_t.float())
                R_labeled = R_raw + Ry
            t_stage12 += time.perf_counter() - t_a

            icl_cache = None
            if self.build_icl_kv_cache:
                t_b = time.perf_counter()
                icl_cache = KVCache()
                with torch.no_grad():
                    model.icl_predictor.tf_icl.forward_with_cache(
                        R_labeled,
                        icl_cache=icl_cache,
                        train_size=self.n_train_,
                        use_cache=False,
                        store_cache=True,
                    )
                t_stage3_kv += time.perf_counter() - t_b

            self.embed_dim_ = R_raw.shape[-1]
            self.views_.append(
                ViewCache(
                    norm_method=norm_method,
                    col_cache=col_cache,
                    R_train_raw=R_raw,
                    R_train_labeled=R_labeled,
                    y_train=y_t,
                    icl_cache=icl_cache,
                    class_shuffles=shuffles,
                )
            )

        self.fit_timings_ = {
            "setup_s": t_setup,
            "stage12_cache_s": t_stage12,
            "stage3_kv_cache_s": t_stage3_kv,
            "total_fit_s": time.perf_counter() - t0,
        }
        return self

    def cache_memory_mb(self) -> Dict[str, float]:
        """Measure memory usage of raw repr cache vs full ICL KV cache."""
        repr_bytes = 0
        col_bytes = 0
        icl_kv_bytes = 0
        for v in self.views_:
            repr_bytes += v.R_train_raw.numel() * v.R_train_raw.element_size()
            repr_bytes += v.R_train_labeled.numel() * v.R_train_labeled.element_size()
            for entry in v.col_cache.kv.values():
                if entry.is_valid():
                    col_bytes += entry.key.numel() * entry.key.element_size()
                    col_bytes += entry.value.numel() * entry.value.element_size()
            if v.icl_cache is not None:
                for entry in v.icl_cache.kv.values():
                    if entry.is_valid():
                        icl_kv_bytes += entry.key.numel() * entry.key.element_size()
                        icl_kv_bytes += entry.value.numel() * entry.value.element_size()
        return {
            "col_cache_mb": col_bytes / (1024**2),
            "repr_cache_mb": repr_bytes / (1024**2),
            "icl_kv_cache_mb": icl_kv_bytes / (1024**2),
        }

    def encode_test(self, X_test: np.ndarray) -> List[Tensor]:
        """Run cached Stages 1 & 2 on X_test, returning raw TFrow embeddings per view."""
        X_num = self.clf_.X_encoder_.transform(X_test)
        test_data = self.clf_.ensemble_generator_.transform(X_num, mode="test")
        model = self.clf_.model_
        inf_cfg = self.clf_.inference_config_

        R_test_list: List[Tensor] = []
        with torch.no_grad():
            for view in self.views_:
                (Xs_test,) = test_data[view.norm_method]
                X_t = torch.from_numpy(Xs_test).float().to(self.device)
                col_emb = model.col_embedder.forward_with_cache(
                    X_t,
                    col_cache=view.col_cache,
                    y_train=None,
                    use_cache=True,
                    store_cache=False,
                    mgr_config=inf_cfg.COL_CONFIG,
                )
                R_test = model.row_interactor(col_emb, mgr_config=inf_cfg.ROW_CONFIG)
                R_test_list.append(R_test.to(self.device))
        return R_test_list

    def aggregate_view_logits(self, view_logits_list: List[Tensor]) -> np.ndarray:
        """Un-shuffle class permutations and aggregate ensemble logits to probabilities."""
        all_outputs = []
        all_shuffles = []
        for view, logits in zip(self.views_, view_logits_list):
            # logits: (E_m, Q, C)
            if not self.average_logits:
                out = torch.softmax(logits / self.softmax_temperature, dim=-1)
            else:
                out = logits
            all_outputs.append(out.float().cpu().numpy())
            all_shuffles.extend(view.class_shuffles)

        outputs = np.concatenate(all_outputs, axis=0)  # (E_total, Q, C)
        avg = np.zeros_like(outputs[0])
        for i, shuffle in enumerate(all_shuffles):
            avg += outputs[i][..., shuffle]
        avg /= len(all_shuffles)

        if self.average_logits:
            scaled = avg / self.softmax_temperature
            scaled = scaled - scaled.max(axis=-1, keepdims=True)
            exp_s = np.exp(scaled)
            probs = exp_s / exp_s.sum(axis=-1, keepdims=True)
        else:
            probs = avg / avg.sum(axis=-1, keepdims=True)
        return probs

    def _decode_icl_output(self, src: Tensor) -> Tensor:
        icl = self.clf_.model_.icl_predictor
        if icl.norm_first:
            src = icl.ln(src)
        return icl.decoder(src)[..., : self.n_classes_]

    def predict_full_kv_from_repr(self, R_test_list: List[Tensor]) -> Tuple[np.ndarray, List[Tensor]]:
        """Exact Full TabICLv2 Stage 3 using precomputed icl_cache (O(L * Q * N_train))."""
        tf_icl = self.clf_.model_.icl_predictor.tf_icl
        view_logits = []
        with torch.no_grad():
            for view, R_test in zip(self.views_, R_test_list):
                assert view.icl_cache is not None, "icl_cache not built"
                src = tf_icl.forward_with_cache(
                    R_test,
                    icl_cache=view.icl_cache,
                    train_size=None,
                    use_cache=True,
                    store_cache=False,
                )
                logits = self._decode_icl_output(src)
                view_logits.append(logits)
        return self.aggregate_view_logits(view_logits), view_logits

    def predict_full_kv(self, X_test: np.ndarray) -> np.ndarray:
        R_test_list = self.encode_test(X_test)
        probs, _ = self.predict_full_kv_from_repr(R_test_list)
        return probs

    def predict_repr_slice_from_repr(
        self,
        R_test_list: List[Tensor],
        indices_per_view: List[Tensor],
        query_chunk_size: int = 32,
    ) -> Tuple[np.ndarray, List[Tensor]]:
        """Localized TabICLv2 style Stage 3: runs full tf_icl on (k + 1) tokens per query.

        Parameters
        ----------
        R_test_list : list of Tensor, each (E_m, Q, D)
        indices_per_view : list of LongTensor, each (E_m, Q, k)
        """
        tf_icl = self.clf_.model_.icl_predictor.tf_icl
        view_logits = []

        with torch.no_grad():
            for view, R_test, idx_view in zip(self.views_, R_test_list, indices_per_view):
                E_m, Q, D = R_test.shape
                k = idx_view.shape[-1]
                out_e = torch.empty((E_m, Q, self.n_classes_), device=self.device, dtype=R_test.dtype)

                for e in range(E_m):
                    R_tr = view.R_train_labeled[e]  # (N_train, D)
                    R_te = R_test[e]  # (Q, D)
                    idx_e = idx_view[e].to(self.device)  # (Q, k)

                    for start in range(0, Q, query_chunk_size):
                        end = min(start + query_chunk_size, Q)
                        idx_c = idx_e[start:end]  # (q_c, k)
                        ctx = R_tr[idx_c]  # (q_c, k, D)
                        qry = R_te[start:end].unsqueeze(1)  # (q_c, 1, D)
                        seq = torch.cat([ctx, qry], dim=1)  # (q_c, k + 1, D)
                        src = tf_icl(seq, train_size=k)  # (q_c, k + 1, D)
                        logits_c = self._decode_icl_output(src[:, k, :])  # (q_c, C)
                        out_e[e, start:end] = logits_c

                view_logits.append(out_e)

        return self.aggregate_view_logits(view_logits), view_logits

    def predict_kv_slice_from_repr(
        self,
        R_test_list: List[Tensor],
        indices_per_view: List[Tensor],
        query_chunk_size: int = 64,
        ssmax_override_n: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[Tensor]]:
        """Localized KV-Slice Stage 3: O(L * Q * k) query-only cross-attention over gathered K/V!

        Each cached training K/V vector already incorporates full global training context
        from `fit()`, and each test query attends strictly to its top-k retrieved K/V entries.
        """
        tf_icl = self.clf_.model_.icl_predictor.tf_icl
        view_logits = []

        with torch.no_grad():
            for view, R_test, idx_view in zip(self.views_, R_test_list, indices_per_view):
                assert view.icl_cache is not None, "icl_cache not built"
                E_m, Q, D = R_test.shape
                out_e = torch.empty((E_m, Q, self.n_classes_), device=self.device, dtype=R_test.dtype)

                for e in range(E_m):
                    R_te = R_test[e]  # (Q, D)
                    idx_e = idx_view[e].to(self.device)  # (Q, k)

                    for start in range(0, Q, query_chunk_size):
                        end = min(start + query_chunk_size, Q)
                        idx_c = idx_e[start:end]  # (q_c, k)
                        out = R_te[start:end].unsqueeze(1)  # (q_c, 1, D)

                        for layer_idx, block in enumerate(tf_icl.blocks):
                            entry = view.icl_cache.kv[layer_idx]
                            # entry.key: (E_m, nhead, N_train, head_dim)
                            K_e = entry.key[e]  # (nhead, N_train, head_dim)
                            V_e = entry.value[e]
                            # Gather along N_train -> (q_c, nhead, k, head_dim)
                            K_sub = K_e[:, idx_c, :].permute(1, 0, 2, 3).contiguous()
                            V_sub = V_e[:, idx_c, :].permute(1, 0, 2, 3).contiguous()
                            out = block(
                                q=out,
                                rope=tf_icl.rope,
                                cached_kv=KVCacheEntry(key=K_sub, value=V_sub),
                            )
                        out_e[e, start:end] = self._decode_icl_output(out.squeeze(1))

                view_logits.append(out_e)

        return self.aggregate_view_logits(view_logits), view_logits

    def extract_oracle_attention(
        self,
        view_idx: int,
        est_idx: int,
        query_indices: Tensor,
        layer_indices: Optional[List[int]] = None,
        exclude_self: bool = True,
    ) -> Tensor:
        """Extract frozen TabICLv2 Stage-3 QASSMax cross-attention mass over all training rows.

        Runs a forward-only pass through frozen `tf_icl` blocks for calibration queries
        (drawn from `R_train_raw`), returning the averaged attention probability distribution
        over all `N_train` keys: shape `(len(query_indices), N_train)`.
        """
        view = self.views_[view_idx]
        assert view.icl_cache is not None, "icl_cache required for oracle attention extraction"
        tf_icl = self.clf_.model_.icl_predictor.tf_icl
        num_layers = len(tf_icl.blocks)
        if layer_indices is None:
            # Focus on middle-to-upper ICL layers where class-discriminative lookup peaks
            layer_indices = list(range(num_layers // 2, num_layers))

        q_idx = query_indices.to(self.device)
        Q = q_idx.shape[0]
        N = self.n_train_
        out = view.R_train_raw[est_idx, q_idx].unsqueeze(0)  # (1, Q, D)

        attn_accum = torch.zeros((Q, N), device=self.device, dtype=torch.float32)
        n_accum = 0

        with torch.no_grad():
            for layer_idx, block in enumerate(tf_icl.blocks):
                entry = view.icl_cache.kv[layer_idx]
                K_e = entry.key[est_idx : est_idx + 1]  # (1, nhead, N, head_dim)
                V_e = entry.value[est_idx : est_idx + 1]

                if layer_idx in layer_indices:
                    # Compute exact QASSMax attention probabilities matching MultiheadAttention
                    q_in = block.norm1(out) if block.norm_first else out
                    attn_mod = block.attn
                    D = q_in.shape[-1]
                    nhead = attn_mod.num_heads
                    head_dim = D // nhead
                    q_proj = F.linear(q_in, attn_mod.in_proj_weight[:D], attn_mod.in_proj_bias[:D])
                    q_proj = q_proj.view(1, Q, nhead, head_dim).transpose(1, 2)  # (1, nhead, Q, head_dim)
                    if attn_mod.ssmax_layer is not None:
                        q_proj = attn_mod.ssmax_layer(q_proj, N)
                    scores = torch.matmul(q_proj, K_e.transpose(-2, -1)) / (head_dim**0.5)  # (1, nhead, Q, N)
                    if exclude_self:
                        arange_q = torch.arange(Q, device=self.device)
                        scores[0, :, arange_q, q_idx] = float("-inf")
                    probs = torch.softmax(scores, dim=-1).mean(dim=1).squeeze(0)  # (Q, N)
                    attn_accum += probs.float()
                    n_accum += 1

                # Advance hidden state with self-exclusion mask so calibration queries don't copy own label
                if exclude_self:
                    # Mask out self in cross-attention during calibration pass
                    mask = torch.zeros((1, 1, Q, N), device=self.device, dtype=out.dtype)
                    arange_q = torch.arange(Q, device=self.device)
                    mask[0, 0, arange_q, q_idx] = float("-inf")
                    out = _block_forward_with_mask(block, out, K_e, V_e, mask)
                else:
                    out = block(q=out, rope=tf_icl.rope, cached_kv=KVCacheEntry(key=K_e, value=V_e))

        return attn_accum / max(n_accum, 1)

    def forward_icl_with_attn_bias(
        self,
        view_idx: int,
        est_idx: int,
        R_query: Tensor,
        attn_bias: Tensor,
        candidate_indices: Optional[Tensor] = None,
    ) -> Tensor:
        """Differentiable Stage 3 forward with additive float attention bias (Q, M).

        Frozen `tf_icl` weights, gradients flow cleanly through `attn_bias` back into
        a learned retriever network!
        """
        view = self.views_[view_idx]
        assert view.icl_cache is not None
        tf_icl = self.clf_.model_.icl_predictor.tf_icl
        Q = R_query.shape[0]

        if candidate_indices is None:
            # All N_train keys shared across queries: out shape (1, Q, D), bias (1, 1, Q, N)
            out = R_query.unsqueeze(0)
            mask = attn_bias.unsqueeze(0).unsqueeze(0)  # (1, 1, Q, N)
            for layer_idx, block in enumerate(tf_icl.blocks):
                entry = view.icl_cache.kv[layer_idx]
                K_e = entry.key[est_idx : est_idx + 1]
                V_e = entry.value[est_idx : est_idx + 1]
                out = _block_forward_with_mask(block, out, K_e, V_e, mask)
            return self._decode_icl_output(out.squeeze(0))
        else:
            # Per-query candidate set (Q, M): out shape (Q, 1, D), bias (Q, 1, 1, M)
            out = R_query.unsqueeze(1)
            mask = attn_bias.unsqueeze(1).unsqueeze(2)  # (Q, 1, 1, M)
            for layer_idx, block in enumerate(tf_icl.blocks):
                entry = view.icl_cache.kv[layer_idx]
                K_e = entry.key[est_idx]  # (nhead, N, head_dim)
                V_e = entry.value[est_idx]
                K_sub = K_e[:, candidate_indices, :].permute(1, 0, 2, 3).contiguous()
                V_sub = V_e[:, candidate_indices, :].permute(1, 0, 2, 3).contiguous()
                out = _block_forward_with_mask(block, out, K_sub, V_sub, mask)
            return self._decode_icl_output(out.squeeze(1))


def _block_forward_with_mask(
    block: torch.nn.Module,
    x: Tensor,
    K: Tensor,
    V: Tensor,
    attn_mask: Tensor,
) -> Tensor:
    """Run a MultiheadAttentionBlock with cached K/V and an explicit float attn_mask."""
    if block.norm_first:
        q_in = block.norm1(x)
        attn_out = _mha_cached_with_mask(block.attn, q_in, K, V, attn_mask)
        x = x + block.dropout1(attn_out)
        x = x + block.dropout2(block.linear2(block.dropout(block.activation(block.linear1(block.norm2(x))))))
    else:
        attn_out = _mha_cached_with_mask(block.attn, x, K, V, attn_mask)
        x = block.norm1(x + block.dropout1(attn_out))
        x = block.norm2(x + block.dropout2(block.linear2(block.dropout(block.activation(block.linear1(x))))))
    return x


def _mha_cached_with_mask(
    attn_mod: torch.nn.Module,
    query: Tensor,
    K: Tensor,
    V: Tensor,
    attn_mask: Tensor,
) -> Tensor:
    """Cached multi-head cross-attention supporting QASSMax + float attn_mask."""
    *batch_shape, tgt_len, D = query.shape
    nhead = attn_mod.num_heads
    head_dim = D // nhead
    src_len = K.shape[-2]

    q = F.linear(query, attn_mod.in_proj_weight[:D], attn_mod.in_proj_bias[:D])
    q = q.view(*batch_shape, tgt_len, nhead, head_dim).transpose(-3, -2)

    q_flat = q.reshape(-1, nhead, tgt_len, head_dim)
    k_flat = K.reshape(-1, nhead, src_len, head_dim)
    v_flat = V.reshape(-1, nhead, src_len, head_dim)
    mask_flat = attn_mask.reshape(-1, attn_mask.shape[-3], tgt_len, src_len)

    if attn_mod.ssmax_layer is not None:
        q_flat = attn_mod.ssmax_layer(q_flat, src_len)

    out = F.scaled_dot_product_attention(q_flat, k_flat, v_flat, attn_mask=mask_flat, dropout_p=0.0)
    out = out.view(*batch_shape, nhead, tgt_len, head_dim).transpose(-3, -2).reshape(*batch_shape, tgt_len, D)
    return F.linear(out, attn_mod.out_proj.weight, attn_mod.out_proj.bias)
