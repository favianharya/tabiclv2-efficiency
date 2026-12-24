from __future__ import annotations

import numpy as np
import torch

from tabicl import TabICLClassifier
from tabicl_eff.engine import TabICLCachedEngine
from tabicl_eff.learned import AttentionDistilledRetriever
from tabicl_eff.retrievers import (
    ClassBalancedCosineRetriever,
    DiversityMMRRetriever,
    StaticCosineRetriever,
    predict_dynamic_k,
)


def test_engine_matches_official_tabicl():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((120, 10)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int64)
    X_tr, y_tr, X_te = X[:90], y[:90], X[90:]

    ref = TabICLClassifier(
        n_estimators=2,
        kv_cache="kv",
        allow_auto_download=False,
        device="cpu",
        use_amp=False,
        offload_mode=False,
        random_state=42,
    ).fit(X_tr, y_tr)
    p_ref = ref.predict_proba(X_te)

    eng = TabICLCachedEngine(n_estimators=2, device="cpu", random_state=42).fit(X_tr, y_tr)
    R_te = eng.encode_test(X_te)
    p_full, _ = eng.predict_full_kv_from_repr(R_te)
    assert np.max(np.abs(p_full - p_ref)) < 1e-5

    all_idx = [
        torch.arange(len(X_tr)).view(1, 1, -1).expand(v.R_train_raw.shape[0], len(X_te), len(X_tr))
        for v in eng.views_
    ]
    p_kv_all, _ = eng.predict_kv_slice_from_repr(R_te, all_idx)
    p_repr_all, _ = eng.predict_repr_slice_from_repr(R_te, all_idx, query_chunk_size=16)
    assert np.max(np.abs(p_kv_all - p_full)) < 1e-5
    assert np.max(np.abs(p_repr_all - p_full)) < 1e-5


def test_retrievers_shapes_and_uniqueness():
    rng = np.random.default_rng(11)
    X = rng.standard_normal((140, 12)).astype(np.float32)
    y = (rng.uniform(size=140) < 0.15).astype(np.int64)
    eng = TabICLCachedEngine(n_estimators=2, device="cpu", random_state=42).fit(X[:110], y[:110])
    R_te = eng.encode_test(X[110:])

    k = 24
    for ret in [
        StaticCosineRetriever(),
        ClassBalancedCosineRetriever(balance_alpha=0.4),
        DiversityMMRRetriever(lambda_rel=0.7, balance_alpha=0.3),
        AttentionDistilledRetriever(n_cal=60, steps=20, layer_mode="all"),
    ]:
        ret.fit(eng)
        idx_list = ret.retrieve(eng, R_te, k=k)
        for idx in idx_list:
            assert idx.shape[-2:] == (30, k)
            # Check no duplicate indices in any retrieved context
            for row in idx.reshape(-1, k):
                assert len(torch.unique(row)) == k

    # Class-balanced should include minority class in every query
    bal = ClassBalancedCosineRetriever(balance_alpha=0.4)
    idx_bal = bal.retrieve(eng, R_te, k=k)
    for view, idx in zip(eng.views_, idx_bal):
        for e in range(idx.shape[0]):
            y_ctx = view.y_train[e][idx[e]]
            for q in range(y_ctx.shape[0]):
                assert len(torch.unique(y_ctx[q])) == 2

    dyn = predict_dynamic_k(eng, StaticCosineRetriever(), R_te, k_small=16, k_large=64, entropy_threshold=0.4)
    assert dyn.probs.shape == (30, 2)
    assert 16.0 <= dyn.effective_k <= 80.0
