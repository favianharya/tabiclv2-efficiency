from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.model_selection import train_test_split


@dataclass
class TabularDataset:
    name: str
    description: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    regime: str  # "real", "noisy_subspace", "imbalanced", "clustered", "mixed_difficulty"


def _make_noisy_subspace(
    n_train: int = 2500, n_test: int = 500, n_informative: int = 6, n_noise: int = 34, seed: int = 42
) -> TabularDataset:
    """High-dimensional table where 85% of columns are correlated distractors.

    Static isotropic cosine in raw TFrow is heavily diluted by the 34 distractor columns,
    while Stage-3 TFicl attention focuses on the 6 truly predictive features.
    """
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    X_inf = rng.standard_normal((n_total, n_informative))
    # Correlated multi-cluster distractors (high variance & structured, so TFrow encodes them strongly!)
    z_latent = rng.standard_normal((n_total, 5))
    W_dist = rng.standard_normal((5, n_noise)) * 1.5
    X_noise = z_latent @ W_dist + rng.standard_normal((n_total, n_noise)) * 0.5
    X = np.hstack([X_inf, X_noise]).astype(np.float32)

    # Nonlinear decision boundary depending strictly on X_inf
    logits = (
        1.6 * (X_inf[:, 0] * X_inf[:, 1])
        + 1.3 * np.sin(1.5 * X_inf[:, 2])
        - 1.1 * (X_inf[:, 3] ** 2 - 1.0)
        + 0.9 * X_inf[:, 4]
        - 0.8 * np.abs(X_inf[:, 5])
    )
    probs = 1.0 / (1.0 + np.exp(-logits * 1.3))
    y = (rng.uniform(size=n_total) < probs).astype(np.int64)

    # Permute columns so informative ones are scattered
    perm = rng.permutation(X.shape[1])
    X = X[:, perm]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=n_test, stratify=y, random_state=seed)
    return TabularDataset(
        name="noisy_subspace",
        description=f"Nonlinear target on {n_informative} features + {n_noise} correlated distractors ({n_train} tr / {n_test} te)",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        regime="noisy_subspace",
    )


def _make_imbalanced_fraud(n_train: int = 3000, n_test: int = 600, pos_rate: float = 0.03, seed: int = 43) -> TabularDataset:
    """Severely imbalanced (3% positive) multimodal fraud-like dataset.

    Tests whether static k-NN starves rare positive examples in local contexts.
    """
    n_total = n_train + n_test
    X, y = make_classification(
        n_samples=n_total,
        n_features=24,
        n_informative=10,
        n_redundant=6,
        n_clusters_per_class=3,
        weights=[1.0 - pos_rate, pos_rate],
        class_sep=1.1,
        flip_y=0.01,
        random_state=seed,
    )
    X = X.astype(np.float32)
    y = y.astype(np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=n_test, stratify=y, random_state=seed)
    return TabularDataset(
        name="imbalanced_fraud",
        description=f"3% minority fraud-like multimodal classification, 24 features ({n_train} tr / {n_test} te)",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        regime="imbalanced",
    )


def _make_clustered_redundant(n_train: int = 2500, n_test: int = 500, seed: int = 44) -> TabularDataset:
    """Heavily clustered / near-duplicate training regions with a nonlinear boundary.

    Tests whether MMR diversity retrieval avoids filling all k slots with redundant clones.
    """
    rng = np.random.default_rng(seed)
    n_protos = 250
    d = 18
    protos = rng.standard_normal((n_protos, d))
    # Uneven cluster popularity (Zipf-like near-duplicates in train)
    weights = 1.0 / (np.arange(1, n_protos + 1) ** 1.15)
    weights /= weights.sum()

    tr_assign = rng.choice(n_protos, size=n_train, p=weights)
    X_tr = (protos[tr_assign] + rng.standard_normal((n_train, d)) * 0.18).astype(np.float32)
    # Test is uniformly sampled across the feature manifold
    te_assign = rng.choice(n_protos, size=n_test)
    X_te = (protos[te_assign] + rng.standard_normal((n_test, d)) * 0.35).astype(np.float32)

    def label_fn(X: np.ndarray) -> np.ndarray:
        score = (
            1.4 * X[:, 0] * X[:, 1]
            - 1.2 * X[:, 2] * X[:, 3]
            + 0.9 * np.cos(X[:, 4])
            + 0.8 * X[:, 5]
            - 0.7 * X[:, 6]
        )
        probs = 1.0 / (1.0 + np.exp(-score * 1.4))
        return (rng.uniform(size=len(X)) < probs).astype(np.int64)

    y_tr = label_fn(X_tr)
    y_te = label_fn(X_te)
    return TabularDataset(
        name="clustered_redundant",
        description=f"Zipf-clustered near-duplicate train rows, 18 features ({n_train} tr / {n_test} te)",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        regime="clustered",
    )


def _make_mixed_difficulty(n_train: int = 2500, n_test: int = 500, seed: int = 45) -> TabularDataset:
    """75% easy linearly-separable rows + 25% hard nonlinear XOR-like boundary rows.

    Ideal testbed for Confidence-Adaptive Dynamic-k retrieval.
    """
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    d = 20
    X = rng.standard_normal((n_total, d)).astype(np.float32)
    is_hard = rng.uniform(size=n_total) < 0.25

    y = np.zeros(n_total, dtype=np.int64)
    # Easy regime: clean linear separation on X[:, 0] + X[:, 1]
    easy_mask = ~is_hard
    X[easy_mask, 0] += np.where(rng.uniform(size=easy_mask.sum()) < 0.5, 2.2, -2.2)
    easy_score = 2.0 * X[easy_mask, 0] + 0.8 * X[easy_mask, 1]
    y[easy_mask] = (easy_score > 0).astype(np.int64)

    # Hard regime: near origin in (X0, X1), label determined by XOR on X[:, 2:6]
    X[is_hard, 0] *= 0.25
    X[is_hard, 1] *= 0.25
    hard_score = 2.0 * (X[is_hard, 2] * X[is_hard, 3]) + 1.5 * (X[is_hard, 4] * X[is_hard, 5])
    probs_hard = 1.0 / (1.0 + np.exp(-hard_score))
    y[is_hard] = (rng.uniform(size=is_hard.sum()) < probs_hard).astype(np.int64)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=n_test, stratify=y, random_state=seed)
    return TabularDataset(
        name="mixed_difficulty",
        description=f"75% easy linear + 25% hard XOR boundary, 20 features ({n_train} tr / {n_test} te)",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        regime="mixed_difficulty",
    )


def _load_real_digits(seed: int = 42) -> TabularDataset:
    data = load_digits()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    return TabularDataset(
        name="real_digits_10c",
        description=f"Real UCI Digits 10-class, 64 features ({len(X_tr)} tr / {len(X_te)} te)",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        regime="real",
    )


def _make_multiclass_longtail(n_train: int = 2500, n_test: int = 500, seed: int = 46) -> TabularDataset:
    """6-class long-tail imbalanced dataset (42% down to 3%)."""
    n_total = n_train + n_test
    X, y = make_classification(
        n_samples=n_total,
        n_features=25,
        n_informative=12,
        n_redundant=5,
        n_classes=6,
        n_clusters_per_class=2,
        weights=[0.42, 0.25, 0.14, 0.09, 0.06, 0.04],
        class_sep=1.2,
        random_state=seed,
    )
    X = X.astype(np.float32)
    y = y.astype(np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=n_test, stratify=y, random_state=seed)
    return TabularDataset(
        name="multiclass_longtail",
        description=f"6-class long-tail (42%..4%), 25 features ({n_train} tr / {n_test} te)",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        regime="imbalanced",
    )


def load_benchmark_suite(selected: List[str] | None = None) -> List[TabularDataset]:
    builders = {
        "real_digits_10c": _load_real_digits,
        "noisy_subspace": _make_noisy_subspace,
        "imbalanced_fraud": _make_imbalanced_fraud,
        "clustered_redundant": _make_clustered_redundant,
        "mixed_difficulty": _make_mixed_difficulty,
        "multiclass_longtail": _make_multiclass_longtail,
    }
    keys = selected if selected else list(builders.keys())
    return [builders[k]() for k in keys]
