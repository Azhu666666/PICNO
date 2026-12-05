"""Zero-test-set-tuning uniform-prior entropy-weighted Log-PoE fusion."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def uniform_entropy_log_poe(
    prob_list: Sequence[np.ndarray],
    floor: float = 0.25,
    eps: float = 1e-7,
) -> np.ndarray:
    """
    Combine K-class probability arrays from M geometrically distinct branches
    with identical uniform prior weights [1, 1, ..., 1] (zero test-set tuning).

    Each trial x weights branch m by normalized Shannon certainty:
        c_m(x) = 1 - H(p_m(x)) / ln(K),
        log p(y|x) propto sum_m (c_m(x) + floor) * log p_m(y|x).
    """
    n_classes = prob_list[0].shape[1]
    log_k = float(np.log(n_classes))
    log_accum = np.zeros_like(prob_list[0], dtype=np.float64)

    for p in prob_list:
        p_clip = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
        p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
        entropy = -(p_clip * np.log(p_clip)).sum(axis=1, keepdims=True)
        certainty = np.clip(1.0 - entropy / log_k, 0.0, 1.0)
        log_accum += (certainty + floor) * np.log(p_clip)

    log_accum -= log_accum.max(axis=1, keepdims=True)
    probs = np.exp(log_accum)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs
