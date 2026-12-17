"""Uncertainty scores, temperature scaling and split-conformal prediction sets.

Convention: every *score* returned by :func:`uncertainty_scores` is
"higher = more uncertain", so all gates can threshold the same way.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(p + 1e-12)).sum(axis=-1)


def normalized_entropy(p: np.ndarray) -> np.ndarray:
    k = p.shape[-1]
    return entropy(p) / np.log(k)


def uncertainty_scores(probs: np.ndarray, logits: np.ndarray | None = None) -> dict:
    """Return {name: score} with higher = more uncertain.

    entropy : normalised softmax entropy in [0, 1] (the original proposal's gate)
    msp     : 1 - max softmax probability
    margin  : 1 - (top1 - top2)
    energy  : -logsumexp(logits) (needs raw logits; higher = more OOD-like)
    """
    s = np.sort(probs, axis=-1)
    out = {
        "entropy": normalized_entropy(probs),
        "msp": 1.0 - s[:, -1],
        "margin": 1.0 - (s[:, -1] - s[:, -2]),
    }
    if logits is not None:
        out["energy"] = -logsumexp(np.asarray(logits, dtype=np.float64), axis=-1)
    return out


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray, bounds=(0.05, 20.0)) -> float:
    """Temperature that minimises NLL on a calibration split (Guo et al. 2017)."""
    logits = np.asarray(logits, dtype=np.float64)

    def f(logT):
        return nll(softmax(logits, np.exp(logT)), y)

    r = minimize_scalar(f, bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded")
    return float(np.exp(r.x))


# ---- split conformal (LAC score) -------------------------------------
def conformal_threshold(probs_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> float:
    """Quantile q of the scores s_i = 1 - p_i[y_i] so that, for exchangeable
    data, P(y in {k : 1 - p[k] <= q}) >= 1 - alpha.

    Returns 1.0 (every class included) when the calibration set is too small
    for the requested alpha.
    """
    n = len(y_cal)
    s = 1.0 - probs_cal[np.arange(n), y_cal]
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k < 1:          # alpha >= 1: no coverage requested, empty sets (arg-max is re-added later)
        return -1.0
    if k > n:          # too few calibration points for this alpha: include every class
        return 1.0
    return float(np.sort(s)[k - 1])


def prediction_sets(probs: np.ndarray, q: float) -> np.ndarray:
    """Boolean (n, K) mask. The arg-max class is always included so a set is
    never empty (enlarging a set cannot hurt coverage)."""
    mask = (1.0 - probs) <= q
    mask[np.arange(len(probs)), probs.argmax(axis=1)] = True
    return mask
