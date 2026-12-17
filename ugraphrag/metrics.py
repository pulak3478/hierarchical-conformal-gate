"""Calibration, selective-prediction and hierarchical-answer metrics."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

from .kg import ChestKG
from .retriever import RetrievalResult


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(total)


def reliability_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 10):
    conf = probs.max(axis=1)
    acc = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean()); ys.append(acc[m].mean()); ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """AUROC of ``score`` for detecting ``positive`` (nan if one class only)."""
    positive = np.asarray(positive).astype(int)
    if positive.min() == positive.max():
        return float("nan")
    return float(roc_auc_score(positive, score))


def risk_coverage(uncertainty: np.ndarray, correct: np.ndarray):
    """Answer the most certain samples first. Returns (coverage, risk, aurc)."""
    order = np.argsort(uncertainty, kind="stable")
    err = 1.0 - correct[order].astype(float)
    k = np.arange(1, len(err) + 1)
    risk = np.cumsum(err) / k
    return k / len(err), risk, float(risk.mean())


def summarize_gate(results: Sequence[RetrievalResult], y: np.ndarray, kg: ChestKG) -> Dict[str, float]:
    """Metrics for one gate setting.

    selective_risk   : among answered samples, share whose returned node does
                       NOT cover the true leaf (backed-off nodes count as right
                       if they are an ancestor of the truth)
    leaf_exact       : among answered, share where the node is exactly the truth
    informativeness  : mean informativeness of the answered nodes (leaf = 1)
    answer_value     : mean over ALL samples of informativeness * correctness
                       (abstain = 0). A single number that rewards being right
                       AND specific.
    """
    n = len(results)
    truth = [kg.leaves[int(i)] for i in y]
    answered = [(r, t) for r, t in zip(results, truth) if r.answered]
    n_ans = len(answered)
    out = {
        "n": n,
        "abstain_rate": 1.0 - n_ans / n,
        "leaf_rate": sum(r.status == "LEAF" for r in results) / n,
        "backoff_rate": sum(r.status == "BACKOFF" for r in results) / n,
    }
    if n_ans == 0:
        out.update(selective_risk=float("nan"), leaf_exact=float("nan"),
                   informativeness=float("nan"), mean_set_size=float("nan"))
    else:
        covered = [kg.is_ancestor_or_self(r.node, t) for r, t in answered]
        out["selective_risk"] = 1.0 - float(np.mean(covered))
        out["leaf_exact"] = float(np.mean([r.node == t for r, t in answered]))
        out["informativeness"] = float(np.mean([kg.informativeness(r.node) for r, _ in answered]))
        out["mean_set_size"] = float(np.mean([len(r.pred_set) for r, _ in answered]))
    value = 0.0
    for r, t in zip(results, truth):
        if r.answered and kg.is_ancestor_or_self(r.node, t):
            value += kg.informativeness(r.node)
    out["answer_value"] = value / n
    # coverage of the *all-sample* guarantee: abstain returns the root, which
    # always contains the truth, so it counts as covered.
    cov = [(not r.answered) or kg.is_ancestor_or_self(r.node, t) for r, t in zip(results, truth)]
    out["marginal_coverage"] = float(np.mean(cov))
    return out
