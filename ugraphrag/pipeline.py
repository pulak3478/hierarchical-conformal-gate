"""Shared fitting pipeline: patient-level splits -> classifier -> temperature.

Splits (all patient-disjoint):
  train : fit the linear probe
  val   : choose probe C and the temperature T
  cal   : calibrate gates / conformal threshold (never used for training)
  test  : report numbers
Optional OOD classes are removed from train/val/cal and only appear in
``ood_idx`` (an extra test pool for out-of-distribution detection).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .data import patient_split
from .kg import ChestKG
from .probe import LinearProbe, zero_shot_logits
from .uncertainty import fit_temperature, nll, softmax


@dataclass
class Fitted:
    kg: ChestKG
    X: np.ndarray
    y: np.ndarray
    ix: Dict[str, np.ndarray]
    ood_idx: np.ndarray
    T: float
    C: Optional[float]
    classifier: str
    _logits: Callable[[np.ndarray], np.ndarray] = field(repr=False, default=None)

    def logits(self, idx: np.ndarray) -> np.ndarray:
        return self._logits(idx)

    def probs(self, idx: np.ndarray, calibrated: bool = True) -> np.ndarray:
        return softmax(self.logits(idx), self.T if calibrated else 1.0)

    def split(self, name: str):
        i = self.ix[name]
        return self.probs(i), self.y[i]


def fit_pipeline(X: np.ndarray, y: np.ndarray, patient_id: np.ndarray, kg: ChestKG,
                 seed: int = 0, classifier: str = "probe",
                 text_feats: Optional[np.ndarray] = None,
                 ood_classes: Sequence[str] = (), Cs: Sequence[float] = (0.01, 0.1, 1.0)) -> Fitted:
    K = len(kg.leaves)
    ood_ids = [kg.leaf_index[c] for c in ood_classes]
    is_ood = np.isin(y, ood_ids)
    df = pd.DataFrame({"patient_id": patient_id, "y": y, "i": np.arange(len(y))})
    splits = patient_split(df[~is_ood], seed=seed)
    ix = {k: v["i"].to_numpy() for k, v in splits.items()}
    ood_idx = np.flatnonzero(is_ood)

    C_best = None
    if classifier == "probe":
        best = None
        for C in Cs:
            pr = LinearProbe(C).fit(X[ix["train"]], y[ix["train"]], K)
            v = nll(softmax(pr.logits(X[ix["val"]])), y[ix["val"]])
            if best is None or v < best[0]:
                best = (v, pr, C)
        _, probe, C_best = best
        fn = lambda idx: probe.logits(X[idx])
    elif classifier == "zeroshot":
        if text_feats is None:
            raise ValueError("zeroshot needs text_feats (extract features with --encoder biomedclip)")
        fn = lambda idx: zero_shot_logits(X[idx], text_feats)
    else:
        raise ValueError("classifier must be probe | zeroshot")

    T = fit_temperature(fn(ix["val"]), y[ix["val"]])
    return Fitted(kg, X, y, ix, ood_idx, T, C_best, classifier, fn)
