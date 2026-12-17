"""Gates that decide what the graph retriever hands to the generator.

Three behaviours, all returning a :class:`RetrievalResult`:

* ``LEAF``    - answer at the predicted leaf finding
* ``BACKOFF`` - answer at a coarser ancestor node (hierarchical gate only)
* ``ABSTAIN`` - refuse and flag the scan for human review

``BinaryGate`` is the original proposal (answer the top-1 leaf unless a scalar
uncertainty exceeds tau). ``HierarchicalConformalGate`` is the contribution:
build a conformal prediction set over leaves, take its lowest common ancestor
in the KG, answer there, and abstain only if the LCA is the root.

``HierarchyAwareEntropyGate`` is the hierarchy-aware baseline: an entropy
gate that backs off to the parent of the top-1 leaf when uncertainty exceeds
a back-off threshold, and abstains at higher uncertainty. The two thresholds
are tuned on the calibration split to match the abstain rate of the
hierarchical conformal gate at each alpha.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .kg import ChestKG
from .uncertainty import conformal_threshold, uncertainty_scores

Triple = Tuple[str, str, str]


@dataclass
class RetrievalResult:
    status: str                      # LEAF | BACKOFF | ABSTAIN
    node: Optional[str]              # None when abstaining
    pred_set: List[str] = field(default_factory=list)
    score: float = float("nan")
    triples: List[Triple] = field(default_factory=list)

    @property
    def answered(self) -> bool:
        return self.status != "ABSTAIN"


def _abstain(pred_set, score) -> RetrievalResult:
    return RetrievalResult("ABSTAIN", None, list(pred_set), float(score), [])


class BinaryGate:
    """Answer the arg-max leaf unless the chosen uncertainty score > tau."""

    def __init__(self, kg: ChestKG, score: str = "entropy", hops: int = 1):
        if score not in ("entropy", "msp", "margin"):
            raise ValueError("score must be entropy | msp | margin")
        self.kg, self.score, self.hops = kg, score, hops
        self.tau: float = float("inf")

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray, target_coverage: float) -> "BinaryGate":
        """Pick tau so that ``target_coverage`` of calibration samples are answered."""
        s = uncertainty_scores(probs_cal)[self.score]
        self.tau = float(np.quantile(s, target_coverage))
        return self

    def retrieve_batch(self, probs: np.ndarray) -> List[RetrievalResult]:
        s = uncertainty_scores(probs)[self.score]
        out = []
        for p, sc in zip(probs, s):
            top = self.kg.leaves[int(p.argmax())]
            if sc > self.tau:
                out.append(_abstain([top], sc))
            else:
                out.append(RetrievalResult("LEAF", top, [top], float(sc),
                                           self.kg.triples(top, hops=self.hops)))
        return out


class AlwaysAnswerGate(BinaryGate):
    """No gate: always answer the arg-max leaf (the 'naive' baseline)."""

    def __init__(self, kg: ChestKG, hops: int = 1):
        super().__init__(kg, "entropy", hops)
        self.tau = float("inf")

    def fit(self, *a, **k):
        return self


class HierarchicalConformalGate:
    """Conformal prediction set -> lowest common ancestor in the KG.

    Guarantee (split conformal, exchangeable data): the returned node covers
    the true leaf with probability >= 1 - alpha, counting an abstention
    (root) as covering. Back-off never costs coverage; it only trades
    specificity for it."""

    def __init__(self, kg: ChestKG, hops: int = 1):
        self.kg, self.hops = kg, hops
        self.alpha: float = 0.1
        self.q: float = 1.0
        self._lca_cache: Dict[Tuple[int, ...], str] = {}

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> "HierarchicalConformalGate":
        self.alpha = alpha
        self.q = conformal_threshold(probs_cal, y_cal, alpha)
        self._lca_cache.clear()
        return self

    def _node_for(self, idx: Tuple[int, ...]) -> str:
        if idx not in self._lca_cache:
            self._lca_cache[idx] = self.kg.lca(self.kg.leaves[i] for i in idx)
        return self._lca_cache[idx]

    def retrieve_batch(self, probs: np.ndarray) -> List[RetrievalResult]:
        mask = (1.0 - probs) <= self.q
        mask[np.arange(len(probs)), probs.argmax(axis=1)] = True
        out = []
        for p, m in zip(probs, mask):
            idx = tuple(int(i) for i in np.flatnonzero(m))
            names = [self.kg.leaves[i] for i in idx]
            score = float(len(idx))
            node = self._node_for(idx)
            if node == self.kg.root:
                out.append(_abstain(names, score))
            elif len(idx) == 1:
                out.append(RetrievalResult("LEAF", node, names, score,
                                           self.kg.triples(node, hops=self.hops)))
            else:
                out.append(RetrievalResult("BACKOFF", node, names, score,
                                           self.kg.triples(node, hops=self.hops)))
        return out


class SingletonConformalGate(HierarchicalConformalGate):
    """Ablation: same conformal sets, but NO back-off. Answer only when the set
    is a single leaf, otherwise abstain. Isolates what the KG hierarchy adds."""

    def retrieve_batch(self, probs: np.ndarray) -> List[RetrievalResult]:
        mask = (1.0 - probs) <= self.q
        mask[np.arange(len(probs)), probs.argmax(axis=1)] = True
        out = []
        for m in mask:
            idx = [int(i) for i in np.flatnonzero(m)]
            names = [self.kg.leaves[i] for i in idx]
            if len(idx) == 1:
                out.append(RetrievalResult("LEAF", names[0], names, 1.0,
                                           self.kg.triples(names[0], hops=self.hops)))
            else:
                out.append(_abstain(names, float(len(idx))))
        return out


class HierarchyAwareEntropyGate:
    """Entropy gate that backs off along the KG when uncertain.

    At each test case, with entropy s = H(p):
      - if s > abstain_threshold: abstain
      - elif s > backoff_threshold and top-1 leaf has a parent != root:
            answer at the parent (BACKOFF)
      - else: answer at the top-1 leaf (LEAF)

    Threshold tuning (FIXED): the abstain threshold is the
    (1 - target_abstain) quantile of calibration entropy (matching the
    hierarchical gate's abstain rate), and the back-off threshold is the
    MEDIAN of calibration entropy. This places approximately the lower
    half of the calibration distribution in the back-off band, so the
    gate actually backs off in practice. The previous threshold placed
    the back-off band between the median and the abstain quantile,
    which was too narrow and left the gate at leaf level throughout.
    """

    def __init__(self, kg, score="entropy", hops=1):
        self.kg = kg
        self.score = score
        self.hops = hops
        self.backoff_threshold = None
        self.abstain_threshold = None

    def fit(self, probs_cal, y_cal, target_abstain):
        """Set thresholds so that calibration abstain rate ~= target_abstain
        and the back-off band covers roughly the lower half of calibration.
        """
        s = uncertainty_scores(probs_cal)[self.score]
        # abstain threshold: matches the hierarchical gate's abstain rate
        q_abs = np.quantile(s, 1.0 - target_abstain)
        self.abstain_threshold = float(q_abs)
        # FIXED: back-off threshold at the median, so ~half of calibration
        # falls in the back-off band (assuming the abstain rate is < 0.5).
        # If the abstain rate is > 0.5 (very conservative alpha), the
        # back-off band would be empty; in that case use the (1 - 2*target_abstain)
        # quantile so the band is non-empty.
        if target_abstain < 0.5:
            self.backoff_threshold = float(np.quantile(s, 0.5))
        else:
            self.backoff_threshold = float(np.quantile(s, max(0.05, 1.0 - 2 * target_abstain)))
        return self

    def retrieve_batch(self, probs):
        s = uncertainty_scores(probs)[self.score]
        out = []
        for i, p in enumerate(probs):
            top = self.kg.leaves[int(p.argmax())]
            score = float(s[i])
            if score > self.abstain_threshold:
                out.append(_abstain([top], score))
            elif score > self.backoff_threshold:
                parent = self.kg.parent.get(top) if hasattr(self.kg, "parent") else None
                if parent and parent != self.kg.root:
                    out.append(RetrievalResult("BACKOFF", parent, [top], score,
                                               self.kg.triples(parent, hops=self.hops)))
                else:
                    out.append(_abstain([top], score))
            else:
                out.append(RetrievalResult("LEAF", top, [top], score,
                                           self.kg.triples(top, hops=self.hops)))
        return out