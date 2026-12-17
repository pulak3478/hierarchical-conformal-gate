"""Linear probe on frozen image features + zero-shot scoring against KG nodes."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_MISSING_LOGIT = -30.0


class LinearProbe:
    """Standardise + multinomial logistic regression, returning full-K logits
    even if some classes are absent from the training split."""

    def __init__(self, C: float = 1.0, max_iter: int = 2000):
        self.C, self.max_iter = C, max_iter
        self.model = None
        self.K = None

    def fit(self, X: np.ndarray, y: np.ndarray, K: int) -> "LinearProbe":
        self.K = K
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=self.max_iter),
        )
        self.model.fit(X, y)
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        d = self.model.decision_function(X)
        classes = self.model[-1].classes_
        if d.ndim == 1:  # binary case
            d = np.stack([-d / 2, d / 2], axis=1)
        out = np.full((len(X), self.K), _MISSING_LOGIT)
        out[:, classes] = d
        return out


def zero_shot_logits(img_feats: np.ndarray, text_feats: np.ndarray, scale: float = 100.0) -> np.ndarray:
    """CLIP-style zero-shot: cosine similarity to one text embedding per leaf.

    This is the retrieval step of the original proposal (image embedding vs KG
    node embeddings). Use it as a baseline against the trained probe.
    """
    a = img_feats / np.linalg.norm(img_feats, axis=1, keepdims=True)
    b = text_feats / np.linalg.norm(text_feats, axis=1, keepdims=True)
    return scale * a @ b.T
