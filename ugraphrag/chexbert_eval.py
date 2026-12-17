"""CheXbert wrapper: report string -> 14 binary CheXpert labels.

Bypasses f1chexbert's broken tokenizer on pandas 2.x by calling the
underlying bert_labeler directly with positional arguments.

Label order (fixed by the CheXbert model):
  Atelectasis, Cardiomegaly, Consolidation, Edema, Enlarged Cardiomediastinum,
  Fracture, Lung Lesion, Lung Opacity, No Finding, Pleural Effusion,
  Pleural Other, Pneumonia, Pneumothorax, Support Devices
"""
from __future__ import annotations

import numpy as np
import torch

CHEXBERT_LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
    "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
    "Pneumothorax", "Support Devices",
]

_CHEXBERT = None


def _get_model():
    global _CHEXBERT
    if _CHEXBERT is None:
        from f1chexbert import F1CheXbert
        m = F1CheXbert()
        _CHEXBERT = (m.model, m.tokenizer)
    return _CHEXBERT


@torch.no_grad()
def _labels_from_strings(strings: list[str]) -> np.ndarray:
    """Run CheXbert on a list of raw report strings. Returns (N, 14) binary array."""
    model, tokenizer = _get_model()
    device = next(model.parameters()).device
    enc = tokenizer(strings, padding=True, truncation=True, max_length=512, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # bert_labeler.forward(source_padded, attention_mask) -> list of 14 tensors
    outputs = model(input_ids, attention_mask)

    N = input_ids.shape[0]
    labels = np.zeros((N, 14), dtype=np.int64)
    for i, logits in enumerate(outputs):
        probs = torch.softmax(logits, dim=-1).cpu().numpy()   # (N, num_classes)
        # Positive class index is 1 for all heads (both 4-class and 2-class)
        labels[:, i] = (probs[:, 1] > 0.5).astype(np.int64)
    return labels


def _clean(reports: list) -> list[str]:
    out = []
    for r in reports:
        if r is None:
            out.append("")
        else:
            s = str(r).strip()
            if not s or s.lower() in ("nan", "none", "null"):
                out.append("")
            else:
                out.append(s)
    return out


def get_labels(report: str) -> np.ndarray:
    cleaned = _clean([report])
    if not cleaned[0]:
        return np.zeros(14, dtype=np.int64)
    return _labels_from_strings(cleaned)[0]


def get_labels_batch(reports: list[str]) -> np.ndarray:
    if not reports:
        return np.zeros((0, 14), dtype=np.int64)
    cleaned = _clean(reports)
    if not any(cleaned):
        return np.zeros((len(cleaned), 14), dtype=np.int64)
    return _labels_from_strings(cleaned)


def f1_per_finding(pred: np.ndarray, ref: np.ndarray) -> dict:
    out = {}
    f1s = []
    for i, name in enumerate(CHEXBERT_LABELS):
        p = pred[:, i]
        r = ref[:, i]
        tp = int(((p == 1) & (r == 1)).sum())
        fp = int(((p == 1) & (r == 0)).sum())
        fn = int(((p == 0) & (r == 1)).sum())
        if tp + fp + fn == 0:
            f1 = float("nan")
        else:
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[f"f1_{name.replace(' ', '_')}"] = f1
        if not np.isnan(f1):
            f1s.append(f1)
    out["f1_macro"] = float(np.mean(f1s)) if f1s else float("nan")
    return out