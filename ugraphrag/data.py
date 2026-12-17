"""Dataset helpers: NIH ChestX-ray14 metadata, patient-level splits, synthetic data,
and IU X-Ray metadata.

Single-label setting
--------------------
The gate works on a K-way softmax, so each image needs ONE label. ChestX-ray14
is multi-label, so we keep only images with exactly one finding (or
"No Finding"). This is a deliberate simplification: say it in the paper, and
treat a multi-label extension (per-finding gates) as future work.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .kg import CXR14_FINDINGS, LEAVES, NO_FINDING


# ---------------------------------------------------------------------------
# NIH ChestX-ray14
# ---------------------------------------------------------------------------
def load_nih_metadata(csv_path: str, image_root: str, leaves: Sequence[str] = LEAVES) -> pd.DataFrame:
    """Read Data_Entry_2017.csv and return a single-label dataframe.

    Columns returned: path, patient_id, label (str), y (int index into ``leaves``).
    ``image_root`` is searched recursively once (the official release spreads
    images over images_001 ... images_012).
    """
    df = pd.read_csv(csv_path)
    need = {"Image Index", "Finding Labels", "Patient ID"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns {sorted(missing)}; is it Data_Entry_2017.csv?")
    df = df[~df["Finding Labels"].str.contains(r"\|", regex=True)].copy()
    df = df[df["Finding Labels"].isin(leaves) | (df["Finding Labels"] == "No Finding")]
    df["label"] = df["Finding Labels"]
    index = _index_images(image_root)
    df["path"] = df["Image Index"].map(index)
    n_missing = int(df["path"].isna().sum())
    if n_missing:
        print(f"[data] {n_missing} of {len(df)} images not found under {image_root}; dropping them")
        df = df.dropna(subset=["path"])
    leaf_ix = {l: i for i, l in enumerate(leaves)}
    df["y"] = df["label"].map(leaf_ix).astype(int)
    df["patient_id"] = df["Patient ID"].astype(int)
    return df[["path", "patient_id", "label", "y"]].reset_index(drop=True)


def _index_images(root: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                out[f] = os.path.join(dirpath, f)
    if not out:
        raise FileNotFoundError(f"no images found under {root}")
    return out


def balanced_subsample(df: pd.DataFrame, per_class: int, seed: int = 0) -> pd.DataFrame:
    """Cap each class at ``per_class`` images (useful: 'No Finding' dominates)."""
    parts = [g.sample(min(len(g), per_class), random_state=seed) for _, g in df.groupby("y")]
    return pd.concat(parts).reset_index(drop=True)


def patient_split(df: pd.DataFrame, fractions=(0.6, 0.1, 0.15, 0.15), seed: int = 0,
                  names=("train", "val", "cal", "test")) -> Dict[str, pd.DataFrame]:
    """Split by PATIENT so no patient appears in two splits (avoids leakage).

    ``cal`` is the conformal calibration split: it must be disjoint from the
    data used to train the probe AND from ``test``. ``val`` is for choosing
    probe hyper-parameters and the temperature.
    """
    if abs(sum(fractions) - 1.0) > 1e-9 or len(fractions) != len(names):
        raise ValueError("fractions must sum to 1 and match names")
    rng = np.random.default_rng(seed)
    pats = np.array(sorted(df["patient_id"].unique()))
    rng.shuffle(pats)
    cuts = np.cumsum(fractions)[:-1] * len(pats)
    groups = np.split(pats, cuts.astype(int))
    out = {}
    for name, g in zip(names, groups):
        out[name] = df[df["patient_id"].isin(set(g))].reset_index(drop=True)
    for a in names:
        for b in names:
            if a < b and set(out[a].patient_id) & set(out[b].patient_id):
                raise AssertionError(f"patient leakage between {a} and {b}")
    return out


# ---------------------------------------------------------------------------
# Synthetic (smoke test only)
# ---------------------------------------------------------------------------
def make_synthetic(n: int = 3000, K: int = len(LEAVES), dim: int = 64, seed: int = 0,
                   noise: float = 1.0, confusable: Optional[Sequence[Tuple[int, int]]] = None
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian-mixture stand-in for image features. Returns (X, y, patient_id).

    ``confusable`` pairs of classes get nearby means so that a good gate has
    something to back off from. Only for smoke tests: results on this data say
    nothing about chest X-rays.
    """
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(K, dim)) * 2.0
    for a, b in (confusable or []):
        means[b] = means[a] + rng.normal(size=dim) * 0.35
    y = rng.integers(0, K, size=n)
    X = means[y] + rng.normal(size=(n, dim)) * noise
    patients = rng.integers(0, max(10, n // 3), size=n)
    return X.astype(np.float32), y, patients


def kg_confusable_pairs(kg) -> List[Tuple[int, int]]:
    """Pairs of sibling leaves (same parent). Handy for synthetic data."""
    pairs = []
    for p, kids in kg.children.items():
        lv = [c for c in kids if c in kg.leaf_index]
        for i in range(len(lv)):
            for j in range(i + 1, len(lv)):
                pairs.append((kg.leaf_index[lv[i]], kg.leaf_index[lv[j]]))
    return pairs


# ---------------------------------------------------------------------------
# IU X-Ray
# ---------------------------------------------------------------------------
def load_iu_xray(reports_csv: str, projections_csv: str, image_root: str,
                 frontal_only: bool = True, min_report_len: int = 5):
    """Load IU X-Ray images + reports.

    Label rules:
      - 'normal' MeSH tag             -> ['No Finding']
      - 'No Indexing' or empty MeSH   -> [] (caller drops the image)
      - mapped KG tag                 -> [KG leaf]
      - any other non-dropped tag     -> ['Other']
    """
    import os, glob
    import pandas as pd
    from collections import Counter

    rep = pd.read_csv(reports_csv)
    proj = pd.read_csv(projections_csv)
    df = proj.merge(rep, on="uid", how="inner", suffixes=("", "_report"))

    if frontal_only:
        df = df[df["projection"].str.lower() == "frontal"].copy()

    df["findings"] = df["findings"].fillna("")
    df["impression"] = df["impression"].fillna("")
    df["report"] = df.apply(
        lambda r: (r["findings"] + " " + r["impression"]).strip()
                  if r["findings"].strip() or r["impression"].strip()
                  else "",
        axis=1,
    )
    df = df[df["report"].str.len() >= min_report_len].copy()

    image_root = str(image_root)
    def _resolve(row):
        p = os.path.join(image_root, str(row["filename"]))
        if os.path.exists(p):
            return p
        uid = str(row["uid"])
        cands = glob.glob(os.path.join(image_root, f"{uid}_*.png"))
        return cands[0] if cands else p
    df["image_path"] = df.apply(_resolve, axis=1)
    missing = df[~df["image_path"].apply(os.path.exists)]
    if len(missing):
        raise FileNotFoundError(f"{len(missing)} images missing. Examples: {missing['image_path'].head(3).tolist()}")

    MESH_TO_KG = {
        "Cardiomegaly": "Cardiomegaly",
        "Pulmonary Atelectasis": "Atelectasis",
        "Pleural Effusion": "Effusion",
        "Pulmonary Emphysema": "Emphysema",
        "Emphysema": "Emphysema",
        "Pulmonary Congestion": "Edema",
        "Granulomatous Disease": "Fibrosis",
        "Pulmonary Disease, Chronic Obstructive": "Emphysema",
        "Opacity": "Infiltration",
    }

    DROP_TAGS = {
        "Lung/hypoinflation", "Lung/hyperdistention",
        "Technical Quality of Image Unsatisfactory",
        "Aorta/tortuous", "Aorta, Thoracic/tortuous",
        "Atherosclerosis/aorta", "Atherosclerosis/aorta, thoracic",
        "Calcinosis/aorta", "Calcinosis/lung/hilum/lymph nodes/right",
        "Calcinosis/mediastinum/lymph nodes",
        "Diaphragm/bilateral/flattened", "Diaphragm/flattened",
        "Diaphragm/left/elevated", "Diaphragm/right/elevated",
        "Diaphragmatic Eventration/right",
        "Spine/degenerative", "Spondylosis/thoracic vertebrae",
        "Thoracic Vertebrae/degenerative",
        "Osteophyte/thoracic vertebrae/multiple",
        "Markings/bronchovascular",
        "Catheters, Indwelling", "Catheters, Indwelling/left",
        "Catheters, Indwelling/right",
        "Arthritis", "Cicatrix/lung/base/left",
        "Cardiac Shadow/enlarged",
    }

    def _parse_mesh(s):
        """Map a raw MeSH tag string to a list of KG labels.

        Returns:
          ['No Finding']  if any tag is 'normal'
          []              if any tag is 'No Indexing' (unknown)
          [KG leaf...]    if any tag maps to a KG leaf
          ['Other']       if all other non-dropped tags
          []              if all tags are in DROP_TAGS
        """
        if not isinstance(s, str) or not s.strip():
            return []
        tags = [t.strip() for t in s.split(";") if t.strip()]
        if not tags:
            return []

        if any(t.lower() == "normal" for t in tags):
            return ["No Finding"]
        if any(t.lower() in ("no indexing", "no index") for t in tags):
            return []

        kg_labels = []
        has_unmapped = False
        for tag in tags:
            head = tag.split("/")[0]
            kg = MESH_TO_KG.get(head)
            if kg and kg not in kg_labels:
                kg_labels.append(kg)
            elif head not in DROP_TAGS and head.lower() not in ("normal", "no indexing"):
                has_unmapped = True

        if kg_labels:
            return kg_labels
        if has_unmapped:
            return ["Other"]
        return []

    df["kg_labels"] = df["MeSH"].apply(_parse_mesh)

    # Drop images with no mappable tags (No Indexing / empty MeSH)
    df = df[df["kg_labels"].apply(len) > 0].copy()
    df = df.reset_index(drop=True)

    labels_per_image = df["kg_labels"].tolist()
    classes = sorted({lbl for labs in labels_per_image for lbl in labs})

    return (
        df["image_path"].tolist(),
        df["report"].tolist(),
        df["uid"].astype(str).tolist(),
        classes,
        labels_per_image,
    )
# ---------------------------------------------------------------------------
# Manual smoke test (run as:  py -m ugraphrag.data  from the repo root)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    imgs, reps, uids, classes, labels = load_iu_xray(
        reports_csv=r"D:\New folder\iu_xray_project\data\indiana_reports.csv",
        projections_csv=r"D:\New folder\iu_xray_project\data\indiana_projections.csv",
        image_root=r"D:\New folder\iu_xray_project\data\images",
        frontal_only=True,
    )
    print(f"images: {len(imgs)}")
    print(f"reports: {len(reps)}")
    print(f"unique uids: {len(set(uids))}")
    print(f"classes ({len(classes)}): {classes}")
    print(f"first report: {reps[0][:160]!r}")
    print(f"first labels: {labels[0]}")
    from collections import Counter
    print("label freq top 10:", Counter([l for ls in labels for l in ls]).most_common(10))