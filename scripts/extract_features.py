"""
extract_features.py — extract image features for NIH ChestX-ray14 OR IU X-Ray.

NIH usage:
    py scripts\\extract_features.py ^
        --nih-csv data\\nih\\Data_Entry_2017.csv ^
        --image-root data\\nih\\images ^
        --encoder biomedclip --per-class 500 ^
        --out data\\features_biomedclip.npz

IU X-Ray usage (Option A: per-class cap 150, No Finding class added):
    py scripts\\extract_features.py ^
        --iu-xray-csv "D:\\New folder\\iu_xray_project\\data\\indiana_reports.csv" ^
        --projections-csv "D:\\New folder\\iu_xray_project\\data\\indiana_projections.csv" ^
        --image-root "D:\\New folder\\iu_xray_project\\data\\images" ^
        --encoder biomedclip --per-class 150 ^
        --out data\\features_iu_xray.npz
"""
from __future__ import annotations

import argparse
import collections
import os
import random
import sys

# --- sys.path bootstrap: MUST come before any `from ugraphrag ...` import ---
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Label handling
# ---------------------------------------------------------------------------
# Priority order for collapsing multi-label MeSH to single label.
# Rarest first, so rare classes retain their samples.
LABEL_PRIORITY = [
    "Edema",
    "Fibrosis",
    "Effusion",
    "Emphysema",
    "Infiltration",
    "Atelectasis",
    "Cardiomegaly",
    "Other",   # NEW
]


def collapse_to_single(labels_per_image):
    out = []
    for labs in labels_per_image:
        if not labs:
            out.append("No Finding")
            continue
        # If the only label is Other, use it
        if labs == ["Other"]:
            out.append("Other")
            continue
        # If the image has a real KG finding plus Other, prefer the KG finding
        kg_finding = next((l for l in LABEL_PRIORITY if l in labs and l != "Other"), None)
        if kg_finding:
            out.append(kg_finding)
        elif "Other" in labs:
            out.append("Other")
        else:
            out.append(labs[0])
    return out


def per_class_cap(paths, y, patient_ids, classes, per_class, seed=0, reports=None):
    """Cap each class at per_class samples (random sample per class, seeded).

    If reports is provided (IU X-Ray case), slice it with the same keep
    indices so that reports[i] still corresponds to paths[i].
    """
    if per_class is None:
        return paths, y, patient_ids, classes, reports
    rng = random.Random(seed)
    by_class = collections.defaultdict(list)
    for i, yy in enumerate(y):
        by_class[yy].append(i)
    keep = []
    for cls_idx, idxs in by_class.items():
        if len(idxs) > per_class:
            keep.extend(rng.sample(idxs, per_class))
        else:
            keep.extend(idxs)
    keep.sort()
    paths = [paths[i] for i in keep]
    y = [y[i] for i in keep]
    patient_ids = [patient_ids[i] for i in keep]
    if reports is not None:
        reports = [reports[i] for i in keep]
    return paths, y, patient_ids, classes, reports


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nih-csv", default=None, help="Data_Entry_2017.csv")
    ap.add_argument("--iu-xray-csv", default=None, help="indiana_reports.csv")
    ap.add_argument("--projections-csv", default=None, help="indiana_projections.csv (required with --iu-xray-csv)")
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--encoder", choices=["biomedclip", "xrv"], default="biomedclip")
    ap.add_argument("--per-class", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # --- load paths + labels ---
    reports = None
    if args.iu_xray_csv:
        if not args.projections_csv:
            raise SystemExit("--iu-xray-csv requires --projections-csv")
        from ugraphrag.data import load_iu_xray
        paths, reports, uids, classes_raw, labels_per_image = load_iu_xray(
            args.iu_xray_csv, args.projections_csv, args.image_root,
            frontal_only=True,
        )
        single_label_str = collapse_to_single(labels_per_image)
        classes = sorted(set(single_label_str))
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y = [cls_to_idx[s] for s in single_label_str]
        patient_ids = list(uids)
        print(f"[extract] IU X-Ray: {len(paths)} images, {len(classes)} classes")
        print(f"[extract] classes: {classes}")

    elif args.nih_csv:
        from ugraphrag.data import load_nih_metadata, balanced_subsample
        from ugraphrag.kg import LEAVES
        df = load_nih_metadata(args.nih_csv, args.image_root, leaves=LEAVES)
        if args.per_class is not None:
            df = balanced_subsample(df, per_class=args.per_class, seed=args.seed)
        paths = df["path"].tolist()
        y = df["y"].astype(int).tolist()
        patient_ids = df["patient_id"].tolist()
        classes = list(LEAVES)
        print(f"[extract] NIH ChestX-ray14: {len(paths)} images, {len(classes)} classes")

    else:
        raise SystemExit("Pass --nih-csv or --iu-xray-csv")

    # --- per-class cap (IU X-Ray only; NIH already capped above) ---
    if args.iu_xray_csv and args.per_class is not None:
        paths, y, patient_ids, classes, reports = per_class_cap(
            paths, y, patient_ids, classes, args.per_class, seed=args.seed, reports=reports
        )

    # --- report per-class counts ---
    counts = collections.Counter(classes[yy] for yy in y)
    print(f"[extract] per-class counts: {dict(counts)}")

    # --- encode ---
    from ugraphrag.encoder import get_encoder
    enc = get_encoder(args.encoder)
    feats = []
    for i in tqdm(range(0, len(paths), args.batch_size), desc="[extract]"):
        batch = paths[i:i + args.batch_size]
        feats.append(enc.encode_images(batch))
    X = np.concatenate(feats, axis=0).astype(np.float32)

    # --- save ---
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_kwargs = dict(
        X=X,
        y=np.asarray(y, dtype=np.int64),
        patient_id=np.asarray(patient_ids),
        leaves=np.asarray(classes, dtype=object),
        paths=np.asarray(paths, dtype=object),   # NEW: image file paths
    )
    # Save report text for IU X-Ray (used by grounding.py)
    if reports is not None:
        save_kwargs["reports"] = np.asarray(reports, dtype=object)
    np.savez_compressed(args.out, **save_kwargs)
    print(f"[extract] wrote {args.out}  X={X.shape}")


if __name__ == "__main__":
    main()