"""Diagnostic: how many IU X-Ray images have unmappable MeSH tags?"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd
from collections import Counter
from ugraphrag.data import load_iu_xray

imgs, reps, uids, classes, labels = load_iu_xray(
    r"D:\New folder\iu_xray_project\data\indiana_reports.csv",
    r"D:\New folder\iu_xray_project\data\indiana_projections.csv",
    r"D:\New folder\iu_xray_project\data\images",
)

label_counts = Counter()
for labs in labels:
    if not labs:
        label_counts["No Finding (unmapped)"] += 1
    else:
        for l in labs:
            label_counts[l] += 1

print("=== Label distribution (before single-label collapse) ===")
for l, n in label_counts.most_common():
    print(f"  {n:>5}  {l}")
print()
print(f"Total images: {len(imgs)}")
unmapped = label_counts.get("No Finding (unmapped)", 0)
print(f"Unmapped / No Finding: {unmapped}")
print(f"Fraction unmapped: {unmapped / len(imgs):.2%}")

# Raw MeSH tags before mapping
rep = pd.read_csv(r"D:\New folder\iu_xray_project\data\indiana_reports.csv")
rep = rep.dropna(subset=["MeSH"])
all_tags = Counter()
for m in rep["MeSH"]:
    for t in str(m).split(";"):
        all_tags[t.strip()] += 1
print()
print("=== Top 30 MeSH tags (raw, before mapping) ===")
for t, n in all_tags.most_common(30):
    print(f"  {n:>5}  {t}")