#!/usr/bin/env python
"""Export the KG as CSV for radiologist review (edit it, then rebuild ChestKG from it)."""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ugraphrag import ChestKG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/kg_edges.csv")
    args = ap.parse_args()
    kg = ChestKG()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["head", "relation", "tail", "source", "reviewed_by_clinician", "comment"])
        for h, t, d in kg.g.edges(data=True):
            w.writerow([h, d["relation"], t, d["source"], "", ""])
    print(f"wrote {args.out} ({kg.g.number_of_edges()} edges, {kg.g.number_of_nodes()} nodes)")


if __name__ == "__main__":
    main()
