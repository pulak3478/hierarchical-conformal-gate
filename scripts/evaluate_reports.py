"""Evaluate generated reports against reference reports using four metrics:
  1. Selective risk (from the gate itself, already computed)
  2. CheXbert F1 (clinical correctness)
  3. BLEU-4 / ROUGE-L (NLP overlap)
  4. Grounding rate (parent-or-descendant CheXbert match to the gate's answer)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer

from ugraphrag import ChestKG
from ugraphrag.chexbert_eval import (CHEXBERT_LABELS, get_labels_batch, f1_per_finding)


def kg_subtree(kg, node):
    """Return the leaf descendants of node (or [node] if node is a leaf)."""
    if node in kg.leaf_index:
        return [node]
    out = []
    for leaf in kg.leaves:
        # find leaf's ancestor chain; if node is on it, include leaf
        cur = leaf
        while cur is not None:
            if cur == node:
                out.append(leaf)
                break
            cur = kg.parent.get(cur) if hasattr(kg, "parent") else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generated", default="results/generated_reports_biogpt.json")
    ap.add_argument("--features", default="data/features_iu_xray.npz")
    ap.add_argument("--out", default="results/generated_metrics.csv")
    args = ap.parse_args()

    with open(args.generated) as f:
        gen = json.load(f)
    z = np.load(args.features, allow_pickle=True)
    refs = list(z["reports"])
    leaves = list(z["leaves"])
    kg = ChestKG()
    # Map feature-file leaves to KG leaves; 'Other' → 'No Finding' (matches run_experiment.py)
    kg_leaves = list(kg.leaves)
    remap = np.array([
        kg_leaves.index(l) if l in kg_leaves
        else kg_leaves.index("No Finding")  # 'Other' → No Finding
        for l in leaves
    ])
    y = remap[z["y"]]
    # Note: we need the same patient split as generate_reports_biogpt.py. To keep
    # this simple, we recompute the test indices here using the same seed.
    from ugraphrag.pipeline import fit_pipeline
    rows = []
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    for seed_str, alphas in gen.items():
        seed = int(seed_str)
        fp = fit_pipeline(z["X"], y, z["patient_id"], kg, seed=seed, classifier="probe")
        te = fp.ix["test"]
        refs_test = [refs[i] for i in te]
        ref_labels = get_labels_batch(refs_test)

        for alpha_str, methods in alphas.items():
            alpha = float(alpha_str)
            for method_name, entries in methods.items():
                if len(entries) != len(te):
                    print(f"[warn] seed {seed} a={alpha} {method_name}: "
                          f"{len(entries)} generated vs {len(te)} test — skipping")
                    continue
                gen_reports = [e["generated"] for e in entries]
                gate_nodes = [e["gate_node"] for e in entries]
                gate_statuses = [e["gate_status"] for e in entries]
                gen_labels = get_labels_batch(gen_reports)

                # BLEU-4
                refs_tok = [[r.lower().split()] for r in refs_test]
                gen_tok = [g.lower().split() for g in gen_reports]
                bleu4 = corpus_bleu(refs_tok, gen_tok,
                                    smoothing_function=SmoothingFunction().method1)

                # ROUGE-L
                rouge_l = float(np.mean([
                    scorer.score(refs_test[i], gen_reports[i])["rougeL"].fmeasure
                    for i in range(len(gen_reports))
                ]))

                # CheXbert F1
                f1s = f1_per_finding(gen_labels, ref_labels)

                # Grounding: for answered cases only
                n_scored = 0
                n_grounded = 0
                for i, (node, status) in enumerate(zip(gate_nodes, gate_statuses)):
                    if status == "ABSTAIN":
                        continue
                    n_scored += 1
                    if node == "Abnormal":
                        # Gate answers at the "Abnormal" parent (parent of all pathology).
                        # Grounding passes if the generated report contains ANY positive
                        # CheXbert finding (i.e., the report agrees the image is abnormal).
                        no_finding_idx = CHEXBERT_LABELS.index("No Finding")
                        has_any_finding = any(
                            gen_labels[i, j] == 1
                            for j in range(len(CHEXBERT_LABELS))
                            if j != no_finding_idx
                        )
                        if has_any_finding:
                            n_grounded += 1
                    elif node in CHEXBERT_LABELS:
                        idx = CHEXBERT_LABELS.index(node)
                        if gen_labels[i, idx] == 1:
                            n_grounded += 1
                    else:
                        desc = kg_subtree(kg, node)
                        idxs = [CHEXBERT_LABELS.index(d) for d in desc if d in CHEXBERT_LABELS]
                        if any(gen_labels[i, j] == 1 for j in idxs):
                            n_grounded += 1
                grounding = n_grounded / max(n_scored, 1)

                row = dict(seed=seed, alpha=alpha, method=method_name,
                            n_answered=n_scored,        
                            bleu4=bleu4, rouge_l=rouge_l,
                            grounding_rate=grounding,
                            n_grounded=n_grounded, n_scored=n_scored)
                row.update(f1s)
                rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}")
    if len(df) == 0:
        print("No rows produced. The JSON file's test-split size does not match "
              "the current features. Re-run generate_reports_medgemma.py against "
              "the current data/features_iu_xray.npz.")
    else:
        print(df[["seed", "alpha", "method", "bleu4", "rouge_l",
                  "f1_macro", "grounding_rate"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()