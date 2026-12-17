#!/usr/bin/env python
"""Generate short grounded reports for test images and score KG-consistency.

    python scripts/generate_reports.py --features data/features_biomedclip.npz --n 200
    python scripts/generate_reports.py --synthetic --n 50                     # smoke test
    python scripts/generate_reports.py --features ... --llm --base-url http://localhost:1234/v1

Without --llm a deterministic template generator is used (its unsupported-mention
rate is ~0 by construction; it checks the plumbing, it is not a result).
With --llm any OpenAI-compatible local server works (LM Studio, Ollama, vLLM).
Keep patient data local: do not send MIMIC-derived text to a hosted LLM API.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ugraphrag import (AlwaysAnswerGate, BinaryGate, ChestKG, HierarchicalConformalGate)
from ugraphrag.data import kg_confusable_pairs, make_synthetic
from ugraphrag.generation import LocalLLMGenerator, TemplateGenerator, unsupported_mentions
from ugraphrag.pipeline import fit_pipeline


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--features")
    src.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=100, help="test images to generate for")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--coverage", type=float, default=0.8, help="binary-gate answer rate")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--model", default="local-model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/reports.csv")
    args = ap.parse_args()

    kg = ChestKG()
    if args.synthetic:
        X, y, pid = make_synthetic(n=6000, K=len(kg.leaves), seed=args.seed, noise=1.6,
                                   confusable=kg_confusable_pairs(kg))
    else:
        z = np.load(args.features, allow_pickle=False)
        X, y, pid = z["X"], z["y"], z["patient_id"]
    fp = fit_pipeline(X, y, pid, kg, seed=args.seed)
    P_cal, y_cal = fp.split("cal")
    te = fp.ix["test"][: args.n]
    P_te, y_te = fp.probs(te), fp.y[te]

    gates = {
        "no_gate": AlwaysAnswerGate(kg),
        "binary_entropy": BinaryGate(kg, "entropy").fit(P_cal, y_cal, args.coverage),
        "conformal_hier": HierarchicalConformalGate(kg).fit(P_cal, y_cal, args.alpha),
    }
    gen = (LocalLLMGenerator(kg, base_url=args.base_url, model=args.model) if args.llm
           else TemplateGenerator(kg))

    rows = []
    for name, gate in gates.items():
        for i, res in enumerate(gate.retrieve_batch(P_te)):
            text = gen.generate(res)
            bad = unsupported_mentions(kg, text, res)
            truth = kg.leaves[int(y_te[i])]
            rows.append(dict(gate=name, idx=int(te[i]), truth=truth, status=res.status,
                             node=res.node, pred_set="|".join(res.pred_set),
                             covers_truth=bool(res.answered and kg.is_ancestor_or_self(res.node, truth)),
                             n_unsupported=len(bad), unsupported="|".join(sorted(bad)), text=text))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    summ = df.groupby("gate").agg(answered=("status", lambda s: float((s != "ABSTAIN").mean())),
                                  covers_truth=("covers_truth", "mean"),
                                  texts_with_unsupported=("n_unsupported", lambda s: float((s > 0).mean())))
    print(summ.round(3).to_string())
    print(f"wrote {args.out}")
    print("\nexample (conformal_hier):")
    for t in df[df.gate == "conformal_hier"].head(3).itertuples():
        print(f"  truth={t.truth:<20} status={t.status:<8} -> {t.text}")


if __name__ == "__main__":
    main()
