"""Diagnostic: what is the gate answering, and what is MedGemma generating?

Usage:
    py scripts\diagnose_grounding.py
    py scripts\diagnose_grounding.py --seed 1 --alpha 0.05 --method conformal_hier
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/generated_reports_medgemma_seed1.json")
    ap.add_argument("--seed", default="1")
    ap.add_argument("--alpha", default="0.05")
    ap.add_argument("--method", default="conformal_hier")
    ap.add_argument("--n-show", type=int, default=5)
    args = ap.parse_args()

    d = json.load(open(args.json))
    # handle both "1" (seed 1) and "1" as string keys
    seed_key = args.seed if args.seed in d else list(d.keys())[0]
    alpha_key = args.alpha if args.alpha in d[seed_key] else list(d[seed_key].keys())[0]
    entries = d[seed_key][alpha_key][args.method]

    answered = [e for e in entries if e["gate_status"] != "ABSTAIN"]
    abstained = [e for e in entries if e["gate_status"] == "ABSTAIN"]

    print(f"=== seed {seed_key} alpha {alpha_key} method {args.method} ===")
    print(f"total: {len(entries)}")
    print(f"answered: {len(answered)}")
    print(f"abstained: {len(abstained)}")
    print()

    print(f"First {args.n_show} answered:")
    for e in answered[: args.n_show]:
        print(f"  test_idx={e['test_idx']}  global_idx={e['global_idx']}")
        print(f"  node={e['gate_node']!r}  status={e['gate_status']!r}")
        print(f"  generated={e['generated'][:120]!r}")
        print()

    # Gate answer distribution
    from collections import Counter
    node_counts = Counter(e["gate_node"] for e in answered)
    print("Gate answer distribution (answered only):")
    for node, n in node_counts.most_common():
        print(f"  {n:>4}  {node}")


if __name__ == "__main__":
    main()