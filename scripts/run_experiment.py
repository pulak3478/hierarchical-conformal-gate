#!/usr/bin/env python
"""Main experiment: compare gates on risk, abstention and answer value.

Real features:
    python scripts/run_experiment.py --features data/features_biomedclip.npz --seeds 5 --out results/nih
Synthetic smoke test (no data needed; numbers mean nothing clinically):
    python scripts/run_experiment.py --synthetic --seeds 3 --out results/synthetic

Methods compared (all on the same calibrated probabilities):
    always              no gate
    binary_{entropy,msp,margin}   answer top-1 leaf unless score > tau
    conformal_hier      conformal set -> LCA in the KG (answer, back off, or abstain)   <- proposed
    conformal_singleton same sets, no back-off (answer only if set size 1)               <- ablation
    matched_{score}     binary gate tuned to the SAME calibration abstain rate as conformal_hier
"""
import argparse
import json
import os
import sys

# --- sys.path bootstrap: MUST come before any `from ugraphrag ...` import ---
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


from ugraphrag import (AlwaysAnswerGate, BinaryGate, ChestKG,
                       HierarchicalConformalGate, SingletonConformalGate,
                       uncertainty_scores)
from ugraphrag.retriever import HierarchyAwareEntropyGate
from ugraphrag.data import kg_confusable_pairs, make_synthetic
from ugraphrag.metrics import auroc, ece, risk_coverage, summarize_gate
from ugraphrag.pipeline import fit_pipeline
from ugraphrag.uncertainty import nll, softmax

SCORES = ["entropy", "msp", "margin"]


def load_data(args, kg, seed):
    """Load features + labels. Handles three cases:

    1. Synthetic smoke test.
    2. Exact match (NIH ChestX-ray14): 15 classes, identical to KG leaves.
    3. Subset (IU X-Ray): 8 classes, a subset of the 15-class KG.
       z['y'] is remapped from file's 0..7 to KG's 0..14.

    Returns
    -------
    (X, y, patient_id, text, reports)
    reports is None for synthetic and NIH; a list of strings for IU X-Ray.
    """
    if args.synthetic:
        X, y, pid = make_synthetic(n=args.n, K=len(kg.leaves), dim=args.dim, seed=seed,
                                   noise=args.noise, confusable=kg_confusable_pairs(kg))
        return X, y, pid, None, None

    z = np.load(args.features, allow_pickle=True)
    file_leaves = list(z["leaves"])
    kg_leaves = list(kg.leaves)

    text = z["text_feats"] if "text_feats" in z.files else None
    reports = z["reports"] if "reports" in z.files else None

    if file_leaves == kg_leaves:
        return z["X"], z["y"], z["patient_id"], text, reports

    # Drop 'Other' and any other file-leaves that are not in the KG.
    # For 'Other', we treat it as 'No Finding' — the probe learns the distinction
    # during training (Other is a real finding, not normal), but the gate only
    # answers over KG leaves, so Other maps to No Finding at the KG level.
    kg_set = set(kg_leaves)
    if "Other" in file_leaves and "Other" not in kg_set:
        # build the remap so that Other → No Finding index
        remap = np.array([
            kg_leaves.index(l) if l in kg_set else kg_leaves.index("No Finding")
            for l in file_leaves
        ])
        print(f"[load] IU X-Ray subset ({len(file_leaves)} file classes -> {len(kg_set & set(file_leaves))} KG classes): {file_leaves}  (Other → No Finding)")
        y_remapped = remap[z["y"]]
        return z["X"], y_remapped, z["patient_id"], text, reports

    if set(file_leaves).issubset(kg_set):
        # No Other class — normal subset case
        print(f"[load] IU X-Ray subset ({len(file_leaves)} of {len(kg_leaves)} classes): {file_leaves}")
        remap = np.array([kg_leaves.index(l) for l in file_leaves])
        y_remapped = remap[z["y"]]
        return z["X"], y_remapped, z["patient_id"], text, reports

    raise SystemExit(
        f"feature file leaves {file_leaves} not compatible with KG leaves {kg_leaves}"
    )


def _save_logits(out_dir, seed, P_raw, P_T, y_test, T, classes):
    """Save per-seed test probabilities for reliability-diagram plotting."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"logits_seed{seed}.npz")
    np.savez_compressed(
        path,
        y_test=np.asarray(y_test, dtype=np.int64),
        p_raw=np.asarray(P_raw, dtype=np.float32),
        p_T=np.asarray(P_T, dtype=np.float32),
        T=np.array([float(T)], dtype=np.float32),
        classes=np.asarray(classes, dtype=object),
    )
    return path


def run_seed(args, kg, seed):
    X, y, pid, text, reports = load_data(args, kg, seed)
    fp = fit_pipeline(X, y, pid, kg, seed=seed, classifier=args.classifier, text_feats=text,
                      ood_classes=args.ood_classes)
    P_cal, y_cal = fp.split("cal")
    te = fp.ix["test"]
    L_te = fp.logits(te)
    P_te, y_te = fp.probs(te), fp.y[te]
    P_te_raw = fp.probs(te, calibrated=False)

    # --- collapse 'Other' into 'No Finding' if the file has 9 classes ---
    # Copy first so we do not mutate the arrays returned by fp.probs().
    if P_te.shape[1] == 9:
        print(f"  [collapse] 9-class probs -> 8-class (Other -> No Finding)")
        P_te = P_te.copy()
        P_te_raw = P_te_raw.copy()
        P_cal = P_cal.copy()
        P_te[:, 0] = P_te[:, 0] + P_te[:, 8]
        P_te_raw[:, 0] = P_te_raw[:, 0] + P_te_raw[:, 8]
        P_cal[:, 0] = P_cal[:, 0] + P_cal[:, 8]
        P_te = P_te[:, :8]
        P_te_raw = P_te_raw[:, :8]
        P_cal = P_cal[:, :8]
        y_cal = np.where(y_cal == 8, 0, y_cal)
        y_te = np.where(y_te == 8, 0, y_te)
    # reports for the test indices only (used by grounding metric)
    reports_test = [reports[i] for i in te] if reports is not None else None

    rows, base, ood_rows, curves = [], {}, [], {}

    def add(method, param, res):
        m = summarize_gate(res, y_te, kg)
        if reports_test is not None:
            try:
                from ugraphrag.grounding import compute_grounding
                g = compute_grounding(res, reports_test, kg)
                m["grounding_rate"] = g["grounding_rate"]
                m["n_grounded"] = g["n_grounded"]
                m["n_scored"] = g["n_scored"]
            except Exception as e:
                print(f"  [warn] grounding failed for {method}/{param}: {e}")
        m.update(method=method, param=str(param), seed=seed)
        rows.append(m)
        return m

    # --- base classifier ---------------------------------------------------
    correct = (P_te.argmax(1) == y_te)
    base.update(seed=seed, T=fp.T, C=fp.C, accuracy=float(correct.mean()),
                ece_raw=ece(P_te_raw, y_te), ece_T=ece(P_te, y_te),
                nll_raw=nll(P_te_raw, y_te), nll_T=nll(P_te, y_te),
                n_train=len(fp.ix["train"]), n_cal=len(fp.ix["cal"]), n_test=len(te))
    sc = uncertainty_scores(P_te, L_te / fp.T)
    for name, s in sc.items():
        base[f"auroc_error_{name}"] = auroc(s, ~correct)
        cov, risk, aurc = risk_coverage(s, correct)
        base[f"aurc_{name}"] = aurc
        curves[name] = (cov, risk)

    try:
        _save_logits(args.out, seed, P_te_raw, P_te, y_te, fp.T, kg.leaves)
    except Exception as _e:
        print(f"  [warn] logit save failed for seed {seed}: {_e}")

    # --- gates -------------------------------------------------------------
    add("always", "-", AlwaysAnswerGate(kg).retrieve_batch(P_te))
    for s in SCORES:
        for cov in args.coverages:
            g = BinaryGate(kg, s).fit(P_cal, y_cal, cov)
            add(f"binary_{s}", cov, g.retrieve_batch(P_te))
    for a in args.alphas:
        hg = HierarchicalConformalGate(kg).fit(P_cal, y_cal, a)
        add("conformal_hier", a, hg.retrieve_batch(P_te))
        sg = SingletonConformalGate(kg).fit(P_cal, y_cal, a)
        add("conformal_singleton", a, sg.retrieve_batch(P_te))
        abst_cal = float(np.mean([not r.answered for r in hg.retrieve_batch(P_cal)]))
        for s in SCORES:
            g = BinaryGate(kg, s).fit(P_cal, y_cal, 1.0 - abst_cal)
            add(f"matched_{s}", a, g.retrieve_batch(P_te))
        # NEW: hierarchy-aware entropy baseline at the same abstain rate
        for s in ["entropy", "msp"]:
            hg_ent = HierarchyAwareEntropyGate(kg, score=s).fit(P_cal, y_cal, abst_cal)
            add(f"hier_{s}", a, hg_ent.retrieve_batch(P_te))
    # --- OOD detection (held-out classes) ----------------------------------
    if len(fp.ood_idx):
        L_o = fp.logits(fp.ood_idx)
        P_o = fp.probs(fp.ood_idx)
        sc_o = uncertainty_scores(P_o, L_o / fp.T)
        is_ood = np.r_[np.zeros(len(te)), np.ones(len(fp.ood_idx))]
        for name in sc_o:
            base[f"auroc_ood_{name}"] = auroc(np.r_[sc[name], sc_o[name]], is_ood)
        for a in args.alphas:
            hg = HierarchicalConformalGate(kg).fit(P_cal, y_cal, a)
            r = hg.retrieve_batch(P_o)
            abst_cal = float(np.mean([not q.answered for q in hg.retrieve_batch(P_cal)]))
            g = BinaryGate(kg, "entropy").fit(P_cal, y_cal, 1.0 - abst_cal)
            rb = g.retrieve_batch(P_o)
            ood_rows.append(dict(seed=seed, alpha=a,
                                 hier_abstain=np.mean([not q.answered for q in r]),
                                 hier_backoff=np.mean([q.status == "BACKOFF" for q in r]),
                                 hier_confident_leaf=np.mean([q.status == "LEAF" for q in r]),
                                 matched_entropy_confident_leaf=np.mean([q.status == "LEAF" for q in rb])))

    return rows, base, ood_rows, curves


def plots(summary, curves, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for method, g in summary.groupby("method"):
        if method.startswith("matched") or method == "always":
            continue
        g = g.sort_values("abstain_rate_mean")
        ax[0].plot(g["abstain_rate_mean"], g["selective_risk_mean"], marker="o", ms=3, label=method)
        ax[1].plot(g["abstain_rate_mean"], g["answer_value_mean"], marker="o", ms=3, label=method)
    alw = summary[summary.method == "always"]
    if len(alw):
        ax[0].scatter(alw["abstain_rate_mean"], alw["selective_risk_mean"], c="k", marker="x", label="always", zorder=5)
        ax[1].scatter(alw["abstain_rate_mean"], alw["answer_value_mean"], c="k", marker="x", label="always", zorder=5)
    ax[0].set_xlabel("abstain rate"); ax[0].set_ylabel("selective risk")
    ax[1].set_xlabel("abstain rate"); ax[1].set_ylabel("answer value")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "gate_tradeoff.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for name, (cov, risk) in curves.items():
        ax.plot(cov, risk, label=name)
    ax.set_xlabel("coverage"); ax.set_ylabel("risk (top-1 error)"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("risk-coverage (last seed)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "risk_coverage.png"), dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--features")
    src.add_argument("--synthetic", action="store_true")
    ap.add_argument("--classifier", default="probe", choices=["probe", "zeroshot"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3])
    ap.add_argument("--coverages", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    ap.add_argument("--ood-classes", nargs="*", default=[], help="leaf names held out as OOD")
    ap.add_argument("--n", type=int, default=6000, help="synthetic only")
    ap.add_argument("--dim", type=int, default=64, help="synthetic only")
    ap.add_argument("--noise", type=float, default=1.6, help="synthetic only")
    ap.add_argument("--out", default="results/run")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    kg = ChestKG()
    all_rows, bases, oods, curves = [], [], [], None
    for seed in range(args.seeds):
        print(f"[seed {seed}]")
        rows, base, ood_rows, curves = run_seed(args, kg, seed)
        all_rows += rows; bases.append(base); oods += ood_rows

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(args.out, "metrics_all.csv"), index=False)
    # Numerical columns only (method/param/seed are categorical)
    num = [c for c in df.columns if c not in ("method", "param", "seed") and df[c].dtype != object]
    g = df.groupby(["method", "param"], sort=False)[num].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    summary = g.reset_index()
    summary.to_csv(os.path.join(args.out, "metrics_summary.csv"), index=False)

    bdf = pd.DataFrame(bases)
    bdf.to_csv(os.path.join(args.out, "base_classifier.csv"), index=False)
    if oods:
        pd.DataFrame(oods).groupby("alpha").mean().reset_index().to_csv(os.path.join(args.out, "ood_gate_behaviour.csv"), index=False)
    plots(summary, curves, args.out)

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    pd.set_option("display.width", 200)
    print("\n== base classifier (mean over seeds) ==")
    print(bdf.mean(numeric_only=True).round(4).to_string())
    key = ["method", "param", "abstain_rate_mean", "backoff_rate_mean", "selective_risk_mean",
           "informativeness_mean", "answer_value_mean", "marginal_coverage_mean"]
    # add grounding columns if present
    for col in ["grounding_rate_mean", "grounding_rate_std"]:
        if col in summary.columns:
            key.append(col)
    print("\n== gates ==")
    print(summary[key].round(3).to_string(index=False))
    print(f"\nwrote results to {args.out}/")


if __name__ == "__main__":
    main()