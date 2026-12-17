"""Plot empirical coverage Pr(y in D(LCA(S(X)))) vs nominal 1 - alpha.

Reads metrics_summary.csv from the NIH and IU X-Ray sweeps and produces
fig_coverage.png (two panels, diagonal reference line).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_one(ax, df, dataset, label):
    sub = df[df["method"] == "conformal_hier"].sort_values("param", key=lambda s: s.astype(float))
    if sub.empty:
        ax.set_title(f"{dataset} (no conformal_hier rows)")
        return
    alphas = sub["param"].astype(float).to_numpy()
    nominal = 1.0 - alphas
    empirical = sub["marginal_coverage_mean"].to_numpy()
    std = sub["marginal_coverage_std"].to_numpy()
    ax.plot([0.4, 1.0], [0.4, 1.0], "k--", lw=1, label="perfect (y = 1 - α)")
    ax.errorbar(nominal, empirical, yerr=std, marker="o", ms=8, capsize=4,
                color="#d62728", lw=2, label="conformal_hier")
    for n, e, a in zip(nominal, empirical, alphas):
        ax.annotate(f"α={a:g}", (n, e), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color="#d62728")
    ax.set_xlabel("nominal coverage  1 − α")
    ax.set_ylabel("empirical coverage  Pr(y ∈ D(LCA(S(x))))")
    ax.set_title(f"{dataset}  ({label})")
    ax.set_xlim(0.45, 1.02)
    ax.set_ylim(0.45, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nih", default="results/nih_biomedclip_sweep/metrics_summary.csv")
    ap.add_argument("--iu", default="results/iu_xray_sweep/metrics_summary.csv")
    ap.add_argument("--out", default="results/fig_coverage.png")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    plot_one(axes[0], pd.read_csv(args.nih), "ChestX-ray14", "BiomedCLIP")
    plot_one(axes[1], pd.read_csv(args.iu), "IU X-Ray", "BiomedCLIP")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()