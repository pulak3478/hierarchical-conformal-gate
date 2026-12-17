"""
plot_results.py — figures and tables from metrics_summary.csv + base_classifier.csv
                  + logits_seed{N}.npz (if present, for real reliability diagram).
...
"""
from __future__ import annotations

# --- sys.path bootstrap: MUST come before any `from ugraphrag ...` import ---
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# ---------------------------------------------------------------------------

import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ugraphrag.metrics import ece as _ece_lib   # now this works

GATE_STYLE = {
    "always":              dict(color="grey",      marker="s", lw=1.5, ls="--"),
    "binary_entropy":      dict(color="#1f77b4",   marker="o", lw=1.8),
    "binary_msp":          dict(color="#ff7f0e",   marker="^", lw=1.8),
    "binary_margin":       dict(color="#9467bd",   marker="D", lw=1.8),
    "conformal_hier":      dict(color="#d62728",   marker="*", lw=2.6, ms=14),
    "conformal_singleton": dict(color="#2ca02c",   marker="v", lw=1.8),
    "matched_entropy":     dict(color="#1f77b4",   marker="o", lw=1.2, ls=":"),
    "matched_msp":         dict(color="#ff7f0e",   marker="^", lw=1.2, ls=":"),
    "matched_margin":      dict(color="#9467bd",   marker="D", lw=1.2, ls=":"),
}
PRIMARY_GATES = ["always", "binary_entropy", "binary_msp", "binary_margin",
                 "conformal_hier", "conformal_singleton"]
MATCHED_GATES = ["matched_entropy", "matched_msp", "matched_margin"]

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 300, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------
# Fig 2a — risk vs coverage
# --------------------------------------------------------------------------
def fig_risk_coverage(df, out, enc):
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for gate in PRIMARY_GATES + MATCHED_GATES:
        sub = df[df["method"] == gate].sort_values("abstain_rate_mean")
        if sub.empty:
            continue
        ax.plot(1.0 - sub["abstain_rate_mean"].to_numpy(),
                sub["selective_risk_mean"].to_numpy(),
                label=gate, **GATE_STYLE.get(gate, {}))
    ax.set_xlabel("coverage  (fraction of cases answered)")
    ax.set_ylabel("selective risk  (1 − truth-coverage)")
    ax.set_title(f"Risk–coverage  [{enc}]")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, max(0.85, df["selective_risk_mean"].max() + 0.05))
    ax.legend(fontsize=8, ncol=2, loc="upper right", framealpha=0.9)
    _save(fig, out / f"fig2a_risk_coverage_{enc}.png")


# --------------------------------------------------------------------------
# Fig 2b — informativeness vs abstention
# --------------------------------------------------------------------------
def fig_info_abstain(df, out, enc):
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for gate in PRIMARY_GATES + MATCHED_GATES:
        sub = df[df["method"] == gate].sort_values("abstain_rate_mean")
        if sub.empty:
            continue
        ax.plot(sub["abstain_rate_mean"], sub["informativeness_mean"],
                label=gate, **GATE_STYLE.get(gate, {}))
        if gate == "conformal_hier":
            for _, r in sub.iterrows():
                ax.annotate(f"α={r['param']}",
                            (r["abstain_rate_mean"], r["informativeness_mean"]),
                            textcoords="offset points", xytext=(6, 6),
                            fontsize=8, color="#d62728")
    ax.set_xlabel("abstention rate")
    ax.set_ylabel("informativeness  (specificity of the answer)")
    ax.set_title(f"Informativeness vs. abstention  [{enc}]")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, ncol=2, loc="upper right", framealpha=0.9)
    _save(fig, out / f"fig2b_info_vs_abstain_{enc}.png")


# --------------------------------------------------------------------------
# Fig 3 — back-off anatomy
# --------------------------------------------------------------------------
def fig_backoff(df, out, enc):
    sub = df[df["method"] == "conformal_hier"].sort_values(
        "param", key=lambda s: s.astype(float)).copy()
    if sub.empty:
        print("  (skip fig3: no conformal_hier rows)")
        return
    alphas  = sub["param"].astype(str).tolist()
    leaf    = sub["leaf_rate_mean"].to_numpy()
    parent  = sub["backoff_rate_mean"].to_numpy()
    abstain = sub["abstain_rate_mean"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    x = np.arange(len(alphas))
    ax.bar(x, leaf,    label="leaf answer (specific)",     color="#2ca02c")
    ax.bar(x, parent,  bottom=leaf, label="parent answer (back-off)", color="#ff7f0e")
    ax.bar(x, abstain, bottom=leaf + parent, label="abstain", color="#7f7f7f")
    ax.set_xticks(x); ax.set_xticklabels([f"α={a}" for a in alphas])
    ax.set_ylabel("fraction of test set")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Answer anatomy of the hierarchical gate  [{enc}]")
    ax.legend(loc="upper right", framealpha=0.9)
    for xi, r in zip(x, sub.itertuples()):
        ax.text(xi, 1.01, f"info={r.informativeness_mean:.2f}",
                ha="center", va="bottom", fontsize=8)
    _save(fig, out / f"fig3_backoff_anatomy_{enc}.png")


# --------------------------------------------------------------------------
# Fig 4 — proper reliability diagram if logits exist, else summary
# --------------------------------------------------------------------------
def _reliability_curves(seed_files, n_bins=15):
    """Average reliability diagram across seeds. Returns dict with
       raw_T, T_T, raw_acc, T_acc, raw_conf, T_conf, raw_ece, T_ece (per seed)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    raw_hit = np.zeros(n_bins); raw_cnt = np.zeros(n_bins); raw_conf_sum = np.zeros(n_bins)
    T_hit   = np.zeros(n_bins); T_cnt   = np.zeros(n_bins); T_conf_sum   = np.zeros(n_bins)
    raw_ece, T_ece = [], []
    for f in seed_files:
        d = np.load(f)
        y = d["y_test"]
        for key, hit, cnt, csum, ece_list in [
            ("p_raw", raw_hit, raw_cnt, raw_conf_sum, raw_ece),
            ("p_T",   T_hit,   T_cnt,   T_conf_sum,   T_ece),
        ]:
            p = d[key]
            conf = p.max(1); pred = p.argmax(1)
            ece_list.append(float(_ece_lib(p, y)))
            idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
            for b in range(n_bins):
                m = idx == b
                hit[b]  += (pred[m] == y[m]).sum()
                cnt[b]  += m.sum()
                csum[b] += conf[m].sum()
    return dict(
        centers=centers,
        raw_acc=raw_hit / np.maximum(raw_cnt, 1),
        T_acc=T_hit / np.maximum(T_cnt, 1),
        raw_conf=raw_conf_sum / np.maximum(raw_cnt, 1),
        T_conf=T_conf_sum / np.maximum(T_cnt, 1),
        raw_cnt=raw_cnt, T_cnt=T_cnt,
        raw_ece=raw_ece, T_ece=T_ece,
        n_seeds=len(seed_files),
    )


def fig_reliability(base, out, enc, seed_dir=None):
    seed_files = sorted(glob.glob(str(Path(seed_dir) / "logits_seed*.npz"))) if seed_dir else []
    if not seed_files:
        return _fig_reliability_summary(base, out, enc)

    r = _reliability_curves(seed_files)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, acc, conf, eces, label, color in [
        (axes[0], r["raw_acc"], r["raw_conf"], r["raw_ece"], "raw",      "#1f77b4"),
        (axes[1], r["T_acc"],   r["T_conf"],   r["T_ece"],   "T-scaled", "#2ca02c"),
    ]:
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        # empirical accuracy bars (one per bin)
        ax.bar(r["centers"], acc, width=1.0 / len(r["centers"]),
               alpha=0.55, edgecolor="black", linewidth=0.4,
               label="empirical accuracy", color=color)
        # mean confidence polyline
        ax.plot(r["centers"], conf, "o-", color="#d62728",
                label="mean confidence", lw=1.6, ms=5)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
        ece_m = np.mean(eces); ece_s = np.std(eces)
        ax.set_title(f"{enc} — {label}   ECE={ece_m:.3f} ± {ece_s:.3f}")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Reliability diagram, test split  [{enc}]  "
                 f"(averaged over {r['n_seeds']} seeds)", y=1.02)
    _save(fig, out / f"fig4_reliability_{enc}.png")


def _fig_reliability_summary(base, out, enc):
    """Fallback: summary bar chart of ECE raw vs T-scaled per seed."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(base))
    ax.bar(x - 0.2, base["ece_raw"], width=0.4, label="raw",      color="#d62728")
    ax.bar(x + 0.2, base["ece_T"],   width=0.4, label="T-scaled", color="#2ca02c")
    ax.set_xticks(x); ax.set_xticklabels([f"seed{s}" for s in base["seed"]])
    ax.set_ylabel("ECE"); ax.set_title(f"ECE per seed (no logits found)  [{enc}]")
    ax.legend()
    _save(fig, out / f"fig4_calibration_{enc}.png")


# --------------------------------------------------------------------------
# Table 1 — matched-abstention gate comparison
# --------------------------------------------------------------------------
def table_matched(df, out, enc):
    rows = []
    for gate in PRIMARY_GATES + MATCHED_GATES:
        for _, r in df[df["method"] == gate].iterrows():
            rows.append(dict(
                method=gate, param=r["param"],
                abstain=r["abstain_rate_mean"],
                leaf_rate=r["leaf_rate_mean"],
                backoff_rate=r["backoff_rate_mean"],
                selective_risk=r["selective_risk_mean"],
                leaf_exact=r["leaf_exact_mean"],
                informativeness=r["informativeness_mean"],
                mean_set_size=r["mean_set_size_mean"],
            ))
    t = pd.DataFrame(rows).sort_values(["abstain"])
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / f"table1_matched_{enc}.csv", index=False)
    (out / f"table1_matched_{enc}.md").write_text(
        f"# Table 1 — gate comparison  [{enc}]\n\n" + t.to_markdown(index=False, floatfmt=".3f") + "\n"
    )
    print(f"  wrote {out / f'table1_matched_{enc}.csv'}")
    print(f"  wrote {out / f'table1_matched_{enc}.md'}")


# --------------------------------------------------------------------------
# Table 2 — encoder comparison
# --------------------------------------------------------------------------
def table_encoder(metrics_paths, base_paths, encs, out):
    rows = []
    for enc, mp, bp in zip(encs, metrics_paths, base_paths):
        m = pd.read_csv(mp); b = pd.read_csv(bp)
        ch = m[m["method"] == "conformal_hier"].sort_values(
            "param", key=lambda s: s.astype(float)).iloc[-1]
        rows.append(dict(
            encoder=enc,
            base_acc=b["accuracy"].mean(),
            base_auroc_err=b[["auroc_error_entropy", "auroc_error_msp",
                              "auroc_error_margin", "auroc_error_energy"]].mean().mean(),
            ece_raw=b["ece_raw"].mean(),
            ece_T=b["ece_T"].mean(),
            auroc_ood=(b[["auroc_ood_entropy", "auroc_ood_msp",
                           "auroc_ood_margin", "auroc_ood_energy"]].mean().mean()
                       if "auroc_ood_entropy" in b.columns else float("nan")),
            hier_alpha=float(ch["param"]),
            hier_coverage=1 - ch["abstain_rate_mean"],
            hier_informativeness=ch["informativeness_mean"],
            hier_selective_risk=ch["selective_risk_mean"],
        ))
    t = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "table2_encoder_comparison.csv", index=False)
    (out / "table2_encoder_comparison.md").write_text(
        "# Table 2 — encoder comparison\n\n"
        + t.to_markdown(index=False, floatfmt=".3f")
        + "\n\n**OOD AUROC < 0.5 = at or below chance; report as a negative result, "
          "not a contribution.**\n"
    )
    print(f"  wrote {out / 'table2_encoder_comparison.csv'}")
    print(f"  wrote {out / 'table2_encoder_comparison.md'}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc",     nargs="*", default=None)
    ap.add_argument("--metrics", nargs="*", default=None)
    ap.add_argument("--base",    nargs="*", default=None)
    ap.add_argument("--out",     required=True)
    ap.add_argument("--table2",  action="store_true")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    if args.enc and args.metrics and args.base and len(args.enc) == 1:
        enc   = args.enc[0]
        df    = pd.read_csv(args.metrics[0])
        base  = pd.read_csv(args.base[0])
        # logits live next to the metrics_summary.csv, by convention
        seed_dir = Path(args.metrics[0]).parent
        print(f"== {enc} ==  (logits dir: {seed_dir})")
        fig_risk_coverage(df, out, enc)
        fig_info_abstain(df, out, enc)
        fig_backoff(df, out, enc)
        fig_reliability(base, out, enc, seed_dir=seed_dir)
        table_matched(df, out, enc)

    if args.table2:
        if not (args.enc and args.metrics and args.base):
            raise SystemExit("--table2 needs --enc --metrics --base (same length)")
        table_encoder(args.metrics, args.base, args.enc, out)

    print("done.")


if __name__ == "__main__":
    main()