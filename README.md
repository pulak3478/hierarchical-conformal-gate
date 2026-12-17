<div align="center">

# Risk-Controlled Chest X-Ray Classification and Report Generation

**Hierarchical conformal prediction over a chest-finding knowledge graph**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

---

## What is this?

A **hierarchical conformal gate** that returns the most specific finding consistent with a user-controlled risk level (a leaf finding, a parent category, or an abstention), given calibrated class probabilities and a chest-finding knowledge graph (KG).

**One user-controlled dial (α)** trades answer specificity against risk. The gate's answer is **truthful with marginal probability at least 1 − α**, because the lowest common ancestor (LCA) of a conformal set containing the true label is an ancestor of that label.

This repository contains the code and scripts for the paper *"Risk-Controlled Chest X-Ray Classification and Report Generation"* (Medical Image Analysis submission).

---

## Key results

| Dataset | Selective risk (α = 0.3) | Coverage | Encoder | Grounding (α = 0.05) |
|---|---|---|---|---|
| **ChestX-ray14** | **0.057** | 58% | BiomedCLIP | — |
| **IU X-Ray** | **0.145** | 59% | BiomedCLIP | **0.976 ± 0.034** |

Comparison at matched informativeness against a hierarchy-aware entropy baseline (`hier_entropy`), from Table 4 of the paper:

| Dataset | α | conformal_hier sel. risk | hier_entropy sel. risk | Ratio |
|---|---|---|---|---|
| ChestX-ray14 | 0.05 | **0.026** | 0.352 | 13.5× |
| ChestX-ray14 | 0.30 | **0.053** | 0.662 | 12.5× |
| IU X-Ray | 0.05 | **0.044** | 0.375 | 8.5× |
| IU X-Ray | 0.20 | **0.126** | 0.405 | 3.2× |

**Four contributions:**

1. **Hierarchical conformal gate:** LCA of the conformal set in a chest-finding KG.
2. **Single α-dial:** moves from abstain (low α) to parent answer to leaf answer (high α).
3. **Calibration:** temperature scaling reduces expected calibration error (ECE).
4. **Grounded report generation:** 4-bit MedGemma 1.5 on a consumer AMD CPU; reports grounded at 0.976 at α = 0.05.

---

## Pipeline

```text
Chest X-ray (224×224)
        │
        ▼
BiomedCLIP (frozen, 512-d)
        │
        ▼
Logistic-regression probe (K classes, class_weight='balanced')
        │
        ▼
Temperature scaling (T fit on validation split)
        │
        ▼
Split-conformal set S(x) at miscoverage α
        │
        ▼
LCA in chest-finding KG
        │
        ├── LEAF      (specific finding)
        ├── BACK-OFF  (parent category)
        └── ABSTAIN   (refer to human)
        │
        ▼
Prompt construction → MedGemma 1.5 4B (4-bit OpenVINO, CPU) → Findings report
```

---

## Results in figures

### Risk–coverage trade-off
![Risk-coverage, ChestX-ray14](results/figures_biomedclip/fig2a_risk_coverage_biomedclip.png)

### Answer anatomy (leaf / parent / abstain)
![Answer anatomy](results/figures_biomedclip/fig3_backoff_anatomy_biomedclip.png)

### Calibration
![Reliability diagram](results/figures_biomedclip/fig4_reliability_biomedclip.png)

### Empirical coverage of the conformal guarantee
![Coverage](results/fig_coverage.png)

---

## Quick start

### Install

```bash
pip install -r requirements.txt
```

CPU-only PyTorch is sufficient; the experiments run on frozen features.

### Prepare features

Feature files are not tracked in git. See [DATASETS.md](DATASETS.md) to download the datasets and extract them.

### Run the gate experiment

```bash
python scripts/run_experiment.py \
    --features data/features_biomedclip.npz \
    --seeds 5 \
    --alphas 0.05 0.1 0.2 0.3 0.5 \
    --out results/nih_biomedclip_sweep
```

### Run the grounded generation

```bash
python scripts/generate_reports_medgemma.py \
    --seeds 1 \
    --out results/generated_reports_medgemma_seed1.json
```

This loads MedGemma 1.5 4B (4-bit OpenVINO, ~4.5 GB on disk) and runs on CPU at ~15 s/report.

### Recreate the figures

```bash
python scripts/plot_results.py \
    --enc biomedclip \
    --metrics results/nih_biomedclip_sweep/metrics_summary.csv \
    --base results/nih_biomedclip_sweep/base_classifier.csv \
    --out results/figures_biomedclip
```

---

## Repository structure

```text
.
├── ugraphrag/                  # Core package
│   ├── kg.py                   # Chest-finding knowledge graph (15 leaves, depth ≤ 3)
│   ├── retriever.py            # Gates: AlwaysAnswer, Binary, HierarchicalConformal, Singleton, HierarchyAware
│   ├── uncertainty.py          # Entropy/MSP/margin, temperature scaling, conformal quantile
│   ├── pipeline.py             # Patient-disjoint splits, probe, calibration, conformal
│   ├── encoder.py              # BiomedCLIP and torchxrayvision feature extractors
│   ├── metrics.py              # ECE, AUROC, risk-coverage, gate summary
│   ├── chexbert_eval.py        # CheXbert wrapper (14 CheXpert findings)
│   ├── grounding.py            # Report-text grounding metric
│   └── data.py                 # NIH ChestX-ray14 and IU X-Ray loaders
├── scripts/                    # Experiment scripts
│   ├── extract_features.py     # Feature extraction (BiomedCLIP or xrv)
│   ├── run_experiment.py       # Gate comparison, α-sweep, OOD
│   ├── generate_reports_medgemma.py
│   ├── evaluate_reports.py     # CheXbert F1, BLEU-4, ROUGE-L, grounding
│   ├── plot_results.py         # Risk-coverage, informativeness, anatomy, calibration figures
│   └── plot_coverage.py        # Empirical coverage (Fig 7)
├── results/                    # Figures
│   ├── figures_biomedclip/     # 4 PNGs
│   ├── figures_iu_xray/        # 4 PNGs
│   ├── figures_xrv/            # 4 PNGs (leaky encoder)
│   └── fig_coverage.png
├── tests/                      # Unit tests
├── requirements.txt
├── LICENSE
├── README.md
└── DATASETS.md
```

---

## Data and features

**ChestX-ray14** (112,120 frontal X-rays, 15 findings) and **IU X-Ray** (3,794 frontal X-rays with reports, 9 findings after MeSH mapping).

| File (generated locally) | Shape | Encoder |
|---|---|---|
| `data/features_biomedclip.npz` | (N, 512) | BiomedCLIP (zero-shot, fair) |
| `data/features_xrv.npz` | (N, 1024) | torchxrayvision (leaky, upper bound) |
| `data/features_iu_xray.npz` | (1,154, 512) | BiomedCLIP |
| `data/features_iu_xray_xrv.npz` | (1,154, 1024) | torchxrayvision |

The torchxrayvision (xrv) encoder is **leaky**: its training data include ChestX-ray14. It is reported as an upper-bound reference, not a fair comparison. BiomedCLIP is the primary encoder.

---

## Figures in the paper

| Figure | What it shows | Key number |
|---|---|---|
| Fig 1 | Pipeline diagram | — |
| Fig 2 | Chest-finding KG (root → Normal / Abnormal → parent → leaves) | 15 leaves, depth ≤ 3 |
| Fig 3 | Risk–coverage curves, NIH and IU X-Ray | 0.057 vs. 0.688 at 58% coverage (NIH) |
| Fig 4 | Informativeness dial vs. abstention | 0.037 → 0.235 (NIH); 0.064 → 0.849 (IU X-Ray) |
| Fig 5 | Answer anatomy (leaf / parent / abstain) | 11.3% leaf at α = 0.5 (NIH), 57.2% (IU X-Ray) |
| Fig 6 | Reliability diagram, raw vs. temperature-scaled | ECE 0.053 → 0.031 (NIH, BiomedCLIP) |
| Fig 7 | Empirical coverage vs. nominal 1 − α | Margins 4.3–37.0 pp |

---


## License

MIT. See [LICENSE](LICENSE).
