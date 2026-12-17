# U-GraphRAG → paper: what's new, what to run, where to send it

## 1. What changed from your original draft, and why

| Original idea | Problem | What this project does instead |
|---|---|---|
| Binary entropy gate: answer top-1 or refuse | Entropy threshold on 4 mock nodes was arbitrary; a real gate needs calibration and a formal guarantee | Two calibrated options: (a) temperature-scaled entropy/MSP/margin gates with tau picked on a held-out split to hit a target answer rate, (b) **split-conformal prediction sets** with a provable marginal coverage guarantee |
| On high uncertainty: halt completely | All-or-nothing throws away partial information — "probably lung opacity, unsure if pneumonia or consolidation" is still useful | **Hierarchical back-off**: build the conformal set over leaf findings, take its lowest common ancestor in the KG, and answer at that coarser node instead of refusing outright. Full refusal only when the LCA is the graph root |
| Random embeddings for `v_img` and KG nodes | Nothing is learned from the image | A real pipeline: frozen BiomedCLIP/torchxrayvision features → linear probe (or BiomedCLIP zero-shot as a baseline) → calibrated softmax |
| `(Opacification) -[IMPLIES]-> (Pneumonia)` | Clinically backwards (opacity has a broad differential) and no provenance | A KG that's explicitly a **tree of findings + lateral edges**, tagged `source="illustrative_v0"`, exported to CSV (`scripts/export_kg.py`) for a clinician to correct before you rely on it |
| "Hallucination rate" = unsupported by *our own* graph | Circular — measures self-consistency, not correctness | Keep it as a cheap grounding check (`ugraphrag/generation.py`), but pair it with RadGraph-F1/CheXbert-F1 against real reports and a small clinician read, once you have MIMIC-CXR text |
| No baselines | Can't tell if the gate is doing anything | `always` (no gate), 3 uncertainty scores × binary gate at multiple target coverages, hierarchical conformal, and a **no-backoff ablation** (`SingletonConformalGate`) that isolates what the KG hierarchy itself adds over "just abstain more" |

**The one-sentence novelty claim**: *the gate's output is a node in a clinical finding hierarchy,
chosen so that a split-conformal set's lowest common ancestor gives a formal coverage guarantee —
turning "abstain or answer" into "answer at whatever specificity the evidence supports."* I did not
find this combination in the literature search behind the first message in this conversation
(MedGraphRAG, R2GenKG, RA-RRG, entropy-rejection CXR classifiers, MedTrust-RAG, UR²-MLLM); it is a
genuinely thin gap, so say so plainly rather than oversell it, and re-search closer to submission —
this is a fast-moving area.

## 2. Experiments to run, in order

1. **Sanity on synthetic data** (no dataset needed) — already done by `scripts/run_experiment.py
   --synthetic`. Confirms the conformal guarantee holds and back-off beats the no-backoff ablation
   on `answer_value`. Put this in an appendix as a controlled check, not as a result.
2. **NIH ChestX-ray14, single-label subset.** Extract BiomedCLIP features
   (`scripts/extract_features.py`), then `scripts/run_experiment.py --features ...`. Report, per
   gate and several target coverages/alphas: accuracy, ECE before/after temperature scaling,
   AUROC of each uncertainty score for detecting the classifier's own errors, risk-coverage curves
   and AURC, and the gate table (`abstain_rate`, `backoff_rate`, `selective_risk`,
   `informativeness`, `answer_value`, empirical `marginal_coverage` vs. the `1-alpha` target).
3. **OOD stress test.** Hold out 1-2 leaf classes entirely from training/calibration
   (`--ood-classes Hernia Mass`), then feed them through at test time. A working gate should
   abstain or back off far more on these than on in-distribution data — report the AUROC of each
   score for distinguishing held-in vs. held-out, and the abstain/back-off rates on the OOD pool
   (`ood_gate_behaviour.csv`).
4. **Corruption stress test** (cheap, worth adding): re-run step 2 features extraction on a
   Gaussian-blurred or down-sampled copy of the test images. A good gate's abstain/back-off rate
   should rise; report the same table. This stands in for "ambiguous scan" without needing a new
   dataset.
5. **Report generation + grounding**, once MIMIC-CXR access comes through:
   `scripts/generate_reports.py`. Use the included `TemplateGenerator` now (deterministic, tests
   the plumbing, not a result you can publish) and swap in a local LLM once you have real report
   text to check against. Compute RadGraph-F1/CheXbert-F1 against the ground-truth report for the
   `no_gate`, `binary_entropy`, and `conformal_hier` conditions, plus the unsupported-mention rate
   this repo already computes, plus — important — a small blinded read by one clinician on
   ~30-50 reports per condition (even an informal one strengthens a dissertation a great deal).
6. **Ablations** you already have the code for: `conformal_singleton` (no KG back-off),
   `matched_*` (binary gate tuned to the *same* abstain rate as `conformal_hier` — the
   `results/synthetic` run already shows this is an interesting, somewhat counter-intuitive
   result: the hierarchical gate barely needs to abstain at all because it can back off instead,
   so matching it on abstain rate alone makes the binary gate collapse to "always answer" — state
   this clearly rather than let a reviewer think it's a bug), and zero-shot vs. trained-probe
   classifiers (`--classifier zeroshot`, needs `text_feats` from BiomedCLIP extraction).

## 3. Honest limitations to state up front

- Single-label simplification: multi-label chest X-rays are reduced to images with exactly one
  reported finding. Say this explicitly; a multi-label extension (independent per-finding gates,
  or a different conformal construction) is future work, not a hidden assumption.
- The KG hierarchy and lateral edges are an authorial first draft (`source="illustrative_v0"` in
  every lateral edge), not sourced from RadGraph/Chest ImaGenome/RadLex/UMLS. Get a clinician's
  eyes on `results/kg_edges.csv` before treating its content as fact in the paper, or rebuild it
  from Chest ImaGenome once credentialed.
- Split-conformal coverage is a *marginal* guarantee averaged over the test distribution, not
  per-class or per-patient; report it per-class too (group by true leaf) since rare classes can
  be under-covered even when the average looks fine.
- "Unsupported mentions" measures self-consistency with your own graph, not clinical truth —
  always pair it with RadGraph/CheXbert-F1 and, ideally, a clinician read.

## 4. Where to send it

- **Fastest realistic target**: a workshop paper at ML4H, a MICCAI workshop, or a NeurIPS/ICML
  health workshop — feasible on NIH ChestX-ray14 alone within a few months, which fits starting
  your dissertation in a few months.
- **After MIMIC-CXR access + full experiments**: *Computers in Biology and Medicine*,
  *Artificial Intelligence in Medicine*, or *IEEE JBHI*. *Medical Image Analysis* is a stretch
  without the MIMIC-CXR results and a clinician evaluation.
- Re-check venue deadlines nearer the time — I can look these up again once you're ready to
  submit, since calls rotate.
- This also doubles cleanly as your MSc dissertation (public-data study now, workshop paper as
  the stretch goal) and fits your stated interest in an NHS Wales-relevant project: a clinician
  review of the KG, step 5 above, is exactly the kind of NHS collaboration point worth raising
  with a prospective supervisor.
