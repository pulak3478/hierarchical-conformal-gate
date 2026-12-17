# U-GraphRAG: Uncertainty-Aware Hierarchical Graph Retrieval for Grounded Chest X-ray Reporting

**Status of this draft:** Abstract, Introduction, Related Work, and Methods are written and ready
to edit. Results, Discussion, and Conclusion are placeholders with exact instructions for what to
paste in once `scripts/run_experiment.py` has run on real data — do not invent numbers to fill
them. Send me the CSVs from `results/` when you have them and I'll draft those sections with you.

---

## Abstract (draft)

*[~200 words. Fill the bracketed numbers once you have NIH ChestX-ray14 results.]*

Retrieval-augmented generation (RAG) for medical imaging typically retrieves from flat text
corpora and answers every query with equal confidence, regardless of how ambiguous the underlying
image is. We propose U-GraphRAG, which retrieves from a hierarchical chest-finding knowledge graph
and gates its answer using split-conformal prediction: for each image, a calibrated prediction set
over candidate findings is mapped to its lowest common ancestor in the graph, and the system
answers at that node's level of specificity rather than only accepting or refusing. This turns
classifier uncertainty into a graceful degradation in specificity — "probably a lung opacity, type
undetermined" — instead of a binary accept/abstain decision, while retaining a formal marginal
coverage guarantee (the returned node covers the true finding with probability at least 1 -
alpha). On NIH ChestX-ray14 we compare this hierarchical gate against uncalibrated and calibrated
binary gates and a no-back-off ablation, reporting risk-coverage trade-offs, calibration (ECE),
out-of-distribution detection, and grounded-report consistency. [Headline result, e.g.: "At a
target coverage of 90%, the hierarchical gate improves mean answer informativeness by X% over
the no-back-off ablation at matched risk."] We release our knowledge graph, code, and evaluation
harness.

## 1. Introduction (draft)

Automated chest X-ray interpretation with deep learning has reached strong aggregate accuracy on
benchmarks such as ChestX-ray14 and CheXpert, but deployed systems still fail silently on
ambiguous or out-of-distribution images, and free-text report generation with large language
models is prone to hallucinating findings that are not supported by the image [CITE CheXpert,
CITE hallucination survey]. Two lines of work address pieces of this problem separately.
Retrieval-augmented generation grounds report generation in external knowledge to reduce
hallucination: MedGraphRAG builds a hierarchical text knowledge graph and retrieves with a
top-down/bottom-up "U-Retrieval" scheme [CITE MedGraphRAG], R2GenKG constructs a multimodal
knowledge graph from CheXpert Plus reports [CITE R2GenKG], and RA-RRG retrieves key phrases per
image to condition report generation [CITE RA-RRG]. Separately, uncertainty quantification and
selective prediction let a classifier abstain on cases it is likely to get wrong: entropy- and
confidence-based rejection has been studied for chest X-ray classification [CITE
rejection-mechanisms paper], and recent work proposes abstention within medical RAG pipelines
[CITE Energy Landscapes; CITE MedTrust-RAG; CITE UR2-MLLM].

What is missing is a mechanism that uses the *structure* of a clinical knowledge graph to decide
not just *whether* to answer, but *at what level of specificity* to answer. An all-or-nothing gate
discards the partial information in "this is clearly a lung opacity, but I cannot tell pneumonia
from consolidation" — information a flat abstention throws away but a clinician would find useful.
We propose closing this gap with a hierarchical conformal gate: build a split-conformal prediction
set [CITE Angelopoulos & Bates conformal tutorial] over leaf-level findings, take the set's lowest
common ancestor in a curated finding hierarchy, and answer at that node. This gives: (1) a formal,
distribution-free marginal coverage guarantee inherited directly from conformal prediction; (2)
graceful degradation in specificity rather than a binary accept/refuse decision; and (3) retrieved
graph context -- the node's ancestors, children, and curated lateral relations -- that a language
model can be constrained to generate from, which we check with an automatic unsupported-mention
score.

Contributions:
1. A hierarchical conformal gate for image classification that backs off to a graph node instead
   of abstaining, with a marginal coverage guarantee (Section 3).
2. A full open-source pipeline from frozen medical image/text embeddings through calibration,
   gating, and grounded generation, evaluated against calibrated and uncalibrated binary-gate
   baselines and a no-back-off ablation that isolates the hierarchy's contribution (Sections 4-5).
3. [Once run:] An evaluation on NIH ChestX-ray14 including in-distribution risk-coverage behaviour,
   out-of-distribution detection on held-out finding classes, and grounded-report consistency.

## 2. Related Work (draft — citations verified against a November 2026 literature search; re-check
nearer submission, this area moves fast)

**Graph-augmented medical generation.** MedGraphRAG (ACL 2025) is the closest prior system by
name; it is text-only and its "U-Retrieval" is a retrieval traversal scheme, not an uncertainty
mechanism — the two should not be confused despite the similar "U-" naming. R2GenKG builds a
multimodal knowledge graph from report text to reduce hallucination in chest X-ray report
generation. RA-RRG (ACL Findings 2026) retrieves key phrases per image for the same goal. None of
these gates retrieval or generation on a calibrated uncertainty signal.

**Selective prediction and calibration in medical imaging.** Entropy- and confidence-interval-based
rejection has been studied for multi-pathology chest X-ray classification. Temperature scaling
[CITE Guo et al. 2017] and split-conformal prediction [CITE Vovk et al.; CITE Angelopoulos & Bates]
are standard calibration tools we adopt rather than reinvent, applying them for the first time (to
our knowledge) to gate the *specificity* of an answer against a clinical ontology rather than only
its presence or absence.

**Uncertainty-aware medical RAG.** MedTrust-RAG proposes grounded, uncertainty-aware multimodal
RAG with an answer/revise/abstain policy; UR²-MLLM targets uncertainty-aware report generation on
MIMIC-CXR; prior work has studied abstention policies for healthcare RAG more generally. These
systems abstain or revise at the level of the whole answer. Our gate instead operates on the
structure of a finding hierarchy, producing a partial, graph-grounded answer rather than a full
refusal — the two directions are complementary rather than competing.

*(Expand each paragraph to 4-6 sentences with specific numbers/datasets from the cited papers once
you pull full texts; the sources from the November 2026 search are listed at the bottom of this
file.)*

## 3. Method

### 3.1 Clinical finding hierarchy
We organise the 14 ChestX-ray14 finding labels plus "No Finding" into a tree (`ugraphrag/kg.py`):
a root splits into Normal/Abnormal; Abnormal splits into five clinical groups (lung opacity, focal
lung lesion, pleural abnormality, chronic lung change, cardiomediastinal/diaphragm); each group's
children are the leaf findings. Lateral edges (e.g. "pneumonia can present as consolidation")
connect leaves across branches and are not used for back-off, only to enrich the generator's
context. **This hierarchy is an illustrative first draft** (tagged `source="illustrative_v0"` on
every lateral edge) and should be reviewed by a radiologist, or rebuilt from a curated resource
(RadGraph, Chest ImaGenome, RadLex, UMLS), before being presented as clinically authoritative.

### 3.2 Calibrated classification
Frozen image features (BiomedCLIP or a torchxrayvision DenseNet-121) feed a linear probe trained
on a patient-disjoint training split; probe hyperparameters and a temperature-scaling parameter
[CITE Guo 2017] are selected on a disjoint validation split by negative log-likelihood, giving
calibrated class probabilities on held-out images.

### 3.3 Hierarchical conformal gate
On a third, disjoint calibration split we compute split-conformal scores $s_i = 1 - \hat{p}(y_i
\mid x_i)$ and take the $\lceil (n+1)(1-\alpha) \rceil$-th smallest value as threshold $q$ (the LAC
construction [CITE Sadinle et al. / Angelopoulos & Bates]). At test time the prediction set is
$\{k : 1 - \hat p_k \le q\}$ (always including the arg-max class). We take the set's lowest common
ancestor in the hierarchy: if it is a single leaf, we answer at that leaf; if it is an internal
node other than the root, we **back off** and answer at that coarser node, reporting which leaves
remain candidates; if it is the root, we abstain. By construction this node covers the true leaf
with marginal probability at least $1-\alpha$ (treating an abstention as "covered" by the root),
inheriting conformal prediction's standard distribution-free guarantee under the exchangeability
assumption. We compare this (`HierarchicalConformalGate`) against calibrated binary gates
thresholding entropy, max-softmax-probability, or margin at a target answer rate
(`BinaryGate`, matching the original entropy-threshold proposal this project started from), an
always-answer baseline, and a no-back-off ablation that uses the same conformal sets but abstains
whenever the set contains more than one leaf (`SingletonConformalGate`), isolating what the
hierarchy contributes over calibration alone.

### 3.4 Grounded generation and consistency check
The retrieved node's graph neighbourhood (ancestors, children, lateral edges) is rendered as
triples and given to a language model (a template baseline, or any local OpenAI-compatible LLM)
with an instruction to assert only what the triples license. We flag any finding mentioned in the
output that is not among the licensed nodes for that retrieval result (`unsupported_mentions` in
`ugraphrag/generation.py`), after a simple negation check. This measures self-consistency with our
own graph, not clinical correctness, and is reported alongside — not instead of — RadGraph-F1 /
CheXbert-F1 against reference reports and a clinician read, once MIMIC-CXR report text is
available (see Section 5).

## 4. Experimental Setup

*(Fill in once run — see PAPER_PLAN.md Section 2 for the exact command for each item.)*

- Dataset: NIH ChestX-ray14, single-label subset (N = [ ] images, [ ] patients after the
  patient-disjoint 60/10/15/15 train/val/cal/test split), class counts in Table [ ].
- Backbone: BiomedCLIP (or torchxrayvision), frozen, linear probe on top.
- Metrics: accuracy, ECE before/after temperature scaling; AUROC of entropy/MSP/margin/energy for
  detecting classifier error and for OOD detection on [N] held-out classes; risk-coverage curves
  and AURC; the gate table (abstain rate, back-off rate, selective risk, informativeness, answer
  value, empirical marginal coverage vs. target).
- Baselines/ablations: always-answer; binary gate x {entropy, MSP, margin} x {six target
  coverages}; hierarchical conformal x {six alpha values}; singleton-conformal ablation;
  binary gates re-tuned to match the hierarchical gate's abstain rate exactly ("matched_*").

## 5. Results

*(Placeholder. Paste `results/<run>/metrics_summary.csv`, `base_classifier.csv`, and
`ood_gate_behaviour.csv` here, or send them and I will write the prose and pick the figures —
`gate_tradeoff.png` and `risk_coverage.png` are already generated by the script.)*

## 6. Discussion

*(Placeholder — write after Results: does back-off actually buy informativeness at matched risk?
Does the hierarchical gate's near-zero abstain rate, seen already in the synthetic run, replicate
on real data? Where does the gate fail — which classes are under-covered per-class?)*

## 7. Limitations

Single-label simplification of a multi-label disease; hierarchy and lateral edges are an
illustrative first draft needing clinician review; marginal (not per-class) conformal coverage;
unsupported-mention rate measures self-consistency, not clinical truth; NIH ChestX-ray14 labels
are themselves NLP-mined from reports and imperfect.

## 8. Conclusion

*(Placeholder — 3-4 sentences once Results/Discussion are written.)*

## References (sources to format as BibTeX once you pick a venue's citation style)

- Hyun et al., "Medical Graph RAG" (MedGraphRAG), ACL 2025. https://aclanthology.org/2025.acl-long.1381/
- "R2GenKG: Hierarchical Multi-modal Knowledge Graph for LLM-based Radiology Report Generation." https://arxiv.org/pdf/2508.03426
- "RA-RRG: Retrieval-Augmented Radiology Report Generation," ACL Findings 2026. https://aclanthology.org/2026.findings-acl.247.pdf
- "Multi-pathology chest X-ray classification with rejection mechanisms." https://arxiv.org/pdf/2509.10348
- "UR²-MLLM: Uncertainty-aware Report generation." https://arxiv.org/pdf/2608.22217
- "MedTrust-RAG: A Grounded, Uncertainty-Aware and Self-Verifying Multimodal Framework." https://www.researchgate.net/publication/413117539
- "Energy Landscapes Enable Reliable Abstention in RAG for Healthcare." https://arxiv.org/pdf/2509.04482
- Guo, Pleiss, Sun, Weinberger, "On Calibration of Modern Neural Networks," ICML 2017.
- Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free
  Uncertainty Quantification," 2021/2023 (tutorial/review — standard conformal-prediction cite).
- Wang, Peng, Lu, Bagheri, Summers, "ChestX-ray8," CVPR 2017 (the ChestX-ray14 dataset paper).
- Johnson et al., "MIMIC-CXR," Scientific Data 2019.

[Re-run the literature search closer to submission — this subfield is moving quickly and newer
directly-competing work may appear.]
