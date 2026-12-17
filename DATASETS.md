# Datasets

I'm not able to download these for you — ChestX-ray14 needs a browser download and MIMIC-CXR
needs identity-verified credentialing tied to **you**. Here's exactly what to get and how.

## 1. NIH ChestX-ray14 (start here — open, no credentialing)

- 112,120 frontal chest X-rays, 14 finding labels (multi-label) + "No Finding", ~30,805 patients.
- Official page: https://nihcc.app.box.com/v/ChestXray-NIHCC
- Also mirrored on Kaggle ("nih-chest-xrays/data") and Academic Torrents.
- Download `Data_Entry_2017.csv` (or `Data_Entry_2017_v2020.csv`) and the 12 `images_0XX.tar.gz`
  archives (~42 GB total). Extract into one folder — `ugraphrag/data.py` indexes it recursively,
  so sub-folders are fine.
- License: NIH Clinical Center, free for research use.
- Known limits to state in your paper: labels are NLP-mined from reports (noisy), there is
  class imbalance (`No Finding` dominates), and some adult/pediatric and projection metadata is
  missing. `BBox_List_2017.csv` has ~1,000 bounding boxes if you want localization later.

```
python scripts/extract_features.py --nih-csv data/nih/Data_Entry_2017.csv \
    --image-root data/nih/images --encoder biomedclip --per-class 500 \
    --out data/features_biomedclip.npz
```

## 2. MIMIC-CXR / MIMIC-CXR-JPG (needed for free-text reports, RadGraph/CheXbert eval)

- 377,110 images, 227,835 studies, with the original radiology reports — this is what you need
  for real report-generation evaluation (not just single-label classification).
- Home: https://physionet.org/content/mimic-cxr-jpg/
- Access requires, **in order**: (1) a credentialed PhysioNet account, (2) completing the CITI
  "Data or Specimens Only Research" training course (free, ~3-4 hrs) and uploading the
  certificate, (3) signing the data use agreement, (4) your institutional supervisor
  co-signing as sponsor. Approval commonly takes 1-3 weeks — start this now, in parallel with
  everything else, given your dissertation timeline.
- Chest ImaGenome (https://physionet.org/content/chest-imagenome/) sits on top of MIMIC-CXR and
  gives you a pre-built scene graph (anatomical regions + relations) — directly useful as a
  stronger KG than the hand-written one here, once you're credentialed.

## 3. Medical vision-language backbone

- **BiomedCLIP** (recommended): `hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`,
  loaded via `open_clip`. Gives you both an image tower and a text tower, so you can do the
  zero-shot image-vs-KG-node matching the original draft wanted, as a baseline against the
  trained linear probe.
- **torchxrayvision** `densenet121-res224-all`: an image-only DenseNet-121 pretrained on a pool
  of chest X-ray datasets; simpler and faster, no text tower.
- Install PyTorch per https://pytorch.org/get-started/locally/ first (CPU is fine for a linear
  probe over frozen features — you don't need to fine-tune the backbone), then:
  `pip install open_clip_torch transformers` or `pip install torchxrayvision scikit-image`.

## 4. Local LLM for report generation (optional — a template generator is included and needs none of this)

- LM Studio (GUI) or Ollama, serving an OpenAI-compatible endpoint, e.g. BioMistral-7B,
  Llama-3-8B-Instruct, or Meditron-7B, quantized (Q4/Q5) if you're on a laptop GPU or CPU.
  `scripts/generate_reports.py --llm --base-url http://localhost:1234/v1 --model <name>`.
- Keep any patient-derived text local — don't send MIMIC-CXR report text to a hosted API.

## What's already here, no download needed

- A full synthetic data generator (`ugraphrag/data.py: make_synthetic`) so every script in this
  project runs today with `--synthetic`, before you have any of the above. Good for validating
  the pipeline and for a reviewer to reproduce your code path without PhysioNet access.
