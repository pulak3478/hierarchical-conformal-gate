"""Generate IU X-Ray reports conditioned on the hierarchical conformal gate,
using MedGemma 2 (4-bit OpenVINO) on CPU.

For each seed, alpha, and method, run the gate, build a structured prompt from
the gate's answer, and generate a report with MedGemma 2.

Output: results/generated_reports_medgemma.json
  { seed: { alpha: { method: [ {test_idx, global_idx, gate_node, gate_status,
                                prompt, generated, generated_raw}, ... ] } } }

Note: the `generated` field is post-processed (explanation/note/rationale cut
off). The `generated_raw` field preserves the model's full output for auditing.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor
from optimum.intel.openvino import OVModelForVisualCausalLM

from ugraphrag import (AlwaysAnswerGate, ChestKG, HierarchicalConformalGate,
                       SingletonConformalGate)
from ugraphrag.pipeline import fit_pipeline


MODEL_ID = "vishnu0967/medgemma-1.5-4b-it-openvino-int4"

# Trailing sections MedGemma emits when it goes off-script
_CUT_MARKERS = ("**Explanation:**", "**Note:**", "**Rationale:**", "\n\n**")

# Appended to every prompt branch to keep MedGemma on-task
_OUTPUT_CONSTRAINT = (
    " Output ONLY the Findings section as a single short paragraph of 1-2 sentences. "
    "Do NOT include an Explanation, Note, Rationale, or any commentary after the findings. "
    "Do NOT define the finding. Do NOT add disclaimers. Do NOT describe the image generically."
)


def build_prompt_text(gate_node: str, gate_status: str) -> str:
    """Structured prompt matched to MedGemma's instruction style.

    Branch order matters:
      1. UNGATED first - no gate, no node, generic prompt.
      2. ABSTAIN   - gate refused; cautious generic prompt.
      3. BACKOFF   - parent-level answer, describe at category level.
      4. LEAF      - specific finding, describe directly.
    """
    if gate_status == "UNGATED":
        base = (
            "You are completing a structured chest X-ray report. "
            "Write the Findings section describing any abnormalities you see."
        )
    elif gate_status == "ABSTAIN":
        base = (
            "You are completing a structured chest X-ray report. "
            "The classifier is uncertain and has not identified a specific finding. "
            "Write a cautious Findings section describing only general chest appearance."
        )
    elif gate_status == "BACKOFF":
        base = (
            "You are completing a structured chest X-ray report. "
            f"The primary finding is a category that includes: {gate_node.lower()}. "
            "Write the Findings section describing this category-level finding "
            "without naming a specific subtype."
        )
    else:  # LEAF
        base = (
            "You are completing a structured chest X-ray report. "
            f"The primary finding has been determined by a classifier as: {gate_node.lower()}. "
            "Write the Findings section of the report describing this finding."
        )
    return base + _OUTPUT_CONSTRAINT


def _clean_generated(text: str) -> str:
    """Cut MedGemma's off-task trailing explanation / note / rationale.

    Returns the report portion only. If no marker is found, returns the
    original text stripped.
    """
    if not text:
        return text
    for marker in _CUT_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features_iu_xray.npz")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--max-test", type=int, default=None,
                    help="limit test set per method (for quick verification)")
    ap.add_argument("--skip-ungated", action="store_true",
                    help="skip the ungated baseline (for quick verification)")
    ap.add_argument("--out", default="results/generated_reports_medgemma.json")
    args = ap.parse_args()

    print("Loading MedGemma 2 (4-bit OpenVINO, CPU) ...")
    model = OVModelForVisualCausalLM.from_pretrained(MODEL_ID, device="CPU")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    print("MedGemma 2 loaded.")

    z = np.load(args.features, allow_pickle=True)
    X = z["X"]
    y_raw = z["y"]
    pid = z["patient_id"]
    leaves = list(z["leaves"])
    if "paths" not in z.files:
        raise SystemExit("features .npz has no 'paths' key; re-run extract_features.py with the patch")
    paths = list(z["paths"])

    kg = ChestKG()
    # Map feature-file leaves to KG leaves; 'Other' → 'No Finding' (matches run_experiment.py)
    kg_leaves = list(kg.leaves)
    remap = np.array([
        kg_leaves.index(l) if l in kg_leaves
        else kg_leaves.index("No Finding")  # 'Other' → No Finding
        for l in leaves
    ])
    y = remap[y_raw]

    all_results = {}
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===")
        fp = fit_pipeline(X, y, pid, kg, seed=seed, classifier="probe")
        P_cal, y_cal = fp.split("cal")
        te = fp.ix["test"]
        P_te = fp.probs(te)
        all_results[seed] = {}

        for alpha in args.alphas:
            hg = HierarchicalConformalGate(kg).fit(P_cal, y_cal, alpha)
            sg = SingletonConformalGate(kg).fit(P_cal, y_cal, alpha)
            always = AlwaysAnswerGate(kg)

            methods = {
                "always": always.retrieve_batch(P_te),
                "conformal_singleton": sg.retrieve_batch(P_te),
                "conformal_hier": hg.retrieve_batch(P_te),
            }

            if not args.skip_ungated:
                ungated_results = [
                    type("R", (), {"node": None, "status": "UNGATED", "answered": True})()
                    for _ in P_te
                ]
                methods["ungated"] = ungated_results

            for method_name, results in methods.items():
                n = len(results) if args.max_test is None else min(len(results), args.max_test)
                entries = []
                for i in tqdm(range(n), desc=f"seed{seed} a={alpha} {method_name}"):
                    res = results[i]
                    global_idx = int(te[i])
                    img_path = paths[global_idx]

                    gate_node = res.node if (res.node is not None) else "No Finding"
                    gate_status = res.status
                    prompt_text = build_prompt_text(gate_node, gate_status)

                    img = Image.open(img_path).convert("RGB")
                    messages = [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {"type": "image", "image": img},
                        ],
                    }]
                    chat_prompt = processor.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False
                    )
                    inputs = processor(text=chat_prompt, images=img, return_tensors="pt")
                    with torch.inference_mode():
                        out = model.generate(
                            **inputs,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                        )
                    raw = processor.decode(
                        out[0][inputs["input_ids"].shape[-1]:],
                        skip_special_tokens=True,
                    ).strip()
                    gen = _clean_generated(raw)

                    entries.append({
                        "test_idx": i,
                        "global_idx": global_idx,
                        "gate_node": gate_node,
                        "gate_status": gate_status,
                        "prompt": prompt_text,
                        "generated": gen,
                        "generated_raw": raw,
                    })
                all_results[seed].setdefault(alpha, {})[method_name] = entries

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()