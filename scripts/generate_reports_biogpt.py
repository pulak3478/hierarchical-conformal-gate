"""Generate IU X-Ray reports conditioned on the hierarchical conformal gate.

For each seed, alpha, and method, run the gate, build a prompt from the
gate's answer, and generate a report with BioGPT (CPU).

Output: results/generated_reports_biogpt.json
  { seed: { alpha: { method: [ {uid, gate_status, gate_node, prompt, generated}, ... ] } } }
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import torch
from transformers import BioGptForCausalLM, BioGptTokenizer
from tqdm import tqdm

from ugraphrag import (AlwaysAnswerGate, ChestKG, HierarchicalConformalGate,
                       SingletonConformalGate)
from ugraphrag.pipeline import fit_pipeline


def build_prompt(gate_node: str, gate_status: str) -> str:
    """Prompt matched to the language style observed in IU X-Ray findings."""
    if gate_status == "ABSTAIN":
        return "Findings: No acute cardiopulmonary abnormality is identified. The lungs are clear."
    elif gate_status == "BACKOFF":
        # parent: describe at the parent level, do not name a leaf
        return f"Findings: There is evidence of {gate_node.lower()}."
    else:  # LEAF
        return f"Findings: The image shows {gate_node.lower()}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features_iu_xray.npz")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--max-new-tokens", type=int, default=60)
    ap.add_argument("--out", default="results/generated_reports_biogpt.json")
    args = ap.parse_args()

    print("Loading MedGemma 2 (4-bit OpenVINO on CPU) …")
    from optimum.intel.openvino import OVModelForVisualCausalLM
    from transformers import AutoProcessor
    from PIL import Image

    MODEL_ID = "vishnu0967/medgemma-1.5-4b-it-openvino-int4"
    model = OVModelForVisualCausalLM.from_pretrained(MODEL_ID, device="CPU")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    tokenizer = processor.tokenizer  # for eos_token_id
    print("MedGemma 2 loaded.")

    z = np.load(args.features, allow_pickle=True)
    X = z["X"]; y_raw = z["y"]; pid = z["patient_id"]; leaves = list(z["leaves"])
    kg = ChestKG()
    remap = np.array([kg.leaves.index(l) for l in leaves])
    y = remap[y_raw]

    all_results = {}
    for seed in args.seeds:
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

            for method_name, results in methods.items():
                entries = []
                for i, res in enumerate(tqdm(results, desc=f"seed{seed} a={alpha} {method_name}")):
                    gate_node = res.node if (res.node is not None) else "No Finding"
                    gate_status = res.status
                    prompt = build_prompt(gate_node, gate_status)
                    inputs = tokenizer(prompt, return_tensors="pt")
                    with torch.no_grad():
                        out = model.generate(
                            **inputs, max_new_tokens=args.max_new_tokens,
                            do_sample=False, pad_token_id=tokenizer.eos_token_id,
                        )
                    gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                           skip_special_tokens=True).strip()l_tokens=True).strip()
                    entries.append({
                        "test_idx": i,
                        "gate_node": gate_node,
                        "gate_status": gate_status,
                        "prompt": prompt,
                        "generated": gen,
                    })
                all_results[seed].setdefault(alpha, {})[method_name] = entries

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()