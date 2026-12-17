"""Grounded generation and a KG-consistency check.

Two generators:
  TemplateGenerator : deterministic, offline, no LLM (use it for tests and as a
                      'floor' baseline)
  LocalLLMGenerator : any OpenAI-compatible server (LM Studio, vLLM, Ollama)

KG-consistency (``unsupported_mentions``) counts findings a text mentions that
the retrieved graph context does NOT license. It is a cheap, deterministic
*grounding* check against YOUR OWN graph. It does not measure clinical
correctness. For the paper also report RadGraph-F1 / CheXbert-F1 against
reference reports and a small clinician review (see PAPER_PLAN.md).
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .kg import ChestKG, NO_FINDING
from .retriever import RetrievalResult

SYSTEM_PROMPT = (
    "You are a careful radiology assistant. You only restate what the provided "
    "knowledge-graph facts support. You never name a finding that is not in the "
    "facts. You are not a substitute for a clinician."
)

NEGATION = re.compile(r"\b(no|not|without|negative for|absence of|rule[sd]? out|free of)\b[^.;]{0,40}$")


def build_prompt(kg: ChestKG, res: RetrievalResult) -> str:
    facts = kg.triples_text(res.triples) or "(no relations)"
    if res.status == "LEAF":
        scope = f"The image-level evidence points to ONE specific finding: {kg.display(res.node)}."
    else:
        opts = ", ".join(kg.display(x) for x in res.pred_set)
        scope = (f"The image-level evidence cannot separate these findings: {opts}. "
                 f"Describe only the shared category '{kg.display(res.node)}' and say the specific "
                 f"finding is undetermined.")
    return (
        f"{scope}\n\nGraph facts:\n{facts}\n\n"
        "Write 2-3 sentences for the report. Use only the findings listed in the graph facts. "
        "State uncertainty plainly. Do not give treatment advice."
    )


class TemplateGenerator:
    """No-LLM generator: renders the retrieved node as a hedged sentence."""

    def __init__(self, kg: ChestKG):
        self.kg = kg

    def generate(self, res: RetrievalResult) -> str:
        if not res.answered:
            return "Findings are indeterminate on this image; flagged for radiologist review."
        d = self.kg.display
        if res.node == NO_FINDING:
            return "No acute finding is identified."
        if res.status == "LEAF":
            lat = [(h, r, t) for h, r, t in res.triples if r != "is_a"]
            s = f"Findings are most consistent with {d(res.node)}."
            if lat:
                h, r, t = lat[0]
                other = t if h == res.node else h
                s += f" This can be associated with {d(other)}."
            return s
        opts = ", ".join(d(x) for x in res.pred_set)
        return (f"There is a {d(res.node)}; the specific finding ({opts}) "
                f"cannot be determined from the image alone.")


class LocalLLMGenerator:
    def __init__(self, kg: ChestKG, base_url: str = "http://localhost:1234/v1",
                 api_key: str = "lm-studio", model: str = "local-model",
                 temperature: float = 0.1, max_tokens: int = 200):
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install openai (only needed for LocalLLMGenerator)") from e
        self.kg = kg
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def generate(self, res: RetrievalResult) -> str:
        if not res.answered:
            return "Findings are indeterminate on this image; flagged for radiologist review."
        r = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature, max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": build_prompt(self.kg, res)}],
        )
        return r.choices[0].message.content.strip()


# ---- KG-consistency ------------------------------------------------------
def mentioned_nodes(kg: ChestKG, text: str) -> Set[str]:
    """KG nodes asserted (not negated) in ``text``. Naive negation window."""
    t = text.lower()
    found: Set[str] = set()
    for node, forms in kg.vocabulary().items():
        for f in forms:
            for m in re.finditer(r"\b" + re.escape(f.lower()) + r"\b", t):
                before = t[max(0, m.start() - 45):m.start()]
                if node != NO_FINDING and NEGATION.search(before):
                    continue
                found.add(node)
    return found


def licensed_nodes(kg: ChestKG, res: RetrievalResult) -> Set[str]:
    """Nodes a faithful text may mention for this retrieval result."""
    if not res.answered:
        return set()
    ok: Set[str] = set()
    for h, _, t in res.triples:
        ok.add(h); ok.add(t)
    if res.node:
        ok.add(res.node)
        ok.update(kg.path_to_root(res.node))
        ok.update(res.pred_set)
    ok.discard(kg.root)
    return ok


def unsupported_mentions(kg: ChestKG, text: str, res: RetrievalResult) -> Set[str]:
    """Findings mentioned in ``text`` that the retrieved context does not license."""
    return mentioned_nodes(kg, text) - licensed_nodes(kg, res)
