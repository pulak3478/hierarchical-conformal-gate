"""Chest X-ray knowledge graph: a finding hierarchy plus lateral relations.

The graph has two kinds of edges:

* ``is_a`` edges (child -> parent) form a tree. The leaves are the label set a
  classifier predicts. Inner nodes are clinically coarser groups ("Lung
  opacity", "Pleural abnormality", ...). The hierarchy is what lets the
  retriever *back off* to a coarser node when the classifier cannot separate
  two leaves, instead of only answering or abstaining.
* lateral edges (``associated_with``, ``may_cause``, ...) connect leaves.

IMPORTANT: the hierarchy and the lateral edges below are an ILLUSTRATIVE v0
written for this project. They are modelling choices, not clinical ground
truth. Before you publish, have a radiologist review them or rebuild them from
a curated source (RadGraph, Chest ImaGenome, RadLex, UMLS) and say so in the
paper. ``ChestKG`` accepts any hierarchy / lateral list, so swapping is easy.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx

ROOT = "Chest finding"
NO_FINDING = "No Finding"

# The 14 pathology labels of NIH ChestX-ray14, plus "No Finding".
CXR14_FINDINGS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]
LEAVES: List[str] = [NO_FINDING] + CXR14_FINDINGS

HIERARCHY: Dict[str, List[str]] = {
    ROOT: ["Normal", "Abnormal"],
    "Normal": [NO_FINDING],
    "Abnormal": [
        "Lung opacity", "Focal lung lesion", "Pleural abnormality",
        "Chronic lung change", "Cardiomediastinal or diaphragm",
    ],
    "Lung opacity": ["Infiltration", "Consolidation", "Pneumonia", "Edema", "Atelectasis"],
    "Focal lung lesion": ["Mass", "Nodule"],
    "Pleural abnormality": ["Effusion", "Pneumothorax", "Pleural_Thickening"],
    "Chronic lung change": ["Emphysema", "Fibrosis"],
    "Cardiomediastinal or diaphragm": ["Cardiomegaly", "Hernia"],
}

# (head, relation, tail). Illustrative; needs radiologist review.
LATERAL: List[Tuple[str, str, str]] = [
    ("Pneumonia", "can_present_as", "Consolidation"),
    ("Pneumonia", "may_cause", "Effusion"),
    ("Edema", "associated_with", "Cardiomegaly"),
    ("Edema", "associated_with", "Effusion"),
    ("Cardiomegaly", "associated_with", "Effusion"),
    ("Atelectasis", "associated_with", "Effusion"),
    ("Emphysema", "risk_factor_for", "Pneumothorax"),
    ("Fibrosis", "coexists_with", "Emphysema"),
    ("Mass", "differential_of", "Nodule"),
]

DISPLAY = {
    "Pleural_Thickening": "pleural thickening",
    "Effusion": "pleural effusion",
    "No Finding": "no acute finding",
}

# Surface forms used to detect which KG nodes a generated text mentions.
SYNONYMS: Dict[str, List[str]] = {
    "Atelectasis": ["atelectasis", "atelectatic", "volume loss"],
    "Cardiomegaly": ["cardiomegaly", "enlarged heart", "enlarged cardiac silhouette"],
    "Effusion": ["pleural effusion", "effusion"],
    "Infiltration": ["infiltration", "infiltrate", "infiltrates"],
    "Mass": ["mass"],
    "Nodule": ["nodule", "nodular opacity"],
    "Pneumonia": ["pneumonia"],
    "Pneumothorax": ["pneumothorax"],
    "Consolidation": ["consolidation", "consolidative"],
    "Edema": ["edema", "pulmonary edema"],
    "Emphysema": ["emphysema", "emphysematous"],
    "Fibrosis": ["fibrosis", "fibrotic"],
    "Pleural_Thickening": ["pleural thickening"],
    "Hernia": ["hernia", "hiatal hernia"],
    "No Finding": ["no acute finding", "no finding", "normal chest", "no acute abnormality"],
    "Lung opacity": ["lung opacity", "airspace opacity", "lung opacities"],
    "Focal lung lesion": ["focal lung lesion", "lung lesion"],
    "Pleural abnormality": ["pleural abnormality"],
    "Chronic lung change": ["chronic lung change"],
    "Cardiomediastinal or diaphragm": ["cardiomediastinal", "diaphragmatic abnormality"],
}


class ChestKG:
    """Hierarchy (tree) + lateral relations over a fixed leaf label set."""

    def __init__(
        self,
        hierarchy: Optional[Dict[str, List[str]]] = None,
        lateral: Optional[Sequence[Tuple[str, str, str]]] = None,
        leaves: Optional[Sequence[str]] = None,
        root: str = ROOT,
    ):
        hierarchy = HIERARCHY if hierarchy is None else hierarchy
        lateral = LATERAL if lateral is None else lateral
        self.root = root
        self.g = nx.DiGraph()
        self.parent: Dict[str, str] = {}
        self.children: Dict[str, List[str]] = {}
        for p, kids in hierarchy.items():
            self.g.add_node(p)
            for c in kids:
                if c in self.parent:
                    raise ValueError(f"{c!r} has two parents; hierarchy must be a tree")
                self.g.add_edge(c, p, relation="is_a", source="curated_v0")
                self.parent[c] = p
                self.children.setdefault(p, []).append(c)
        if root in self.parent:
            raise ValueError("root must not have a parent")
        inferred = [n for n in self.g.nodes if n not in self.children]
        if leaves is None:
            leaves = [n for n in LEAVES if n in inferred] + [n for n in inferred if n not in LEAVES]
        if set(leaves) != set(inferred):
            raise ValueError(f"leaves {sorted(set(leaves) ^ set(inferred))} disagree with the hierarchy")
        self.leaves: List[str] = list(leaves)
        self.leaf_index: Dict[str, int] = {n: i for i, n in enumerate(self.leaves)}
        for h, r, t in lateral:
            if h not in self.g or t not in self.g:
                raise ValueError(f"lateral edge references unknown node: {(h, r, t)}")
            self.g.add_edge(h, t, relation=r, source="illustrative_v0")

    # ---- tree queries -------------------------------------------------
    def ancestors(self, n: str) -> List[str]:
        out = []
        while n in self.parent:
            n = self.parent[n]
            out.append(n)
        return out

    def path_to_root(self, n: str) -> List[str]:
        return [n] + self.ancestors(n)

    def depth(self, n: str) -> int:
        return len(self.ancestors(n))

    def is_ancestor_or_self(self, a: str, b: str) -> bool:
        """True if ``a`` is ``b`` or an ancestor of ``b`` (i.e. a covers b)."""
        return a in self.path_to_root(b)

    def lca(self, nodes: Iterable[str]) -> str:
        nodes = list(nodes)
        if not nodes:
            raise ValueError("lca of empty set")
        chain = self.path_to_root(nodes[0])
        common = set(chain)
        for n in nodes[1:]:
            common &= set(self.path_to_root(n))
        for n in chain:  # deepest first
            if n in common:
                return n
        return self.root

    @lru_cache(maxsize=None)
    def _subtree_leaves(self, n: str) -> Tuple[str, ...]:
        if n not in self.children:
            return (n,)
        out: List[str] = []
        for c in self.children[n]:
            out.extend(self._subtree_leaves(c))
        return tuple(out)

    def subtree_leaves(self, n: str) -> List[str]:
        return list(self._subtree_leaves(n))

    def informativeness(self, n: str) -> float:
        """1.0 for a leaf, 0.0 for the root: 1 - log|subtree| / log K."""
        k = len(self.leaves)
        if k <= 1:
            return 1.0
        return 1.0 - math.log(len(self._subtree_leaves(n))) / math.log(k)

    # ---- retrieval ----------------------------------------------------
    def triples(self, anchor: str, hops: int = 1, include_ancestors: bool = True,
                include_children: bool = True) -> List[Tuple[str, str, str]]:
        """Triples around ``anchor``: its is_a chain, its children, and lateral
        neighbours within ``hops``."""
        out: List[Tuple[str, str, str]] = []
        seen = set()

        def add(t):
            if t not in seen:
                seen.add(t)
                out.append(t)

        if include_ancestors:
            n = anchor
            while n in self.parent:
                add((n, "is_a", self.parent[n]))
                n = self.parent[n]
        if include_children and anchor in self.children:
            for c in self.children[anchor]:
                add((c, "is_a", anchor))
        frontier, visited = {anchor}, {anchor}
        for _ in range(hops):
            nxt = set()
            for n in frontier:
                for u, v, d in self.g.out_edges(n, data=True):
                    if d["relation"] != "is_a":
                        add((u, d["relation"], v))
                        nxt.add(v)
                for u, v, d in self.g.in_edges(n, data=True):
                    if d["relation"] != "is_a":
                        add((u, d["relation"], v))
                        nxt.add(u)
            frontier = nxt - visited
            visited |= nxt
        return out

    @staticmethod
    def display(n: str) -> str:
        return DISPLAY.get(n, n.replace("_", " ").lower())

    def triples_text(self, triples: Sequence[Tuple[str, str, str]]) -> str:
        return "\n".join(f"({self.display(h)}) --[{r}]--> ({self.display(t)})" for h, r, t in triples)

    # ---- utilities ----------------------------------------------------
    def restrict(self, leaves: Sequence[str]) -> "ChestKG":
        """Sub-KG keeping only the given leaves (for datasets with fewer labels)."""
        keep_leaves = set(leaves)
        unknown = keep_leaves - set(self.leaves)
        if unknown:
            raise ValueError(f"unknown leaves: {sorted(unknown)}")

        def alive(n: str) -> bool:
            return any(l in keep_leaves for l in self._subtree_leaves(n))

        hier = {p: [c for c in kids if alive(c)] for p, kids in self.children.items() if alive(p)}
        kept = set(hier) | {c for kids in hier.values() for c in kids}
        lat = [(h, r, t) for h, t, d in self.g.edges(data=True)
               for r in [d["relation"]] if r != "is_a" and h in kept and t in kept]
        return ChestKG(hier, lat, leaves=[l for l in self.leaves if l in keep_leaves], root=self.root)

    def vocabulary(self) -> Dict[str, List[str]]:
        return {n: SYNONYMS.get(n, [self.display(n)]) for n in self.g.nodes if n != self.root}
