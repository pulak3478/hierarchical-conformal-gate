"""Grounding metric: does the gate's answer match the radiologist's report text?

Only meaningful on datasets that ship radiology reports (IU X-Ray).
For ChestX-ray14, pass reports=None and this module is skipped.

Design
------
For each answered case (LEAF or BACKOFF), we check whether the report text
mentions the answer's finding or a synonym. This is keyword+synonym matching,
not entailment. It is deliberately simple and transparent so that the Methods
section can describe exactly what was measured.

Synonyms are derived from common radiology phrasings for each KG finding.
"""
from __future__ import annotations

import re


# Per-KG-finding synonyms. Lowercase, matched as whole words where possible.
SYNONYMS = {
    "No Finding": ["no acute", "no focal", "no evidence", "normal", "unremarkable",
                   "clear lung", "clear lungs", "no active disease", "no consolidation"],
    "Atelectasis": ["atelecta", "atelectatic", "collapse", "collapse of"],
    "Cardiomegaly": ["cardiomegaly", "enlarged heart", "enlarged cardiac",
                     "cardiac enlargement", "heart size", "heart is enlarged",
                     "enlarged silhouette", "borderline cardiomegaly"],
    "Effusion": ["effusion", "pleural fluid", "blunting of the costophrenic"],
    "Emphysema": ["emphysema", "emphysematous", "hyperinflated", "hyperinflation"],
    "Fibrosis": ["fibrosis", "fibrotic", "scarring", "scar", "granuloma", "granulomatous",
                 "chronic changes"],
    "Edema": ["edema", "pulmonary congestion", "congestion", "vascular congestion",
              "interstitial edema", "pulmonary edema"],
    "Infiltration": ["infiltrate", "infiltration", "opacity", "opacities", "consolidation",
                     "airspace disease", "air-space disease", "airspace opacity"],
    "Lung Opacity": ["opacity", "opacities", "infiltrate", "consolidation"],
    # KG leaves not in IU X-Ray but included for completeness
    "Mass": ["mass", "large lesion"],
    "Nodule": ["nodule", "nodular"],
    "Pneumonia": ["pneumonia", "infectious", "infection"],
    "Pneumothorax": ["pneumothorax", "collapsed lung", "lung collapse"],
    "Consolidation": ["consolidation", "consolidated"],
    "Pleural_Thickening": ["pleural thickening", "pleural thickening "],
    "Hernia": ["hernia", "hiatal hernia", "diaphragmatic hernia"],
}


def _mentions(report_lower, finding):
    """Does the report mention the finding or one of its synonyms?"""
    syns = SYNONYMS.get(finding, [finding.lower()])
    for syn in syns:
        # match the synonym as a phrase (escape regex chars)
        pattern = r"\b" + re.escape(syn) + r"\b"
        if re.search(pattern, report_lower):
            return True
    return False


def compute_grounding(gate_results, reports, kg):
    """Compute grounding rate for a batch of gate results.

    Parameters
    ----------
    gate_results : list of GateResult (with .answered, .status, .node)
    reports : list[str]    one report per test case, in the same order as gate_results
    kg : ChestKG

    Returns
    -------
    dict with:
        grounding_rate : float   fraction of answered cases where report mentions the answer
        n_grounded     : int
        n_scored       : int     number of answered cases (denominator)
        n_abstained    : int
    """
    if reports is None or len(reports) != len(gate_results):
        raise ValueError(f"length mismatch: {len(gate_results)} results, "
                         f"{len(reports) if reports is not None else 'None'} reports")

    n_grounded = 0
    n_scored = 0
    n_abstained = 0
    for res, rep in zip(gate_results, reports):
        if not res.answered:
            n_abstained += 1
            continue
        n_scored += 1
        if not isinstance(rep, str) or not rep.strip():
            continue  # empty report cannot ground anything; not counted as grounded
        rep_lower = rep.lower()
        if _mentions(rep_lower, res.node):
            n_grounded += 1

    return {
        "grounding_rate": float(n_grounded) / max(n_scored, 1),
        "n_grounded": n_grounded,
        "n_scored": n_scored,
        "n_abstained": n_abstained,
    }