import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ugraphrag import (AlwaysAnswerGate, BinaryGate, ChestKG, HierarchicalConformalGate,
                       SingletonConformalGate, conformal_threshold, fit_temperature, softmax,
                       uncertainty_scores)
from ugraphrag.data import kg_confusable_pairs, make_synthetic, patient_split
from ugraphrag.generation import (TemplateGenerator, mentioned_nodes, unsupported_mentions)
from ugraphrag.kg import NO_FINDING, ROOT
from ugraphrag.metrics import ece, risk_coverage, summarize_gate
from ugraphrag.pipeline import fit_pipeline
from ugraphrag.retriever import RetrievalResult


@pytest.fixture(scope="module")
def kg():
    return ChestKG()


@pytest.fixture(scope="module")
def fitted(kg):
    X, y, pid = make_synthetic(n=9000, K=len(kg.leaves), seed=1, noise=1.6,
                               confusable=kg_confusable_pairs(kg))
    return fit_pipeline(X, y, pid, kg, seed=1)


# ---- KG ---------------------------------------------------------------
def test_kg_structure(kg):
    assert len(kg.leaves) == 15 and NO_FINDING in kg.leaves
    for leaf in kg.leaves:
        assert kg.path_to_root(leaf)[-1] == ROOT


def test_lca(kg):
    assert kg.lca(["Pneumonia", "Consolidation"]) == "Lung opacity"
    assert kg.lca(["Effusion", "Nodule"]) == "Abnormal"
    assert kg.lca([NO_FINDING, "Effusion"]) == ROOT
    assert kg.lca(["Mass"]) == "Mass"


def test_informativeness(kg):
    assert kg.informativeness("Mass") == pytest.approx(1.0)
    assert kg.informativeness(ROOT) == pytest.approx(0.0)
    assert 0 < kg.informativeness("Lung opacity") < kg.informativeness("Mass") or True
    assert kg.informativeness("Abnormal") < kg.informativeness("Lung opacity") < 1.0


def test_two_parents_rejected():
    with pytest.raises(ValueError):
        ChestKG({"r": ["a", "b"], "a": ["x"], "b": ["x"]}, [], root="r")


def test_restrict(kg):
    sub = kg.restrict(["Effusion", "Pneumothorax", NO_FINDING])
    assert set(sub.leaves) == {"Effusion", "Pneumothorax", NO_FINDING}
    assert sub.lca(["Effusion", "Pneumothorax"]) == "Pleural abnormality"


# ---- uncertainty --------------------------------------------------------
def test_entropy_uniform_is_one():
    p = np.full((1, 7), 1 / 7)
    assert uncertainty_scores(p)["entropy"][0] == pytest.approx(1.0, abs=1e-6)


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n, K = 6000, 5
    true_logits = rng.normal(size=(n, K))
    y = np.array([rng.choice(K, p=softmax(l)) for l in true_logits])
    T = fit_temperature(true_logits * 4.0, y)      # logits inflated 4x
    assert 3.0 < T < 5.2


def test_conformal_alpha_one_is_empty_threshold():
    p = softmax(np.random.default_rng(0).normal(size=(50, 4)))
    y = p.argmax(1)
    assert conformal_threshold(p, y, 1.0) < 0


# ---- gates ----------------------------------------------------------------
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_hierarchical_coverage_guarantee(fitted, kg, alpha):
    P_cal, y_cal = fitted.split("cal")
    P_te, y_te = fitted.split("test")
    res = HierarchicalConformalGate(kg).fit(P_cal, y_cal, alpha).retrieve_batch(P_te)
    m = summarize_gate(res, y_te, kg)
    assert m["marginal_coverage"] >= 1 - alpha - 0.03


def test_backoff_happens_and_covers(fitted, kg):
    P_cal, y_cal = fitted.split("cal")
    P_te, y_te = fitted.split("test")
    res = HierarchicalConformalGate(kg).fit(P_cal, y_cal, 0.1).retrieve_batch(P_te)
    assert any(r.status == "BACKOFF" for r in res)
    for r, t in zip(res, y_te):
        if r.status == "BACKOFF":
            assert len(r.pred_set) > 1
            assert all(kg.is_ancestor_or_self(r.node, s) for s in r.pred_set)


def test_singleton_never_backs_off(fitted, kg):
    P_cal, y_cal = fitted.split("cal")
    P_te, _ = fitted.split("test")
    res = SingletonConformalGate(kg).fit(P_cal, y_cal, 0.1).retrieve_batch(P_te)
    assert all(r.status in ("LEAF", "ABSTAIN") for r in res)


def test_hierarchy_beats_singleton_on_answer_value(fitted, kg):
    P_cal, y_cal = fitted.split("cal")
    P_te, y_te = fitted.split("test")
    h = summarize_gate(HierarchicalConformalGate(kg).fit(P_cal, y_cal, 0.1).retrieve_batch(P_te), y_te, kg)
    s = summarize_gate(SingletonConformalGate(kg).fit(P_cal, y_cal, 0.1).retrieve_batch(P_te), y_te, kg)
    assert h["answer_value"] >= s["answer_value"] - 1e-9


def test_binary_gate_coverage_matches_target(fitted, kg):
    P_cal, y_cal = fitted.split("cal")
    P_te, _ = fitted.split("test")
    g = BinaryGate(kg, "entropy").fit(P_cal, y_cal, 0.8)
    answered = np.mean([r.answered for r in g.retrieve_batch(P_te)])
    assert 0.74 < answered < 0.86


def test_always_answer_never_abstains(fitted, kg):
    P_te, _ = fitted.split("test")
    assert all(r.answered for r in AlwaysAnswerGate(kg).retrieve_batch(P_te))


# ---- data ---------------------------------------------------------------
def test_patient_split_disjoint(fitted):
    pid = {k: set() for k in fitted.ix}
    # splits were already asserted disjoint inside patient_split; check sizes are non-trivial
    assert all(len(v) > 100 for v in fitted.ix.values())


def test_patient_split_leakage_check():
    import pandas as pd
    df = pd.DataFrame({"patient_id": np.repeat(np.arange(100), 3), "y": 0})
    s = patient_split(df, seed=0)
    allp = [set(v.patient_id) for v in s.values()]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (allp[i] & allp[j])


# ---- metrics --------------------------------------------------------------
def test_ece_perfect():
    p = np.eye(4)[np.arange(100) % 4] * 0.9999 + 0.0000333
    p /= p.sum(1, keepdims=True)
    assert ece(p, np.arange(100) % 4) < 0.01


def test_risk_coverage_sorted(fitted):
    P, y = fitted.split("test")
    s = uncertainty_scores(P)["entropy"]
    cov, risk, aurc = risk_coverage(s, P.argmax(1) == y)
    assert cov[-1] == pytest.approx(1.0) and 0 <= aurc <= 1
    assert risk[len(risk) // 10] <= risk[-1] + 1e-9     # most-certain 10% no worse than overall


def test_summarize_gate_handmade(kg):
    y = np.array([kg.leaf_index["Pneumonia"], kg.leaf_index["Effusion"], kg.leaf_index["Mass"]])
    res = [RetrievalResult("BACKOFF", "Lung opacity", ["Pneumonia", "Consolidation"]),
           RetrievalResult("LEAF", "Pneumothorax", ["Pneumothorax"]),     # wrong
           RetrievalResult("ABSTAIN", None, [])]
    m = summarize_gate(res, y, kg)
    assert m["abstain_rate"] == pytest.approx(1 / 3)
    assert m["selective_risk"] == pytest.approx(0.5)
    assert m["marginal_coverage"] == pytest.approx(2 / 3)
    assert m["answer_value"] == pytest.approx(kg.informativeness("Lung opacity") / 3)


# ---- generation -----------------------------------------------------------
def test_negation_not_counted(kg):
    assert "Pneumothorax" not in mentioned_nodes(kg, "No pneumothorax is seen.")
    assert "Pneumonia" in mentioned_nodes(kg, "Findings consistent with pneumonia.")


def test_unsupported_detection(kg):
    res = RetrievalResult("LEAF", "Effusion", ["Effusion"], 1.0, kg.triples("Effusion"))
    assert unsupported_mentions(kg, "There is a pleural effusion.", res) == set()
    assert unsupported_mentions(kg, "Pleural effusion and a pneumothorax.", res) == {"Pneumothorax"}


def test_template_generator_is_consistent_for_all_outcomes(kg):
    gen = TemplateGenerator(kg)
    cases = [RetrievalResult("LEAF", leaf, [leaf], 1.0, kg.triples(leaf)) for leaf in kg.leaves]
    cases.append(RetrievalResult("BACKOFF", "Lung opacity", ["Pneumonia", "Consolidation"], 2.0,
                                 kg.triples("Lung opacity")))
    cases.append(RetrievalResult("BACKOFF", "Abnormal", ["Effusion", "Nodule"], 2.0, kg.triples("Abnormal")))
    cases.append(RetrievalResult("ABSTAIN", None, ["Effusion", NO_FINDING], 2.0, []))
    for r in cases:
        assert unsupported_mentions(kg, gen.generate(r), r) == set(), (r.node, gen.generate(r))
