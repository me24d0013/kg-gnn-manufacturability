import pandas as pd
import pytest

import check_exercise3 as ex3
import ontology as O
from test_ontology import EXPECTED_CRITICAL, needs_java


def test_swrl_consequences_filters_rule_heads():
    df = pd.DataFrame([
        ("class membership", "P1_F1", "rdf:type", "CriticalOverhang"),
        ("property value", "P1", "violates", "DR_OverhangAngle"),
        ("property value", "P1_F1", "associatedDefect", "Dross"),
        ("property value", "P4_F2", "associatedDefect", "Warpage"),
        ("property value", "P3", "violates", "DR_CavityEscape"),  # not a SWRL head
        ("class membership", "P1_F1", "rdf:type", "Face"),        # not a SWRL head
    ], columns=["kind", "subject", "predicate", "object"])
    assert len(ex3.swrl_consequences(df)) == 4


@pytest.fixture(scope="module")
def owl_path(tmp_path_factory):
    onto = O.build_ontology()
    O.populate(onto)
    O.run_reasoner(onto)
    return O.save(onto, tmp_path_factory.mktemp("onto") / "lpbf_mini.owl")


@needs_java
def test_load_check_counts(owl_path):
    c = ex3.load_check(owl_path)
    assert c["swrl_rules"] == 2
    assert c["annotation_properties"] == 2
    assert c["classes"] == 9  # 8 core + CriticalOverhang
    # 3 materials + 3 parameter sets + 5 features + 5 actions + 5 defects
    # + 5 rules + 10 parts + 19 faces, + the 2 SWRL Imp nodes (Pellet types them owl:Thing)
    assert c["individuals"] == 3 + 3 + 5 + 5 + 5 + 5 + 10 + sum(len(p[2]) for p in O.PARTS) + 2


@needs_java
def test_inferred_triples_are_exactly_swrl_heads(owl_path):
    inf = ex3.inferred_triples(owl_path)
    swrl = ex3.swrl_consequences(inf)
    assert len(swrl) == len(inf)  # Pellet inferred nothing besides the SWRL heads
    crit = set(swrl.loc[swrl["object"] == "CriticalOverhang", "subject"])
    assert crit == EXPECTED_CRITICAL
    # rule 1: 3 faces x (type, Dross) + 3 part violations; rule 2: 4 thin faces + 4 violations
    assert len(swrl) == 3 * 3 + 2 * 4


@needs_java
def test_disjointness_detected():
    assert ex3.disjoint_minimal() is True
    assert ex3.disjoint_real() is False


@needs_java
def test_rule_provenance(owl_path):
    prov = ex3.rule_provenance(owl_path)
    assert len(prov) == 5
    assert prov["source"].notna().all()
    assert prov["confidence"].astype(float).between(0, 1).all()
    assert dict(zip(prov["rule"], prov["confidence"].astype(float)))["DR_OverhangAngle"] == 0.9
