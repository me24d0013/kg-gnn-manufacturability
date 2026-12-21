"""Tests for src/ontology.py (Exercise 3, study guide ch. 4)."""
import owlready2
import pytest
import rdflib

import ontology as O


def _have_java():
    saved = owlready2.JAVA_EXE
    try:
        O.find_java()
        return True
    except RuntimeError:
        return False
    finally:
        owlready2.JAVA_EXE = saved


needs_java = pytest.mark.skipif(not _have_java(), reason="Pellet needs Java: " + O.JAVA_INSTALL_HINT)

# Expected answers, worked out by hand from O.PARTS and the two SWRL rules.
EXPECTED_CRITICAL = {"P1_F1", "P3_F1", "P8_F1"}
EXPECTED_CQ1 = {
    ("P1", "DR_OverhangAngle"), ("P3", "DR_OverhangAngle"), ("P3", "DR_MinWall"),
    ("P3", "DR_CavityEscape"), ("P4", "DR_MinWall"), ("P5", "DR_MinWall"),
    ("P5", "DR_CornerFillet"), ("P6", "DR_MinWall"), ("P6", "DR_MinHole"),
    ("P8", "DR_OverhangAngle"), ("P10", "DR_MinHole"),
}
EXPECTED_CQ2 = {"Warpage"}
EXPECTED_CQ3 = {("Dross", "ReorientOrAddSupport"), ("Warpage", "IncreaseWallThickness"),
                ("TrappedPowder", "AddPowderEscapeHoles")}


# ------------------------------------------------------------ no Java needed

def test_ved_hand_value():
    # 280 W / (1200 mm/s * 0.14 mm * 0.03 mm) = 55.556 J/mm^3
    assert O.ved(280, 1200, 0.14, 0.03) == pytest.approx(280 / 5.04)
    with pytest.raises(ValueError):
        O.ved(280, 0, 0.14, 0.03)


def test_face_name():
    assert O.face_name("P3", 1) == "P3_F1"


@pytest.fixture
def asserted():
    onto = O.build_ontology()
    O.populate(onto)
    return onto


def test_counts(asserted):
    o = asserted
    assert len(list(o.Material.instances())) == 3
    assert {f.name for f in o.Feature.instances()} == {
        "ThinWall", "Overhang", "EnclosedCavity", "SmallHole", "SharpCorner"}
    assert len(list(o.Defect.instances())) == 5
    assert len(list(o.DesignRule.instances())) == 5
    assert len(list(o.RedesignAction.instances())) == 5
    assert len(list(o.Part.instances())) == 10
    assert len(list(o.rules())) == 2
    for name in ("hasFace", "instanceOfFeature", "madeOf", "builtWith",
                 "associatedDefect", "violates", "mitigatedBy"):
        assert o[name] is not None


def test_rule_provenance(asserted):
    for r in asserted.DesignRule.instances():
        assert len(r.source) == 1 and r.source[0]
        assert len(r.confidence) == 1 and 0.0 <= float(r.confidence[0]) <= 1.0


def test_ved_stored_on_parameter_sets(asserted):
    pps = asserted["PPS_Ti6Al4V"]
    assert pps.hasVED == pytest.approx(round(O.ved(280, 1200, 0.14, 0.03), 3))


def test_negative_controls_have_expected_data(asserted):
    o = asserted
    assert o["P7_F1"].isSupported is None          # unknown, open world
    assert o["P2_F1"].isSupported is True
    assert o["P9_F1"].hasOverhangAngle == 45.0     # boundary


def test_cqs_on_hand_written_graph():
    ttl = f"""
@prefix : <{O.IRI}> .
:P3 a :Part ; :madeOf :Ti6Al4V ; :hasFace :P3_F1, :P3_F2 ; :violates :DR_MinWall .
:P5 a :Part ; :madeOf :IN718 ; :hasFace :P5_F1 .
:P9 a :Part ; :madeOf :Ti6Al4V .
:P3_F1 :instanceOfFeature :ThinWall ; :associatedDefect :Warpage .
:P3_F2 :instanceOfFeature :Overhang ; :associatedDefect :Dross .
:P5_F1 :instanceOfFeature :ThinWall ; :associatedDefect :Cracking .
:DR_MinWall :source "src" ; :confidence 0.85 .
:Warpage :mitigatedBy :IncreaseWallThickness .
:Dross :mitigatedBy :ReorientOrAddSupport .
:Cracking :mitigatedBy :AddFillet .
"""
    g = rdflib.Graph().parse(data=ttl, format="turtle")
    res = O.run_cqs(g)
    assert set(zip(res["CQ1"]["part"], res["CQ1"]["rule"])) == {("P3", "DR_MinWall")}
    assert float(res["CQ1"]["confidence"].iloc[0]) == pytest.approx(0.85)
    assert set(res["CQ2"]["defect"]) == {"Warpage"}  # Cracking is IN718, filtered out
    assert set(zip(res["CQ3"]["defect"], res["CQ3"]["action"])) == {
        ("Warpage", "IncreaseWallThickness"), ("Dross", "ReorientOrAddSupport")}


@pytest.mark.parametrize("text, major", [
    ('openjdk version "25.0.1" 2025-10-21', 25),
    ('openjdk version "21.0.13" 2025-10-21 LTS', 21),
    ('java version "1.8.0_392"', 8),
    ("garbage", None),
])
def test_parse_java_version(text, major):
    assert O.parse_java_version(text) == major


def test_find_java_missing(monkeypatch):
    monkeypatch.setattr(owlready2, "JAVA_EXE", "java")
    monkeypatch.setattr(O.shutil, "which", lambda _: None)
    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setattr(O.glob, "glob", lambda _: [])
    with pytest.raises(RuntimeError, match="winget install"):
        O.find_java()


@pytest.fixture
def fake_java_home(monkeypatch, tmp_path):
    exe = tmp_path / "bin" / "java.exe"
    exe.parent.mkdir()
    exe.write_text("")
    monkeypatch.setattr(owlready2, "JAVA_EXE", "java")
    monkeypatch.setattr(O.shutil, "which", lambda _: None)
    monkeypatch.setattr(O.glob, "glob", lambda _: [])
    monkeypatch.setenv("JAVA_HOME", str(tmp_path))
    return exe


def test_find_java_from_java_home(fake_java_home):
    assert O.find_java(version_of=lambda _: 25) == str(fake_java_home)
    assert owlready2.JAVA_EXE == str(fake_java_home)


def test_find_java_rejects_old_runtime(fake_java_home):
    # Java 21 cannot load owlready2 0.51's Jena jars (class file 69 = Java 25)
    with pytest.raises(RuntimeError, match=r"version 21"):
        O.find_java(version_of=lambda _: 21)
    assert owlready2.JAVA_EXE == "java"


# ------------------------------------------------------------ Pellet needed

@pytest.fixture(scope="module")
def reasoned(tmp_path_factory):
    onto = O.build_ontology()
    O.populate(onto)
    consistent, unsat = O.run_reasoner(onto)
    path = O.save(onto, tmp_path_factory.mktemp("onto") / "lpbf_mini.owl")
    return onto, consistent, unsat, path


@needs_java
def test_consistent(reasoned):
    _, consistent, unsat, _ = reasoned
    assert consistent
    assert unsat == []


@needs_java
def test_critical_overhang_classification(reasoned):
    onto = reasoned[0]
    crit = {f.name for f in onto.CriticalOverhang.instances()}
    assert crit == EXPECTED_CRITICAL
    # negative controls: supported, above angle, unknown support, boundary 45 deg
    assert crit.isdisjoint({"P2_F1", "P4_F1", "P7_F1", "P9_F1"})


@needs_java
def test_competency_questions(reasoned):
    res = O.answer_cqs(reasoned[3])
    assert set(zip(res["CQ1"]["part"], res["CQ1"]["rule"])) == EXPECTED_CQ1
    assert res["CQ1"]["source"].notna().all()
    assert set(res["CQ2"]["defect"]) == EXPECTED_CQ2
    assert set(zip(res["CQ3"]["defect"], res["CQ3"]["action"])) == EXPECTED_CQ3
