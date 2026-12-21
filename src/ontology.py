"""Exercise 3: mini LPBF manufacturability ontology (study guide ch. 4, O2).

Builds a small OWL 2 ontology with owlready2:

- TBox: Part, Face, Feature, Material, ProcessParameterSet, Defect,
  DesignRule, RedesignAction (pairwise disjoint) and CriticalOverhang ⊑ Face.
  Object properties: hasFace (inverse partOf), instanceOfFeature, madeOf,
  builtWith, associatedDefect, violates, mitigatedBy, plus the helper
  appliesToFeature.
- Domain knowledge: 3 materials, 5 feature types, 5 defects, 5 redesign
  actions and 5 design rules. Each rule carries provenance annotations
  `source` and `confidence` (PROV-O alignment: `source` plays the role of
  prov:wasDerivedFrom, Table 4.1 "Provenance"). THE SOURCES ARE ILLUSTRATIVE
  PLACEHOLDERS AND THE CONFIDENCES ARE SYNTHETIC: replace both with verified
  references before using the rules for anything real.
- Two SWRL rules (§4.2). (1) A face that is an unsupported overhang below the
  material's critical angle is a CriticalOverhang, is at risk of Dross, and
  makes its part violate DR_OverhangAngle. (2) A thin wall below the
  material's minimum wall thickness is at risk of Warpage and makes its part
  violate DR_MinWall. Because SWRL is open-world, "not supported" is the
  explicit literal isSupported(f, false) (§4.2).
- An ABox of 10 hand-specified parts (synthetic, deterministic, no RNG), with
  negative controls for the open-world pitfalls.

The Pellet reasoner (not HermiT, which has no SWRL built-ins) checks
consistency and applies the rules. The result is saved as RDF/XML, and three
competency questions (§4.3.1) are answered with SPARQL over the saved file
using rdflib.

Pellet needs Java. One-command install on Windows (PowerShell):
    winget install --id EclipseAdoptium.Temurin.25.JRE -e --accept-source-agreements --accept-package-agreements

    python src/ontology.py --outdir out

Units: mm, degrees, W, mm/s, J/mm^3. Build direction b = +z.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
from pathlib import Path

import owlready2
import pandas as pd
import rdflib
from owlready2 import (AllDisjoint, AnnotationProperty, DataProperty, FunctionalProperty,
                       Imp, ObjectProperty, Thing, World)

IRI = "http://example.org/lpbf-mini#"
CRITICAL_ANGLE_DEG = 45.0  # CLAUDE.md: critical overhang angle 45 deg for every material
MIN_JAVA_VERSION = 25  # owlready2 0.51 bundles Jena jars built for Java 25 (class file 69)

JAVA_INSTALL_HINT = ("winget install --id EclipseAdoptium.Temurin.25.JRE -e "
                     "--accept-source-agreements --accept-package-agreements")

# --------------------------------------------------------------- domain data
# (name, critical overhang angle deg, minimum wall thickness mm). Illustrative values.
MATERIALS = [
    ("Ti6Al4V", CRITICAL_ANGLE_DEG, 0.40),
    ("AlSi10Mg", CRITICAL_ANGLE_DEG, 0.50),
    ("IN718", CRITICAL_ANGLE_DEG, 0.40),
]

# (name, material, laser power W, scan speed mm/s, hatch spacing mm, layer thickness mm)
PARAMETER_SETS = [
    ("PPS_Ti6Al4V", "Ti6Al4V", 280.0, 1200.0, 0.14, 0.03),
    ("PPS_AlSi10Mg", "AlSi10Mg", 370.0, 1300.0, 0.19, 0.03),
    ("PPS_IN718", "IN718", 285.0, 960.0, 0.11, 0.04),
]

FEATURES = ["ThinWall", "Overhang", "EnclosedCavity", "SmallHole", "SharpCorner"]
DEFECTS = ["Dross", "Warpage", "TrappedPowder", "HoleClosure", "Cracking"]

# defect -> redesign action that mitigates it
MITIGATIONS = {
    "Dross": "ReorientOrAddSupport",
    "Warpage": "IncreaseWallThickness",
    "TrappedPowder": "AddPowderEscapeHoles",
    "HoleClosure": "EnlargeOrTeardropHole",
    "Cracking": "AddFillet",
}

_PLACEHOLDER = "ILLUSTRATIVE PLACEHOLDER - no verified source; replace with a checked reference"

# (name, feature, threshold value, threshold description, source, confidence)
DESIGN_RULES = [
    ("DR_OverhangAngle", "Overhang", CRITICAL_ANGLE_DEG,
     "Unsupported down-facing surfaces need overhang angle >= hasCriticalAngle of the material "
     "(deg from the build plate, b = +z)", _PLACEHOLDER, 0.90),
    ("DR_MinWall", "ThinWall", None,
     "Wall thickness >= hasMinWallThickness of the material (mm)", _PLACEHOLDER, 0.85),
    ("DR_CavityEscape", "EnclosedCavity", 2.0,
     "Enclosed cavities need >= 2 powder escape holes", _PLACEHOLDER, 0.80),
    ("DR_MinHole", "SmallHole", 1.0,
     "Horizontal hole diameter >= 1.0 mm", _PLACEHOLDER, 0.70),
    ("DR_CornerFillet", "SharpCorner", 0.5,
     "Internal corners need a fillet radius >= 0.5 mm", _PLACEHOLDER, 0.60),
]

# Parts: (name, material, [face dicts]). Face keys: feature, angle (deg),
# supported (bool or omitted = unknown), thickness (mm), note.
# Asserted violations / defects (rules without a SWRL rule) are listed per part
# under "asserted"; everything else is inferred by the reasoner.
PARTS = [
    ("P1", "Ti6Al4V", [
        dict(feature="Overhang", angle=30.0, supported=False, note="critical overhang"),
    ], {}),
    ("P2", "Ti6Al4V", [
        dict(feature="Overhang", angle=30.0, supported=True, note="control: supported"),
        dict(feature="ThinWall", thickness=1.0, note="control: above minimum"),
    ], {}),
    ("P3", "Ti6Al4V", [
        dict(feature="Overhang", angle=30.0, supported=False, note="critical overhang"),
        dict(feature="ThinWall", thickness=0.30, note="below minimum"),
        dict(feature="EnclosedCavity", note="no escape holes (asserted)"),
    ], {"violates": ["DR_CavityEscape"], "face_defects": {3: ["TrappedPowder"]}}),
    ("P4", "AlSi10Mg", [
        dict(feature="Overhang", angle=50.0, supported=False, note="control: above critical angle"),
        dict(feature="ThinWall", thickness=0.45, note="below minimum for AlSi10Mg"),
    ], {}),
    ("P5", "IN718", [
        dict(feature="ThinWall", thickness=0.30, note="below minimum; cracking observed (asserted)"),
        dict(feature="SharpCorner", note="no fillet (asserted)"),
    ], {"violates": ["DR_CornerFillet"], "face_defects": {1: ["Cracking"], 2: ["Cracking"]}}),
    ("P6", "Ti6Al4V", [
        dict(feature="ThinWall", thickness=0.35, note="below minimum"),
        dict(feature="SmallHole", note="0.8 mm diameter (asserted)"),
    ], {"violates": ["DR_MinHole"], "face_defects": {2: ["HoleClosure"]}}),
    ("P7", "AlSi10Mg", [
        dict(feature="Overhang", angle=20.0, note="control: isSupported unknown (open world)"),
        dict(feature="EnclosedCavity", note="control: has escape holes"),
    ], {}),
    ("P8", "IN718", [
        dict(feature="Overhang", angle=40.0, supported=False, note="critical overhang"),
        dict(feature="SharpCorner", note="control: filleted"),
    ], {}),
    ("P9", "AlSi10Mg", [
        dict(feature="Overhang", angle=45.0, supported=False, note="control: boundary, lessThan is strict"),
    ], {}),
    ("P10", "IN718", [
        dict(feature="SmallHole", note="0.8 mm diameter (asserted)"),
        dict(feature="ThinWall", thickness=0.50, note="control: above minimum"),
    ], {"violates": ["DR_MinHole"], "face_defects": {1: ["HoleClosure"]}}),
]

SWRL_RULES = {
    "SWRL_CriticalOverhangDross": (
        "Face(?f), hasFace(?p, ?f), madeOf(?p, ?m), instanceOfFeature(?f, Overhang), "
        "hasOverhangAngle(?f, ?a), hasCriticalAngle(?m, ?c), lessThan(?a, ?c), "
        "isSupported(?f, false) "
        "-> CriticalOverhang(?f), associatedDefect(?f, Dross), violates(?p, DR_OverhangAngle)"),
    "SWRL_ThinWallWarpage": (
        "Face(?f), hasFace(?p, ?f), madeOf(?p, ?m), instanceOfFeature(?f, ThinWall), "
        "hasLocalThickness(?f, ?t), hasMinWallThickness(?m, ?tmin), lessThan(?t, ?tmin) "
        "-> associatedDefect(?f, Warpage), violates(?p, DR_MinWall)"),
}


def ved(power, speed, hatch, layer):
    """Volumetric energy density E_v = P / (v h t) in J/mm^3 (W, mm/s, mm, mm)."""
    if min(power, speed, hatch, layer) <= 0:
        raise ValueError("power, speed, hatch and layer must be > 0")
    return power / (speed * hatch * layer)


def face_name(part, k):
    """IRI fragment of the k-th face (1-based) of a part, e.g. P3_F1."""
    return f"{part}_F{k}"


# ------------------------------------------------------------------- Java

def java_major_version(exe):
    """Major version of a java executable from `java -version` (e.g. 25), or None."""
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_java_version(out.stderr + out.stdout)


def parse_java_version(text):
    """Major version from `java -version` output: 'version "25.0.1"' -> 25, '"1.8.0_392"' -> 8."""
    m = re.search(r'version "(\d+)(?:\.(\d+))?', text)
    if not m:
        return None
    major = int(m.group(1))
    return int(m.group(2)) if major == 1 and m.group(2) else major


def find_java(min_version=MIN_JAVA_VERSION, version_of=None):
    """Locate a java executable with major version >= min_version, set owlready2.JAVA_EXE.

    Search order: an explicit owlready2.JAVA_EXE path, `java` on PATH,
    JAVA_HOME, then the default Temurin/Microsoft/Oracle install folders.
    owlready2 0.51 bundles Jena jars compiled for Java 25 (class file 69), so
    an older runtime fails inside Pellet. Raises RuntimeError with the install
    command when no suitable runtime is found.
    """
    version_of = version_of or java_major_version
    cands = []
    if owlready2.JAVA_EXE not in ("java", "", None):
        cands.append(owlready2.JAVA_EXE)
    on_path = shutil.which("java")
    if on_path:
        cands.append(on_path)
    if os.environ.get("JAVA_HOME"):
        cands.append(os.path.join(os.environ["JAVA_HOME"], "bin", "java.exe"))
        cands.append(os.path.join(os.environ["JAVA_HOME"], "bin", "java"))
    for pattern in ("C:/Program Files/Eclipse Adoptium/*/bin/java.exe",
                    "C:/Program Files/Microsoft/jdk-*/bin/java.exe",
                    "C:/Program Files/Java/*/bin/java.exe"):
        cands.extend(sorted(glob.glob(pattern), reverse=True))
    too_old = []
    for c in dict.fromkeys(cands):  # unique, order kept
        if not (c and os.path.isfile(c)):
            continue
        v = version_of(c)
        if v is not None and v >= min_version:
            owlready2.JAVA_EXE = c
            return c
        too_old.append(f"{c} (version {v})")
    found = f" Found only: {'; '.join(too_old)}." if too_old else ""
    raise RuntimeError(f"No Java >= {min_version} runtime found; the Pellet reasoner needs one."
                       f"{found} Install it with:\n    {JAVA_INSTALL_HINT}\nthen open a new terminal.")


# --------------------------------------------------------------- ontology

def build_ontology(world=None):
    """TBox, domain knowledge individuals and the two SWRL rules. Returns the ontology."""
    world = world or World()
    onto = world.get_ontology(IRI.rstrip("#"))
    with onto:
        # ---- classes
        class Part(Thing): pass
        class Face(Thing): pass
        class Feature(Thing): pass
        class Material(Thing): pass
        class ProcessParameterSet(Thing): pass
        class Defect(Thing): pass
        class DesignRule(Thing): pass
        class RedesignAction(Thing): pass
        AllDisjoint([Part, Face, Feature, Material, ProcessParameterSet, Defect,
                     DesignRule, RedesignAction])

        class CriticalOverhang(Face):
            comment = ["Overhang face below the material's critical angle and not supported "
                       "(study guide §4.2); inferred by SWRL_CriticalOverhangDross."]

        # ---- object properties
        class hasFace(Part >> Face): pass
        class partOf(Face >> Part):
            inverse_property = hasFace
        class instanceOfFeature(Face >> Feature): pass
        class madeOf(Part >> Material, FunctionalProperty): pass
        class builtWith(Part >> ProcessParameterSet): pass
        class associatedDefect(ObjectProperty):
            range = [Defect]
            comment = ["Face, part or feature is at risk of / showed the defect."]
        class violates(ObjectProperty):
            range = [DesignRule]
        class mitigatedBy(Defect >> RedesignAction): pass
        class appliesToFeature(DesignRule >> Feature): pass

        # ---- data properties (units in comments)
        class hasOverhangAngle(Face >> float, FunctionalProperty):
            comment = ["deg, angle between the face and the build plate (b = +z)"]
        class hasLocalThickness(Face >> float, FunctionalProperty):
            comment = ["mm"]
        class isSupported(Face >> bool, FunctionalProperty):
            comment = ["Explicit Boolean because SWRL has no negation as failure (§4.2)"]
        class hasCriticalAngle(Material >> float, FunctionalProperty):
            comment = ["deg"]
        class hasMinWallThickness(Material >> float, FunctionalProperty):
            comment = ["mm"]
        class hasLaserPower(ProcessParameterSet >> float, FunctionalProperty):
            comment = ["W"]
        class hasScanSpeed(ProcessParameterSet >> float, FunctionalProperty):
            comment = ["mm/s"]
        class hasHatchSpacing(ProcessParameterSet >> float, FunctionalProperty):
            comment = ["mm"]
        class hasLayerThickness(ProcessParameterSet >> float, FunctionalProperty):
            comment = ["mm"]
        class hasVED(ProcessParameterSet >> float, FunctionalProperty):
            comment = ["J/mm^3, P / (v h t)"]
        class hasThresholdValue(DesignRule >> float, FunctionalProperty): pass

        # ---- provenance annotations (aligned with prov:wasDerivedFrom)
        class source(AnnotationProperty): pass
        class confidence(AnnotationProperty): pass

        # ---- domain knowledge individuals (must exist before the SWRL text is parsed)
        mats = {}
        for name, crit, tmin in MATERIALS:
            mats[name] = Material(name, hasCriticalAngle=crit, hasMinWallThickness=tmin)
        for name, mat, P, v, h, t in PARAMETER_SETS:
            ProcessParameterSet(name, hasLaserPower=P, hasScanSpeed=v, hasHatchSpacing=h,
                                hasLayerThickness=t, hasVED=round(ved(P, v, h, t), 3))
        feats = {f: Feature(f) for f in FEATURES}
        actions = {a: RedesignAction(a) for a in MITIGATIONS.values()}
        for d in DEFECTS:
            Defect(d, mitigatedBy=[actions[MITIGATIONS[d]]])
        for name, feat, thr, text, src, conf in DESIGN_RULES:
            r = DesignRule(name, appliesToFeature=[feats[feat]], comment=[text])
            if thr is not None:
                r.hasThresholdValue = thr
            r.source = [src]
            r.confidence = [conf]

        # ---- SWRL rules
        for name, text in SWRL_RULES.items():
            Imp(name).set_as_rule(text)

        onto.metadata.comment.append(
            "Synthetic, hand-specified ABox (no random generator, so no seed). "
            "Design-rule sources are illustrative placeholders and confidences are synthetic.")
    return onto


def populate(onto):
    """Add the 10 example parts of PARTS. Returns {part name: Part individual}."""
    parts = {}
    with onto:
        for pname, mat, faces, asserted in PARTS:
            part = onto.Part(pname, madeOf=onto[mat], builtWith=[onto[f"PPS_{mat}"]])
            for k, fd in enumerate(faces, start=1):
                face = onto.Face(face_name(pname, k), instanceOfFeature=[onto[fd["feature"]]],
                                 comment=[fd.get("note", "")])
                if "angle" in fd:
                    face.hasOverhangAngle = fd["angle"]
                if "supported" in fd:
                    face.isSupported = fd["supported"]
                if "thickness" in fd:
                    face.hasLocalThickness = fd["thickness"]
                part.hasFace.append(face)
            for rule in asserted.get("violates", []):
                part.violates.append(onto[rule])
            for k, defects in asserted.get("face_defects", {}).items():
                face = onto[face_name(pname, k)]
                for d in defects:
                    face.associatedDefect.append(onto[d])
            parts[pname] = part
    return parts


def run_reasoner(onto):
    """Run Pellet with SWRL; inferred facts are stored in `onto`.

    Returns (consistent, unsatisfiable): consistent is False when Pellet
    reports an inconsistent ontology; unsatisfiable lists classes equivalent
    to owl:Nothing.
    """
    find_java()
    try:
        owlready2.sync_reasoner_pellet(onto, infer_property_values=True,
                                       infer_data_property_values=True, debug=0)
    except owlready2.OwlReadyInconsistentOntologyError:
        return False, []
    unsat = [c for c in onto.world.inconsistent_classes() if c is not owlready2.Nothing]
    return True, unsat


def save(onto, path):
    """Write the ontology (with inferred facts) as RDF/XML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onto.save(file=str(path), format="rdfxml")
    return path


# ---------------------------------------------------- competency questions

PREFIX = f"PREFIX : <{IRI}>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"

CQ_QUERIES = {
    "CQ1": ("Which parts violate a design rule (with the rule's provenance)?", PREFIX + """
SELECT DISTINCT ?part ?rule ?source ?confidence WHERE {
  ?part a :Part ; :violates ?rule .
  OPTIONAL { ?rule :source ?source }
  OPTIONAL { ?rule :confidence ?confidence }
} ORDER BY ?part ?rule"""),
    "CQ2": ("Which defects are associated with thin walls in Ti6Al4V?", PREFIX + """
SELECT DISTINCT ?defect WHERE {
  ?part :madeOf ?material ; :hasFace ?face .
  ?face :instanceOfFeature ?feature ; :associatedDefect ?defect .
} ORDER BY ?defect"""),
    "CQ3": ("Which redesign actions mitigate the defects of part P3?", PREFIX + """
SELECT DISTINCT ?defect ?action WHERE {
  { ?part :hasFace ?face . ?face :associatedDefect ?defect . }
  UNION
  { ?part :associatedDefect ?defect . }
  ?defect :mitigatedBy ?action .
} ORDER BY ?defect ?action"""),
}

CQ_BINDINGS = {
    "CQ1": {},
    "CQ2": {"material": rdflib.URIRef(IRI + "Ti6Al4V"), "feature": rdflib.URIRef(IRI + "ThinWall")},
    "CQ3": {"part": rdflib.URIRef(IRI + "P3")},
}


def _local(x):
    """Local name of an IRI node; plain Python value of a literal."""
    if isinstance(x, rdflib.URIRef):
        return str(x).split("#")[-1]
    if isinstance(x, rdflib.Literal):
        return x.toPython()
    return x


def run_cqs(graph, bindings=None):
    """Run every CQ on an rdflib graph. Returns {cq: DataFrame of local names / values}."""
    bindings = bindings or CQ_BINDINGS
    out = {}
    for cq, (_, query) in CQ_QUERIES.items():
        res = graph.query(query, initBindings=bindings.get(cq, {}))
        cols = [str(v) for v in res.vars]
        out[cq] = pd.DataFrame([[_local(x) for x in row] for row in res], columns=cols)
    return out


def answer_cqs(owl_path):
    """Parse the saved OWL file with rdflib and answer the competency questions."""
    g = rdflib.Graph()
    g.parse(str(owl_path), format="xml")
    return run_cqs(g)


# --------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    args = ap.parse_args(argv)

    onto = build_ontology()
    populate(onto)
    consistent, unsat = run_reasoner(onto)
    print(f"consistent: {consistent}")
    print(f"unsatisfiable classes: {[c.name for c in unsat] or 'none'}")
    if not consistent:
        raise SystemExit("ontology is inconsistent; not saving")
    crit = sorted(f.name for f in onto.CriticalOverhang.instances())
    print(f"CriticalOverhang faces (inferred): {crit}")

    owl_path = save(onto, args.outdir / "ontology" / "lpbf_mini.owl")
    print(f"wrote {owl_path}")
    tab_dir = args.outdir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    for cq, df in answer_cqs(owl_path).items():
        print(f"\n{cq}: {CQ_QUERIES[cq][0]}")
        print(df.to_string(index=False) if len(df) else "(no answers)")
        path = tab_dir / f"exercise3_{cq.lower()}.csv"
        df.to_csv(path, index=False)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
