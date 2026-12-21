"""Exercise 3 'check yourself' items for the mini ontology (study guide ch. 4).

1. The saved out/ontology/lpbf_mini.owl loads cleanly (owlready2, fresh World,
   and rdflib). Print the entity counts and the inferred facts: inferred
   triples = triples of the reasoned file minus the triples of the same
   ontology saved before reasoning (SWRL rule nodes excluded). These are the inferred class
   memberships, inferred property values and SWRL consequences.
2. A temporary inconsistency test that saves nothing. (a) A minimal ontology
   with two disjoint classes and one individual in both: Pellet must raise
   OwlReadyInconsistentOntologyError. (b) The real ontology with one face also
   asserted to be a Part (Part and Face are disjoint): run_reasoner must
   return consistent = False.
3. Every DesignRule with its source and confidence annotations.

    python src/check_exercise3.py --outdir out
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import owlready2
import pandas as pd
import rdflib
from owlready2 import AllDisjoint, Thing, World

import ontology as O

RDF_TYPE = rdflib.RDF.type
SWRL = rdflib.Namespace("http://www.w3.org/2003/11/swrl#")


def _graph(path):
    return rdflib.Graph().parse(str(path), format="xml")


def _short(node):
    s = str(node)
    for prefix, tag in ((O.IRI, ""), (str(rdflib.OWL), "owl:"), (str(rdflib.RDF), "rdf:"),
                        (str(rdflib.RDFS), "rdfs:")):
        if s.startswith(prefix):
            return tag + s[len(prefix):]
    return s


def load_check(owl_path):
    """Load the OWL file into a fresh owlready2 World. Returns a dict of entity counts."""
    world = World()
    # owlready2 mangles Windows file:/// URIs ('/D:/...'), so pass a file object
    with open(owl_path, "rb") as f:
        onto = world.get_ontology(O.IRI.rstrip("#")).load(fileobj=f)
    return {
        "classes": len(list(onto.classes())),
        "object_properties": len(list(onto.object_properties())),
        "data_properties": len(list(onto.data_properties())),
        "annotation_properties": len(list(onto.annotation_properties())),
        "individuals": len(list(onto.individuals())),
        "swrl_rules": len(list(onto.rules())),
        "rdflib_triples": len(_graph(owl_path)),
    }


def inferred_triples(owl_path):
    """Triples in the reasoned file that the asserted-only ontology lacks.

    Returns a DataFrame (kind, subject, predicate, object), where kind is
    'class membership' or 'property value', sorted.
    """
    onto = O.build_ontology()
    O.populate(onto)
    with tempfile.TemporaryDirectory() as d:
        asserted = _graph(O.save(onto, Path(d) / "asserted.owl"))
    reasoned = _graph(owl_path)
    # SWRL rule nodes are not domain facts: their body/head blank-node ids differ
    # between the two files, and Pellet types the rule IRIs as owl:Thing.
    rules = set(reasoned.subjects(RDF_TYPE, SWRL.Imp))
    rows = []
    for s, p, o in reasoned - asserted:
        if isinstance(s, rdflib.BNode) or s in rules:
            continue
        kind = "class membership" if p == RDF_TYPE else "property value"
        rows.append((kind, _short(s), _short(p), _short(o)))
    return pd.DataFrame(sorted(rows), columns=["kind", "subject", "predicate", "object"])


def swrl_consequences(df):
    """Rows of the inferred-triple table that are heads of the two SWRL rules."""
    heads = (((df["predicate"] == "rdf:type") & (df["object"] == "CriticalOverhang"))
             | ((df["predicate"] == "associatedDefect") & df["object"].isin(["Dross", "Warpage"]))
             | ((df["predicate"] == "violates")
                & df["object"].isin(["DR_OverhangAngle", "DR_MinWall"])))
    return df[heads].reset_index(drop=True)


def disjoint_minimal():
    """Two disjoint classes, one individual in both. Returns True if Pellet flags it inconsistent."""
    O.find_java()
    world = World()
    onto = world.get_ontology("http://example.org/tmp-disjoint")
    with onto:
        class A(Thing): pass
        class B(Thing): pass
        AllDisjoint([A, B])
        x = A("x")
        x.is_a.append(B)
    try:
        owlready2.sync_reasoner_pellet(onto, debug=0)
    except owlready2.OwlReadyInconsistentOntologyError:
        return True
    return False


def disjoint_real():
    """The real ontology with face P3_F1 also typed as Part. Returns run_reasoner's consistent flag."""
    onto = O.build_ontology()
    O.populate(onto)
    onto["P3_F1"].is_a.append(onto.Part)
    consistent, _ = O.run_reasoner(onto)
    return consistent


def rule_provenance(owl_path):
    """DataFrame of every DesignRule with its feature, source and confidence (rdflib)."""
    q = O.PREFIX + """
SELECT ?rule ?feature ?source ?confidence WHERE {
  ?rule a :DesignRule .
  OPTIONAL { ?rule :appliesToFeature ?feature }
  OPTIONAL { ?rule :source ?source }
  OPTIONAL { ?rule :confidence ?confidence }
} ORDER BY ?rule"""
    res = _graph(owl_path).query(q)
    return pd.DataFrame([[O._local(x) for x in row] for row in res],
                        columns=[str(v) for v in res.vars])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    args = ap.parse_args(argv)
    owl_path = args.outdir / "ontology" / "lpbf_mini.owl"
    if not owl_path.exists():
        raise SystemExit(f"{owl_path} not found; run src/ontology.py --outdir {args.outdir} first")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)
    tab_dir = args.outdir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    print("[1] load check (fresh owlready2 World + rdflib)")
    for k, v in load_check(owl_path).items():
        print(f"    {k:22s} {v}")
    inf = inferred_triples(owl_path)
    print(f"[1] inferred triples: {len(inf)}")
    print(inf.to_string(index=False))
    swrl = swrl_consequences(inf)
    print(f"[1] of which SWRL rule heads: {len(swrl)}")
    print(swrl.to_string(index=False))
    inf.to_csv(tab_dir / "exercise3_inferred_triples.csv", index=False)

    print("\n[2] temporary disjointness test (nothing is saved)")
    a = disjoint_minimal()
    print(f"    minimal: A, B disjoint, x in A and B -> Pellet raised inconsistency: {a}")
    b = disjoint_real()
    print(f"    real ontology, P3_F1 asserted Face and Part -> consistent = {b}")

    print("\n[3] DesignRule provenance")
    prov = rule_provenance(owl_path)
    print(prov.to_string(index=False))
    prov.to_csv(tab_dir / "exercise3_rule_provenance.csv", index=False)
    print(f"\nwrote {tab_dir / 'exercise3_inferred_triples.csv'}")
    print(f"wrote {tab_dir / 'exercise3_rule_provenance.csv'}")


if __name__ == "__main__":
    main()
