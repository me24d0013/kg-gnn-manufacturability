"""Exercise 4 'check yourself' items for the part graphs (study guide §5.2.1, §5.5).

1. A plain block has 6 nodes, 12 undirected edges (24 directed in PyG) and
   every node has degree 4.
2. Every dihedral angle of the block is 90 deg and every edge is convex.
3. The hidden outcome y is stored only in data.y and does not leak into x,
   edge_attr or data.metrics:
   (a) the feature names contain no outcome quantity and y lives only in
       data.y / data.y_fail;
   (b) no column of x, edge_attr (graph mean and max) or metrics equals y or
       the noise-free risk z_true across the dataset;
   (c) rebuilding sample parts from their parameters alone (process_part never
       sees an outcome) reproduces the stored x, edge_attr and metrics exactly,
       and redrawing the outcome noise with another seed changes y but not them.

    python src/check_exercise4.py --outdir out
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import part_graphs as pg

BLOCK = (20.0, 15.0, 10.0)   # mm, deliberately not a cube
OUTCOME_WORDS = ("y", "fail", "z_true", "noise", "risk", "outcome", "umi")


def block_data():
    """PyG Data of a plain block BLOCK on the plate."""
    import cadquery as cq

    g = pg.face_adjacency_graph(cq.Workplane().box(*BLOCK, centered=False).val())
    g["metrics"] = np.zeros(len(pg.METRIC_NAMES))
    p = dict(part_id="block", family_id=-1, feature_type="ledge")
    return pg.to_data(g, p, y=0.0, y_fail=0, seed=0)


def check_block():
    """Rows for checks 1 and 2."""
    from pyg_compat import torch_geometric  # noqa: F401  (torch 2.16 shim first)
    from torch_geometric.utils import degree, is_undirected

    d = block_data()
    deg = degree(d.edge_index[0], num_nodes=d.num_nodes).numpy()
    ea = d.edge_attr.numpy()
    e = {n: i for i, n in enumerate(pg.EDGE_FEATURES)}
    dihedral = ea[:, e["dihedral_deg"]]
    return [
        ("1", "block nodes (faces)", d.num_nodes),
        ("1", "block directed edges in PyG", d.edge_index.shape[1]),
        ("1", "block undirected edges (shared B-rep edges)", d.edge_index.shape[1] // 2),
        ("1", "edge_index is undirected", int(is_undirected(d.edge_index))),
        ("1", "min node degree", deg.min()),
        ("1", "max node degree", deg.max()),
        ("2", "min dihedral angle, deg", dihedral.min()),
        ("2", "max dihedral angle, deg", dihedral.max()),
        ("2", "convex edges (directed)", ea[:, e["convex"]].sum()),
        ("2", "concave edges (directed)", ea[:, e["concave"]].sum()),
        ("2", "smooth edges (directed)", ea[:, e["smooth"]].sum()),
    ]


def _graph_columns(ds):
    """Per-graph matrix of every stored input column: x and edge_attr reduced by
    mean and max over the graph, and metrics. Returns (names, (G, K) array)."""
    names, cols = [], []
    for name, key, feats in (("x", "x", pg.NODE_FEATURES), ("edge_attr", "edge_attr",
                                                            pg.EDGE_FEATURES)):
        for red in ("mean", "max"):
            vals = []
            for d in ds:
                t = getattr(d, key).numpy()
                vals.append(t.mean(0) if red == "mean" else t.max(0))
            cols.append(np.array(vals))
            names += [f"{name}.{f}.{red}" for f in feats]
    cols.append(np.vstack([d.metrics.numpy() for d in ds]))
    names += [f"metrics.{m}" for m in pg.METRIC_NAMES]
    return names, np.hstack(cols)


def check_leakage(root, seed, n_rebuild=5):
    """Rows for check 3 on the saved dataset under `root`."""
    meta = _meta(root)
    nf, nv = meta["n_families"], meta["n_variants"]
    ds = pg.PartGraphDataset(root, seed=seed, n_families=nf, n_variants=nv)
    rows_csv = {r["part_id"]: r for r in pg.read_params_csv(
        Path(root).parents[1] / "tables" / "part_graphs_params.csv")}
    out = []

    # (a) names and where the outcome lives
    feature_names = [n.lower() for n in pg.NODE_FEATURES + pg.EDGE_FEATURES + pg.METRIC_NAMES]
    bad = [n for n in feature_names if any(w == n or n.startswith(w + "_") or n.endswith("_" + w)
                                           for w in OUTCOME_WORDS)]
    out.append(("3a", "feature names that name an outcome", len(bad)))
    keys = set(ds[0].keys())
    out.append(("3a", "graph attributes", " ".join(sorted(keys))))
    out.append(("3a", "z_true or noise stored on the graphs",
                int(bool({"z_true", "noise"} & keys))))
    y = ds.y.numpy().ravel()
    y_csv = np.array([rows_csv[d.part_id]["y"] for d in ds])
    out.append(("3a", "max |data.y - params-table y|", np.abs(y - y_csv).max()))

    # (b) no stored input column reproduces y or z_true
    names, X = _graph_columns(ds)
    z = np.array([rows_csv[d.part_id]["z_true"] for d in ds])
    for label, target in (("y", y), ("z_true", z)):
        gap = np.abs(X - target[:, None]).max(0)
        k = int(gap.argmin())
        out.append(("3b", f"min over {len(names)} input columns of max|col - {label}|",
                    gap[k]))
        out.append(("3b", f"closest column to {label}", names[k]))

    # (c) inputs are a function of the parameters only
    pick = []
    for ft in pg.FEATURE_TYPES:
        pick += [i for i, d in enumerate(ds)
                 if rows_csv[d.part_id]["feature_type"] == ft][:max(1, n_rebuild // 5)]
    diff = 0.0
    for i in pick:
        d = ds[i]
        p = {k: v for k, v in rows_csv[d.part_id].items() if v != ""}
        g = pg.process_part(p, pitch=meta["pitch_mm"])
        for key in ("x", "edge_attr", "metrics"):
            ref = np.asarray(g[key], dtype=np.float32).reshape(getattr(d, key).shape)
            diff = max(diff, float(np.abs(ref - getattr(d, key).numpy()).max()))
    out.append(("3c", f"max |rebuilt - stored| of x, edge_attr, metrics ({len(pick)} parts)",
                diff))
    parts = pg.sample_parts(seed=seed, n_families=nf, n_variants=nv)
    _, e1, y1, _ = pg.hidden_outcomes(parts, np.random.default_rng(seed + 1))
    out.append(("3c", "parts whose y changes when the noise is redrawn",
                int(np.sum(np.abs(y1 - y) > 1e-9))))
    return out


def _meta(root):
    import json

    return json.loads((Path(root) / "meta.json").read_text(encoding="utf-8"))


def run_checks(root, seed=pg.DEFAULT_SEED, n_rebuild=5):
    return check_block() + check_leakage(root, seed, n_rebuild)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=pg.DEFAULT_SEED)
    ap.add_argument("--outdir", type=Path, default=Path("out"),
                    help="must hold data/part_graphs and tables/part_graphs_params.csv")
    ap.add_argument("--rebuild", type=int, default=5, help="parts to rebuild for check 3c")
    args = ap.parse_args(argv)

    rows = run_checks(args.outdir / "data" / "part_graphs", args.seed, args.rebuild)
    for check, name, value in rows:
        print(f"[{check}] {name:70s} {value}")
    path = args.outdir / "tables" / "exercise4_checks.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check", "quantity", "value"])
        w.writerows((c, n, v if isinstance(v, str) else repr(float(v))) for c, n, v in rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
