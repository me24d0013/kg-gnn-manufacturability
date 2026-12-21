"""Uncertainty and explanations for the best outcome regressor (study guide §5.8, §5.10, §6.4).

The model is the best GNN configuration of out/tables/train_gnn_results.csv
(highest mean test rho among the selected GNN rows; GAT without UMI in the
saved run), with the (layers, readout) it picked in each outer fold. The same
design-family-wise outer folds as train_gnn.py are used.

(1) Uncertainty
---------------
Inside each outer training fold (40 families) a family-wise 4-way split gives

    group 0  early stopping  (identical to train_gnn.inner_split)
    group 1  conformal calibration (10 families, 60 parts)
    group 2-3 training       (20 families, 120 parts)

A deep ensemble of `members` models (same data, different initialisation and
batch order) is trained on the training part; its prediction is the member
mean. Split conformal prediction (eq. 5.8) with the score |y - y_hat| on the
calibration part gives q = the ceil((n+1)(1-alpha))-th smallest score and the
interval y_hat +- q for every test part. Coverage is measured on the outer test
folds. Two test parts of the same fold whose intervals overlap are "not
reliably distinguishable".

(2) Explanations
----------------
GNNExplainer (torch_geometric.explain, object-level node and edge masks,
regression mode) explains the ensemble mean on `n_explain` test parts. The
flagged set S is the top-k faces by node mask, k = number of known-bad faces
(also reported: mask >= 0.5). Fidelity, eq. 5.10, on induced subgraphs:

    Fid+ = |f(G) - f(G minus S)|      Fid- = |f(G) - f(G_S)|

Known-bad faces come from the part parameters: the faces carrying a term of
the hidden latent risk (part_graphs.latent_risk) whose logistic argument is
positive, see bad_faces().

(3) Baselines
-------------
A rule-based checker (§6.4) that flags faces from the Exercise 1 metric
definitions: overhanging faces (eq. 3.2, the graph's overhang flag), thin faces
(eq. 3.4: inward ray thickness < t_min over at least half the face area) and,
if the enclosed-cavity gate of eq. 3.5 is set, the faces bounding the enclosed
void. And k random faces (mean over draws) as a floor.

    python src/explain_uq.py --seed 20261221 --folds 5 --workers 5
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import part_graphs as pg
import train_gnn as tg

DEFAULT_SEED = pg.DEFAULT_SEED
OVERHANG_COL = pg.NODE_FEATURES.index("overhang_flag")
PLANE = pg.SURFACE_TYPES.index("plane")
GEOM_TOL = 1e-2          # mm, tolerance of the face selectors
METHODS = ("GNNExplainer top-k", "GNNExplainer mask>=0.5", "rule checker", "random k")


# ------------------------------------------------------------ model choice

def best_config(table):
    """Best GNN configuration of a train_gnn results table.

    Among the selected rows of the two GNN configs, the one with the highest
    mean_rho. Returns dict(config, encoder (train_gnn key), use_umi, per_fold
    [(layers, readout), ...] parsed from `chosen`, mean_rho, mean_rmse).
    """
    sel = table[table["selected"].astype(bool) & (table["config"] != "UMI alone")]
    if sel.empty:
        raise ValueError("no selected GNN rows")
    r = sel.loc[sel["mean_rho"].idxmax()]
    inv = {v: k for k, v in tg.ENCODER_LABELS.items()}
    per_fold = []
    for item in str(r["chosen"]).split(";"):
        L, ro = item.split("/")
        per_fold.append((int(L), ro))
    return dict(config=r["config"], encoder=inv[r["encoder"]], use_umi=r["config"] == "GNN with UMI",
                per_fold=per_fold, mean_rho=float(r["mean_rho"]), mean_rmse=float(r["mean_rmse"]))


# ------------------------------------------------------------ splits

def split_outer_train(fam, ft, tr, seed, fold):
    """(itr, ival, ical): family-wise split of the outer training rows tr.

    fam, ft are arrays over all parts. Groups of family_folds(k=4, seed + 1000 +
    fold): 0 early stopping (equal to train_gnn.inner_split), 1 calibration,
    2-3 training. Returned as index arrays into the full dataset.
    """
    tr = np.asarray(tr)
    g = tg.family_folds(np.asarray(fam)[tr], np.asarray(ft)[tr], k=4, seed=seed + 1000 + fold)
    return tr[g >= 2], tr[g == 0], tr[g == 1]


# ------------------------------------------------------------ conformal

def conformal_quantile(scores, alpha):
    """Split conformal quantile (eq. 5.8): the ceil((n+1)(1-alpha))-th smallest
    score, or inf if that rank exceeds n."""
    s = np.sort(np.asarray(scores, float).ravel())
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha) - 1e-12)
    return float(s[k - 1]) if 1 <= k <= n else math.inf


def conformal_intervals(pred, q):
    """(lo, hi) = pred -+ q."""
    pred = np.asarray(pred, float)
    return pred - q, pred + q


def coverage(y, lo, hi):
    """Share of y inside [lo, hi]."""
    y = np.asarray(y, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def overlapping_pairs(lo, hi):
    """Boolean (n, n) matrix, True where the intervals of i and j overlap
    (touching endpoints count); the diagonal is False."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ov = np.maximum(lo[:, None], lo[None, :]) <= np.minimum(hi[:, None], hi[None, :])
    np.fill_diagonal(ov, False)
    return ov


def pair_summary(pred, lo, hi, y):
    """Pair statistics over i < j of one test fold.

    Returns dict: n_pairs, n_overlap, share_overlap, interval_order_acc (over
    non-overlapping pairs: the higher interval has the higher y), point_acc_overlap
    and point_acc_separate (pairwise ranking accuracy of the point predictions
    within each group; pairs tied in y are left out of the accuracies).
    """
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    ov = overlapping_pairs(lo, hi)
    i, j = np.triu_indices(len(y), 1)
    o = ov[i, j]
    dy = np.sign(y[i] - y[j])
    ok = dy != 0
    point = np.sign(pred[i] - pred[j]) == dy

    def acc(mask):
        m = mask & ok
        return float(point[m].mean()) if m.any() else math.nan

    return dict(n_pairs=len(i), n_overlap=int(o.sum()),
                share_overlap=float(o.mean()) if len(i) else math.nan,
                interval_order_acc=acc(~o), point_acc_overlap=acc(o), point_acc_separate=acc(~o))


# ------------------------------------------------------------ ensemble

def member_seed(seed, fold, layers, readout, m):
    """Training seed of ensemble member m."""
    return seed + 100 * fold + 10 * layers + tg.READOUTS.index(readout) + 7919 * m


def train_ensemble(G_tr, G_va, encoder, layers, readout, use_umi, seeds, **kw):
    """List of models trained with train_gnn.train_model, one per seed."""
    return [tg.train_model(G_tr, G_va, encoder, layers, readout, use_umi, s, **kw)[0] for s in seeds]


def ensemble_predict(models, graphs):
    """(mean, sd) over the members of their predictions on graphs."""
    P = np.vstack([tg.predict(m, graphs) for m in models])
    return P.mean(0), P.std(0)


def _ensemble_module(models):
    import torch
    from pyg_compat import torch_geometric  # noqa: F401
    from torch_geometric.data import Data

    class EnsembleWrapper(torch.nn.Module):
        """Mean of the member predictions, with the (x, edge_index, **kwargs)
        signature torch_geometric.explain expects."""

        def __init__(self, members):
            super().__init__()
            self.members = torch.nn.ModuleList(members)

        def forward(self, x, edge_index, edge_attr=None, edge_type=None, batch=None, umi=None):
            if batch is None:
                batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            d = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, edge_type=edge_type,
                     batch=batch)
            if umi is not None:
                d.umi = umi
            return torch.stack([m(d) for m in self.members]).mean(0)

    return EnsembleWrapper(models).eval()


def ensemble_module(models):
    """torch Module averaging the models; input (x, edge_index, edge_attr, edge_type, batch, umi)."""
    return _ensemble_module(models)


def _inputs(g):
    import torch

    kw = dict(edge_attr=g.edge_attr, edge_type=g.edge_type,
              batch=torch.zeros(g.num_nodes, dtype=torch.long))
    if getattr(g, "umi", None) is not None:
        kw["umi"] = g.umi
    return kw


def model_output(module, g, keep=None):
    """Prediction of module on graph g, or on the subgraph induced by the node
    indices `keep` (relabelled, edges and edge_type carried along)."""
    import torch
    from pyg_compat import torch_geometric  # noqa: F401
    from torch_geometric.utils import subgraph

    kw = _inputs(g)
    x, ei = g.x, g.edge_index
    if keep is not None:
        keep = torch.as_tensor(sorted(int(k) for k in keep), dtype=torch.long)
        ei, ea, emask = subgraph(keep, g.edge_index, g.edge_attr, relabel_nodes=True,
                                 num_nodes=g.num_nodes, return_edge_mask=True)
        x = g.x[keep]
        kw.update(edge_attr=ea, edge_type=g.edge_type[emask],
                  batch=torch.zeros(len(keep), dtype=torch.long))
    with torch.no_grad():
        return float(module(x, ei, **kw).reshape(-1)[0])


def fidelity(module, g, S):
    """(Fid+, Fid-) of eq. 5.10 for the flagged node set S on graph g:
    |f(G) - f(G minus S)| and |f(G) - f(G_S)|. NaN where the subgraph is empty."""
    S = {int(s) for s in S}
    n = g.num_nodes
    rest = [v for v in range(n) if v not in S]
    f = model_output(module, g)
    fp = abs(f - model_output(module, g, rest)) if S and rest else math.nan
    fm = abs(f - model_output(module, g, sorted(S))) if S else math.nan
    return fp, fm


def explain_nodes(module, g, epochs=200, lr=0.01, seed=0, edge_mask=True):
    """GNNExplainer node importances (n,) in [0, 1] for graph g (regression, graph level)."""
    import torch
    from pyg_compat import torch_geometric  # noqa: F401
    from torch_geometric.explain import Explainer, GNNExplainer

    torch.manual_seed(seed)
    explainer = Explainer(model=module, algorithm=GNNExplainer(epochs=epochs, lr=lr),
                          explanation_type="model", node_mask_type="object",
                          edge_mask_type="object" if edge_mask else None,
                          model_config=dict(mode="regression", task_level="graph",
                                            return_type="raw"))
    exp = explainer(g.x, g.edge_index, **_inputs(g))
    return exp.node_mask.detach().reshape(-1).numpy().astype(float)


def top_k(scores, k):
    """Indices of the k largest scores (ties: lower index first)."""
    scores = np.asarray(scores, float)
    return sorted(np.argsort(-scores, kind="stable")[:k].tolist())


def iou(a, b):
    """|a & b| / |a | b| of two index sets; NaN if both are empty."""
    a, b = set(map(int, a)), set(map(int, b))
    u = a | b
    return len(a & b) / len(u) if u else math.nan


# ------------------------------------------------------------ face geometry

def face_meshes(p):
    """Per-face geometry of part p, faces in the order of part_graphs.face_adjacency_graph.

    Returns dict: tris list of (V, T) per face, centroid (F, 3) (B-rep face
    centres, = data.pos), surf (F,) surface type index, mean_nz (F,), and the
    stitched mesh: V (n, 3), T (m, 3), tri_face (m,) face of each triangle.
    """
    import cadquery as cq
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape

    solid = pg.build_part(p)
    pg._triangulate(solid)
    fmap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(solid.wrapped, TopAbs_FACE, fmap)
    faces = [fmap.FindKey(i + 1) for i in range(fmap.Size())]
    tris = [pg._face_mesh(f) for f in faces]
    cen, surf, nz = [], [], []
    for f, (V, T) in zip(faces, tris):
        cf = cq.Face(f)
        cen.append(cf.Center().toTuple())
        surf.append(pg.surface_type(cf))
        area, n, _ = pg._tri_terms(V, T)
        nz.append(float(area @ n[:, 2] / area.sum()))
    offs = np.cumsum([0] + [len(V) for V, _ in tris[:-1]])
    return dict(tris=tris, centroid=np.array(cen), surf=np.array(surf), mean_nz=np.array(nz),
                V=np.vstack([V for V, _ in tris]),
                T=np.vstack([T + o for (_, T), o in zip(tris, offs)]),
                tri_face=np.concatenate([np.full(len(T), i) for i, (_, T) in enumerate(tris)]))


def check_faces_match(fm, pos, atol=1e-3):
    """Raise if the rebuilt faces do not match the stored graph node positions."""
    pos = np.asarray(pos, float)
    if len(fm["centroid"]) != len(pos) or not np.allclose(fm["centroid"], pos, atol=atol):
        raise ValueError("rebuilt faces do not match the stored graph")


def active_terms(p, truth=pg.TRUTH):
    """Names of the face-bearing hidden risk terms of part p whose logistic
    argument is positive (sigma > 1/2), following part_graphs.latent_risk."""
    t, f = truth, p["feature_type"]
    out = []
    if f == "ledge":
        if p["alpha"] < t["oh_alpha0"]:
            out.append("overhang")
    elif f == "thin_wall":
        if p["t"] < t["thin_t0"]:
            out.append("thin")
        if p["h"] / p["t"] > t["slender_r0"]:
            out.append("slender")
    elif f == "hole":
        if p["axis"] == "horizontal" and p["d"] > t["hole_droop_d0"]:
            out.append("droop")
        if p["d"] < t["hole_close_d0"]:
            out.append("closing")
    elif f == "channel":
        d, k = p["d"], int(p["open_ends"])
        if k == 0:
            out.append("closed")
        elif k == 1 and d < t["ch_blind_d0"]:
            out.append("blind")
        elif k == 2 and d < t["ch_open_d0"]:
            out.append("narrow")
        if d > t["ch_droop_d0"]:
            out.append("droop")
    elif f == "fillet":
        if p["la"] - t["arm_fillet_relief"] * p["r_f"] - t["arm_l0"] > 0:
            out.append("arm")
        if p["r_f"] < t["sharp_r0"]:
            out.append("sharp")
    else:
        raise ValueError(f)
    return out


def bad_faces(p, fm, truth=pg.TRUTH, tol=GEOM_TOL):
    """Sorted indices of the faces that carry an active hidden risk term of p.

    ledge: the ledge underside. thin_wall: all faces of the walls. hole: the
    hole surfaces. channel: the channel surfaces (cylinder and sealed end caps).
    fillet: the arm underside (arm term; sharp term with r_f = 0) and the fillet
    face (sharp term with r_f > 0).
    """
    terms = active_terms(p, truth)
    if not terms:
        return []
    f = p["feature_type"]
    ly, lz = p["ly"], p["lz"]
    cen, nz, surf = fm["centroid"], fm["mean_nz"], fm["surf"]
    out = set()
    for i, (V, _) in enumerate(fm["tris"]):
        if f == "ledge":
            if cen[i, 1] > ly + tol and nz[i] < -tol:
                out.add(i)
        elif f == "thin_wall":
            if V[:, 2].min() > lz - tol and cen[i, 2] > lz + tol:
                out.add(i)
        elif f == "hole":
            n, r = int(p["n_holes"]), p["d"] / 2
            for h in range(n):
                xc = p["lx"] * (h + 1) / (n + 1)
                if p["axis"] == "horizontal":
                    dist = np.hypot(V[:, 0] - xc, V[:, 2] - lz / 2)
                else:
                    dist = np.hypot(V[:, 0] - xc, V[:, 1] - ly / 2)
                if surf[i] != PLANE and np.all(np.abs(dist - r) < tol):
                    out.add(i)
        elif f == "channel":
            dist = np.hypot(V[:, 1] - ly / 2, V[:, 2] - lz / 2)
            if np.all(dist <= p["d"] / 2 + tol):
                out.add(i)
        elif f == "fillet":
            arm_under = (nz[i] < -0.99 and cen[i, 1] > ly + tol
                         and abs(cen[i, 2] - (lz - p["ta"])) < tol)
            fillet_face = (surf[i] != PLANE and V[:, 1].min() > ly - tol
                           and V[:, 2].max() < lz - p["ta"] + tol)
            if arm_under and ("arm" in terms or ("sharp" in terms and p["r_f"] <= 0)):
                out.add(i)
            if fillet_face and "sharp" in terms and p["r_f"] > 0:
                out.add(i)
    return sorted(out)


# ------------------------------------------------------------ rule checker

def ray_thickness(V, T, origins, dirs, chunk=256):
    """Distance along each ray to the first triangle hit (Moller-Trumbore), inf if none.

    V (n, 3), T (m, 3) the mesh; origins, dirs (r, 3), dirs unit. Hits at t <=
    1e-6 are ignored.
    """
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    e1, e2 = B - A, C - A
    out = np.full(len(origins), np.inf)
    for s in range(0, len(origins), chunk):
        o, d = origins[s:s + chunk, None, :], dirs[s:s + chunk, None, :]
        pv = np.cross(d, e2[None])
        det = np.sum(e1[None] * pv, axis=2)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - A[None]
        u = np.sum(tv * pv, axis=2) * inv
        qv = np.cross(tv, e1[None])
        v = np.sum(d * qv, axis=2) * inv
        t = np.sum(e2[None] * qv, axis=2) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
        out[s:s + chunk] = np.where(hit, t, np.inf).min(axis=1)
    return out


def face_thickness_share(fm, t_min=pg.T_MIN):
    """Per face, the area share of its triangles with inward ray thickness < t_min."""
    V, T = fm["V"], fm["T"]
    area, n, cen = pg._tri_terms(V, T)
    th = ray_thickness(V, T, cen - 1e-5 * n, -n)
    thin = th < t_min
    F = len(fm["tris"])
    tot = np.bincount(fm["tri_face"], weights=area, minlength=F)
    thin_a = np.bincount(fm["tri_face"], weights=area * thin, minlength=F)
    return thin_a / np.where(tot > 0, tot, 1.0)


def cavity_faces(edge_index, height, n_nodes):
    """Faces outside the connected component of the lowest face (the shell on the
    build plate): the boundary of fully enclosed voids."""
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    G.add_edges_from(np.asarray(edge_index).T.tolist())
    outer = nx.node_connected_component(G, int(np.argmin(height)))
    return sorted(set(range(n_nodes)) - outer)


def rule_flags(raw_x, edge_index, cav_gate, fm, t_min=pg.T_MIN, thin_share=0.5):
    """Rule-based checker (§6.4) from the Exercise 1 definitions.

    Returns dict rule -> sorted face indices for "overhang" (eq. 3.2 face flag),
    "thin" (eq. 3.4: inward thickness < t_min on >= thin_share of the face area),
    "cavity" (eq. 3.5 gate set: faces bounding the enclosed void) and "any" (union).
    raw_x is the unscaled node feature matrix.
    """
    raw_x = np.asarray(raw_x, float)
    n = len(raw_x)
    oh = np.flatnonzero(raw_x[:, OVERHANG_COL] > 0).tolist()
    thin = np.flatnonzero(face_thickness_share(fm, t_min) >= thin_share).tolist()
    cav = cavity_faces(edge_index, raw_x[:, pg.NODE_FEATURES.index("height")], n) \
        if cav_gate else []
    return dict(overhang=oh, thin=thin, cavity=cav, any=sorted(set(oh) | set(thin) | set(cav)))


# ------------------------------------------------------------ selection

def select_parts(rows, test_ids, n=20, seed=DEFAULT_SEED):
    """Indices (into rows) of n test parts with an active face-bearing risk term,
    n / len(FEATURE_TYPES) per type drawn with default_rng(seed), topped up from
    the remaining candidates if a type has too few."""
    rng = np.random.default_rng(seed)
    cand = [i for i in test_ids if active_terms(rows[i])]
    per = n // len(pg.FEATURE_TYPES)
    out = []
    for ft in pg.FEATURE_TYPES:
        c = [i for i in cand if rows[i]["feature_type"] == ft]
        out += rng.permutation(c)[:per].tolist()
    rest = [i for i in cand if i not in out]
    out += rng.permutation(rest)[:max(0, n - len(out))].tolist() if rest else []
    return sorted(int(i) for i in out[:n])


# ------------------------------------------------------------ one fold

def fit_fold(dataset, folds, fold, best, seed=DEFAULT_SEED, members=5, alpha=0.1,
             train_kw=None, n_random=2000):
    """Train the deep ensemble of one outer fold and calibrate its conformal quantile.

    Returns dict: models, scaler (fitted on the training part), graphs (raw),
    scaled, y, ft, te, itr, ival, ical (index arrays), q, layers, readout.
    """
    kw = dict(tg.TRAIN_DEFAULTS, **(train_kw or {}))
    n = len(dataset)
    graphs = [dataset[i] for i in range(n)]
    y = np.array([float(g.y) for g in graphs])
    fam = np.array([int(g.family_id) for g in graphs])
    ft = np.array([int(g.feature_type) for g in graphs])
    te, tr = np.flatnonzero(folds == fold), np.flatnonzero(folds != fold)
    itr, ival, ical = split_outer_train(fam, ft, tr, seed, fold)
    L, ro = best["per_fold"][fold]
    scaler = tg.fit_scaler([graphs[i] for i in itr])
    scaled = [tg.apply_scaler(g, scaler) for g in graphs]
    if best["use_umi"]:
        M = np.vstack([g.metrics.numpy().reshape(-1) for g in graphs]).astype(float)
        u, _ = tg.nested_umi(M, y, itr, seed=seed + 500 + fold, n_random=n_random)
        scaled = tg._with_umi(scaled, tg.standardise(u, itr))
    seeds = [member_seed(seed, fold, L, ro, m) for m in range(members)]
    models = train_ensemble([scaled[i] for i in itr], [scaled[i] for i in ival], best["encoder"],
                            L, ro, best["use_umi"], seeds, **kw)
    p_cal, _ = ensemble_predict(models, [scaled[i] for i in ical])
    q = conformal_quantile(np.abs(y[ical] - p_cal), alpha)
    return dict(models=models, scaler=scaler, graphs=graphs, scaled=scaled, y=y, ft=ft, te=te,
                itr=itr, ival=ival, ical=ical, q=q, layers=L, readout=ro)


def run_fold(dataset, folds, fold, best, rows=None, explain_ids=(), seed=DEFAULT_SEED,
             members=5, alpha=0.1, train_kw=None, explainer_epochs=200, n_random_draws=20,
             n_random=2000):
    """Interval rows (one per test part) and explanation rows of one outer fold.

    best: dict of best_config. rows: part parameter dicts aligned with dataset
    (needed only for explanations). explain_ids: dataset indices to explain;
    they must lie in this test fold.
    """
    fit = fit_fold(dataset, folds, fold, best, seed, members, alpha, train_kw, n_random)
    models, graphs, scaled, y, ft = fit["models"], fit["graphs"], fit["scaled"], fit["y"], fit["ft"]
    te, itr, ical, q, L, ro = (fit[k] for k in ("te", "itr", "ical", "q", "layers", "readout"))
    G = lambda idx: [scaled[i] for i in idx]  # noqa: E731
    p_te, sd_te = ensemble_predict(models, G(te))
    lo, hi = conformal_intervals(p_te, q)
    member_rmse = [tg.rmse(tg.predict(m, G(te)), y[te]) for m in models]
    ivl = []
    for k, i in enumerate(te):
        g = graphs[i]
        ivl.append(dict(fold=fold, part_id=g.part_id, feature_type=pg.FEATURE_TYPES[ft[i]],
                        y=y[i], pred=p_te[k], sd_ens=sd_te[k], lo=lo[k], hi=hi[k],
                        covered=int(lo[k] <= y[i] <= hi[k]), q=q, n_cal=len(ical),
                        n_train=len(itr), layers=L, readout=ro, encoder=best["encoder"],
                        mean_member_rmse=float(np.mean(member_rmse)), seed=seed))

    expl = []
    if len(explain_ids):
        module = ensemble_module(models)
        for i in explain_ids:
            if folds[i] != fold:
                raise ValueError(f"part {i} is not in test fold {fold}")
            p, g, gs = rows[i], graphs[i], scaled[i]
            fm = face_meshes(p)
            check_faces_match(fm, g.pos.numpy())
            bad = bad_faces(p, fm)
            if not bad:
                continue
            k = len(bad)
            mask = explain_nodes(module, gs, epochs=explainer_epochs, seed=seed + int(i),
                                 edge_mask=best["encoder"] != "RGCN")
            rules = rule_flags(g.x.numpy(), g.edge_index.numpy(), bool(g.metrics[0, 3] > 0), fm)
            flagged = {METHODS[0]: top_k(mask, k),
                       METHODS[1]: np.flatnonzero(mask >= 0.5).tolist(),
                       METHODS[2]: rules["any"]}
            f_full = model_output(module, gs)
            base = dict(fold=fold, part_id=g.part_id, feature_type=p["feature_type"],
                        terms=";".join(active_terms(p)), n_faces=g.num_nodes, n_bad=k,
                        y=y[i], pred=f_full, bad=";".join(map(str, bad)), seed=seed)
            for meth, S in flagged.items():
                fp, fmi = fidelity(module, gs, S)
                expl.append(base | dict(method=meth, n_flagged=len(S), iou=iou(S, bad),
                                        fid_plus=fp, fid_minus=fmi,
                                        flagged=";".join(map(str, S)),
                                        mask=";".join(f"{v:.3f}" for v in mask)
                                        if meth == METHODS[0] else "",
                                        rule_overhang=";".join(map(str, rules["overhang"]))
                                        if meth == METHODS[2] else "",
                                        rule_thin=";".join(map(str, rules["thin"]))
                                        if meth == METHODS[2] else "",
                                        rule_cavity=";".join(map(str, rules["cavity"]))
                                        if meth == METHODS[2] else ""))
            rng = np.random.default_rng(seed + int(i))
            draws = [sorted(rng.choice(g.num_nodes, k, replace=False).tolist())
                     for _ in range(n_random_draws)]
            fids = np.array([fidelity(module, gs, S) for S in draws], float)
            expl.append(base | dict(method=METHODS[3], n_flagged=k,
                                    iou=float(np.mean([iou(S, bad) for S in draws])),
                                    fid_plus=float(np.nanmean(fids[:, 0])),
                                    fid_minus=float(np.nanmean(fids[:, 1])),
                                    flagged="", mask="", rule_overhang="", rule_thin="",
                                    rule_cavity=""))
    return ivl, expl


def _run_fold_star(args):
    import torch

    torch.set_num_threads(1)
    root, ds_seed, folds, fold, kwargs = args
    return run_fold(tg.load_dataset(root, ds_seed), folds, fold, **kwargs)


# ------------------------------------------------------------ summaries

def pairs_table(ivl):
    """Within-fold pairs (i < j) of the test parts with their overlap flag."""
    import pandas as pd

    df = pd.DataFrame(ivl)
    out = []
    for fold, d in df.groupby("fold", sort=True):
        d = d.reset_index(drop=True)
        ov = overlapping_pairs(d["lo"], d["hi"])
        i, j = np.triu_indices(len(d), 1)
        out.append(pd.DataFrame(dict(
            fold=fold, part_i=d["part_id"].values[i], part_j=d["part_id"].values[j],
            pred_i=d["pred"].values[i], pred_j=d["pred"].values[j],
            y_i=d["y"].values[i], y_j=d["y"].values[j], overlap=ov[i, j].astype(int))))
    return pd.concat(out, ignore_index=True)


def summary_rows(ivl, expl, alpha, best):
    """(section, quantity, value) rows of the summary table."""
    import pandas as pd

    df = pd.DataFrame(ivl)
    rows = [("model", "config", best["config"]), ("model", "encoder", best["encoder"]),
            ("model", "layers/readout per fold",
             ";".join(f"{L}/{r}" for L, r in best["per_fold"])),
            ("model", "saved selected mean test rho (train_gnn, 180 training parts)",
             best["mean_rho"]),
            ("1", "nominal coverage", 1 - alpha)]
    for fold, d in df.groupby("fold", sort=True):
        rows += [("1", f"fold {fold}: q (half-width)", float(d["q"].iloc[0])),
                 ("1", f"fold {fold}: test coverage", float(d["covered"].mean())),
                 ("1", f"fold {fold}: ensemble test rho", tg.spearman(d["pred"], d["y"])),
                 ("1", f"fold {fold}: ensemble test RMSE", tg.rmse(d["pred"], d["y"]))]
    ps = [pair_summary(d["pred"], d["lo"], d["hi"], d["y"]) for _, d in df.groupby("fold")]
    n_pairs = sum(p["n_pairs"] for p in ps)
    n_ov = sum(p["n_overlap"] for p in ps)
    rows += [("1", "pooled test coverage", float(df["covered"].mean())),
             ("1", "mean interval width 2q", float(2 * df.groupby("fold")["q"].first().mean())),
             ("1", "ensemble mean test rho (over folds)",
              float(np.mean([tg.spearman(d["pred"], d["y"]) for _, d in df.groupby("fold")]))),
             ("1", "ensemble mean test RMSE (over folds)",
              float(np.mean([tg.rmse(d["pred"], d["y"]) for _, d in df.groupby("fold")]))),
             ("1", "mean single-member test RMSE", float(df.groupby("fold")["mean_member_rmse"]
                                                          .first().mean())),
             ("1", "mean ensemble SD (test)", float(df["sd_ens"].mean())),
             ("1", "within-fold test pairs", n_pairs),
             ("1", "pairs not reliably distinguishable (intervals overlap)", n_ov),
             ("1", "share not reliably distinguishable", n_ov / n_pairs if n_pairs else math.nan),
             ("1", "separated pairs: interval order matches true order",
              float(np.nanmean([p["interval_order_acc"] for p in ps]))),
             ("1", "overlapping pairs: point-prediction order matches true order",
              float(np.nanmean([p["point_acc_overlap"] for p in ps])))]
    if expl:
        ex = pd.DataFrame(expl)
        rows.append(("2", "explained parts", int(ex["part_id"].nunique())))
        for meth in METHODS:
            e = ex[ex["method"] == meth]
            rows += [("2/3", f"{meth}: mean IoU with known-bad faces", float(e["iou"].mean())),
                     ("2/3", f"{meth}: mean Fid+", float(e["fid_plus"].mean())),
                     ("2/3", f"{meth}: mean Fid-", float(e["fid_minus"].mean())),
                     ("2/3", f"{meth}: mean faces flagged", float(e["n_flagged"].mean()))]
        for ftype in pg.FEATURE_TYPES:
            for meth in (METHODS[0], METHODS[2]):
                e = ex[(ex["method"] == meth) & (ex["feature_type"] == ftype)]
                if len(e):
                    rows.append(("2/3", f"{meth}: mean IoU, {ftype}", float(e["iou"].mean())))
    return rows


# ------------------------------------------------------------ plotting

BLUE, ORANGE, GREEN = tg.COLORS["GNN without UMI"], tg.COLORS["GNN with UMI"], tg.COLORS["UMI alone"]


def _style(ax):
    ax.grid(axis="y", color=tg.GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=tg.TEXT2, labelsize=9)


def plot_intervals(ivl, path, alpha):
    """All test parts sorted by y_hat: 90 % intervals, prediction and true y; misses in orange."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D

    df = pd.DataFrame(ivl).sort_values("pred").reset_index(drop=True)
    x = np.arange(len(df))
    miss = df["covered"] == 0
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.vlines(x, df["lo"], df["hi"], color="#c9d8ea", lw=1.6)
    ax.plot(x, df["pred"], color=BLUE, lw=2)
    ax.scatter(x[~miss], df["y"][~miss], s=9, color=tg.TEXT2, zorder=3)
    ax.scatter(x[miss], df["y"][miss], s=30, color=ORANGE, edgecolors="white", linewidths=1,
               zorder=4)
    ax.set_xlabel("test parts, all outer folds, sorted by ensemble prediction", color=tg.TEXT2)
    ax.set_ylabel("outcome score s", color=tg.TEXT2)
    _style(ax)
    cov = df["covered"].mean()
    handles = [Line2D([], [], color="#c9d8ea", lw=4, label=f"{1 - alpha:.0%} conformal interval"),
               Line2D([], [], color=BLUE, lw=2, label="ensemble prediction"),
               Line2D([], [], ls="", marker="o", ms=4, color=tg.TEXT2, label="true s, covered"),
               Line2D([], [], ls="", marker="o", ms=6, color=ORANGE,
                      label=f"true s, outside ({int(miss.sum())})")]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    ax.set_title(f"Split conformal intervals (eq. 5.8), deep ensemble of the best GNN: "
                 f"empirical coverage {cov:.3f} on {len(df)} test parts (nominal {1 - alpha:.2f})",
                 fontsize=10.5, color=tg.TEXT)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_explanations(expl, path):
    """Three panels (IoU, Fid+, Fid-): mean over the explained parts per method,
    dots = single parts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    ex = pd.DataFrame(expl)
    colors = {METHODS[0]: BLUE, METHODS[1]: "#8fbbef", METHODS[2]: GREEN, METHODS[3]: "#b0b0b0"}
    labels = ["GNNExplainer\ntop-k", "GNNExplainer\nmask ≥ 0.5", "rule checker\n(Ex. 1 metrics)",
              "random k\n(floor)"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    titles = {"iou": "IoU with known-bad faces (higher is better)",
              "fid_plus": "Fid+ = |f(G) − f(G∖S)|", "fid_minus": "Fid− = |f(G) − f(G_S)|"}
    rng = np.random.default_rng(0)
    for ax, col in zip(axes, ("iou", "fid_plus", "fid_minus")):
        for k, meth in enumerate(METHODS):
            v = ex.loc[ex["method"] == meth, col].to_numpy(float)
            if not np.isfinite(v).any():          # e.g. no face flagged: Fid undefined
                ax.annotate("n/a\n(nothing\nflagged)", (k, 0), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=8,
                            color=tg.TEXT2)
                continue
            m = np.nanmean(v)
            ax.bar(k, m, 0.6, color=colors[meth])
            ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=8, color=tg.TEXT,
                       alpha=0.45, zorder=3, linewidths=0)
            ax.annotate(f"{m:.2f}", (k, m), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=tg.TEXT)
        ax.set_xticks(range(len(METHODS)), labels, fontsize=8, color=tg.TEXT)
        ax.set_title(titles[col], fontsize=10, color=tg.TEXT)
        ax.set_ylim(bottom=0)
        _style(ax)
    n = ex["part_id"].nunique()
    fig.suptitle(f"Face-level explanations on {n} test parts: bars = mean, dots = parts; "
                 "S = flagged faces, k = number of known-bad faces", fontsize=10.5, color=tg.TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------ CLI

def main(argv=None):
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="CV / training seed")
    ap.add_argument("--data-seed", type=int, default=DEFAULT_SEED, help="dataset generator seed")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--members", type=int, default=5, help="deep ensemble size")
    ap.add_argument("--alpha", type=float, default=0.1, help="miscoverage; 0.1 -> 90 %% intervals")
    ap.add_argument("--n-explain", type=int, default=20)
    ap.add_argument("--explainer-epochs", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=tg.TRAIN_DEFAULTS["epochs"])
    ap.add_argument("--encoder", choices=tg.ENCODERS, default=None,
                    help="override the best config of train_gnn_results.csv")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--readout", choices=tg.READOUTS, default="mean")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    args = ap.parse_args(argv)

    res_path = args.outdir / "tables" / "train_gnn_results.csv"
    if args.encoder is None and res_path.exists():
        best = best_config(pd.read_csv(res_path))
        if len(best["per_fold"]) != args.folds:
            raise ValueError(f"{res_path} has {len(best['per_fold'])} folds, not {args.folds}")
    else:
        best = dict(config="GNN without UMI", encoder=args.encoder or "GAT", use_umi=False,
                    per_fold=[(args.layers, args.readout)] * args.folds,
                    mean_rho=math.nan, mean_rmse=math.nan)
    print(f"model: {best['config']} {best['encoder']}, per fold {best['per_fold']}")

    root = args.outdir / "data" / "part_graphs"
    ds = tg.load_dataset(root, args.data_seed)
    rows_by_id = {r["part_id"]: r for r in pg.read_params_csv(
        args.outdir / "tables" / "part_graphs_params.csv")}
    rows = [{k: v for k, v in rows_by_id[ds[i].part_id].items() if v != ""}
            for i in range(len(ds))]
    fam = np.array([int(ds[i].family_id) for i in range(len(ds))])
    ft = np.array([int(ds[i].feature_type) for i in range(len(ds))])
    folds = tg.family_folds(fam, ft, args.folds, args.seed)
    chosen = select_parts(rows, list(range(len(ds))), args.n_explain, args.seed)
    print(f"explaining {len(chosen)} parts: {[rows[i]['part_id'] for i in chosen]}")

    kwargs = dict(best=best, rows=rows, seed=args.seed, members=args.members, alpha=args.alpha,
                  train_kw=dict(epochs=args.epochs), explainer_epochs=args.explainer_epochs)
    jobs = [(root, args.data_seed, folds, f,
             kwargs | dict(explain_ids=[i for i in chosen if folds[i] == f]))
            for f in range(args.folds)]
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(min(args.workers, len(jobs))) as ex:
            parts = list(ex.map(_run_fold_star, jobs))
    else:
        parts = [_run_fold_star(j) for j in jobs]
    print(f"done in {time.time() - t0:.0f} s")
    ivl = [r for p in parts for r in p[0]]
    expl = [r for p in parts for r in p[1]]

    tab = args.outdir / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ivl).to_csv(tab / "explain_uq_intervals.csv", index=False)
    pairs_table(ivl).to_csv(tab / "explain_uq_pairs.csv", index=False)
    pd.DataFrame(expl).to_csv(tab / "explain_uq_explanations.csv", index=False)
    summ = summary_rows(ivl, expl, args.alpha, best)
    pd.DataFrame(summ, columns=["section", "quantity", "value"]).to_csv(
        tab / "explain_uq_summary.csv", index=False)
    plot_intervals(ivl, args.outdir / "fig" / "explain_uq_intervals.png", args.alpha)
    if expl:
        plot_explanations(expl, args.outdir / "fig" / "explain_uq_explanations.png")
    for s, q, v in summ:
        print(f"[{s}] {q:66s} {v}")
    print(f"wrote {tab}/explain_uq_*.csv and {args.outdir / 'fig'}/explain_uq_*.png")
    return summ


if __name__ == "__main__":
    main()
