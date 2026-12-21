"""Tests for src/explain_uq.py: conformal intervals, pairs, ensemble, fidelity,
GNNExplainer wrapper, known-bad faces and the rule checker."""
import math

import numpy as np
import pandas as pd
import pytest

import explain_uq as eu
import part_graphs as pg
import train_gnn as tg
from pyg_compat import torch, torch_geometric  # noqa: F401
from test_train_gnn import toy_dataset, toy_graph


# ------------------------------------------------------------ model choice

def test_best_config_picks_highest_selected_gnn_rho():
    tab = pd.DataFrame([
        dict(config="GNN without UMI", encoder="GAT", selected=True, mean_rho=0.88, mean_rmse=0.1,
             chosen="4/sum;3/mean"),
        dict(config="GNN with UMI", encoder="R-GCN", selected=True, mean_rho=0.87, mean_rmse=0.1,
             chosen="2/mean;2/mean"),
        dict(config="UMI alone", encoder="UMI", selected=True, mean_rho=0.99, mean_rmse=0.1,
             chosen="geometric;geometric"),
        dict(config="GNN without UMI", encoder="GCN", selected=False, mean_rho=0.95,
             mean_rmse=0.1, chosen=""),
    ])
    b = eu.best_config(tab)
    assert b["encoder"] == "GAT" and not b["use_umi"]
    assert b["per_fold"] == [(4, "sum"), (3, "mean")]
    tab.loc[1, "mean_rho"] = 0.9
    b = eu.best_config(tab)
    assert b["encoder"] == "RGCN" and b["use_umi"]


# ------------------------------------------------------------ splits

def test_split_outer_train_family_wise_and_matches_inner_split():
    fam = np.repeat(np.arange(50), 6)
    ft = np.repeat(np.arange(50) % 5, 6)
    folds = tg.family_folds(fam, ft, 5, seed=7)
    tr = np.flatnonzero(folds != 0)
    itr, ival, ical = eu.split_outer_train(fam, ft, tr, seed=7, fold=0)
    assert len(itr) == 120 and len(ival) == 60 and len(ical) == 60
    assert not (set(itr) & set(ival)) and not (set(itr) & set(ical)) and not (set(ival) & set(ical))
    assert set(itr) | set(ival) | set(ical) == set(tr)
    for a, b in ((itr, ival), (itr, ical), (ival, ical)):
        assert not set(fam[a]) & set(fam[b])                       # whole families
    for idx in (ival, ical):
        assert all(len(set(fam[idx][ft[idx] == t])) == 2 for t in range(5))
    m = tg.inner_split(fam[tr], ft[tr], seed=7 + 1000)
    assert np.array_equal(np.sort(ival), np.sort(tr[m]))


# ------------------------------------------------------------ conformal

def test_conformal_quantile_hand_values():
    s = np.arange(1, 10, dtype=float)              # n = 9
    assert eu.conformal_quantile(s, 0.1) == 9.0    # k = ceil(10 * 0.9) = 9
    assert eu.conformal_quantile(s, 0.2) == 8.0    # k = ceil(8.0) = 8
    assert eu.conformal_quantile(s[::-1], 0.5) == 5.0
    assert eu.conformal_quantile([1, 2, 3, 4], 0.1) == math.inf   # k = 5 > n


def test_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(2000):
        e = np.abs(rng.normal(size=61))
        q = eu.conformal_quantile(e[:60], 0.1)
        cov.append(e[60] <= q)
    # marginal guarantee 1 - alpha <= cov <= 1 - alpha + 1/(n+1)
    assert 0.88 <= np.mean(cov) <= 0.93


def test_intervals_and_coverage_hand():
    lo, hi = eu.conformal_intervals([1.0, 2.0], 0.5)
    assert lo.tolist() == [0.5, 1.5] and hi.tolist() == [1.5, 2.5]
    assert eu.coverage([1.5, 3.0], lo, hi) == 0.5


def test_overlapping_pairs_and_summary():
    lo, hi = np.array([0.0, 1.0, 3.0]), np.array([1.0, 2.0, 4.0])
    ov = eu.overlapping_pairs(lo, hi)
    assert ov.tolist() == [[False, True, False], [True, False, False], [False, False, False]]
    s = eu.pair_summary(pred=[0.5, 1.5, 3.5], lo=lo, hi=hi, y=[0.6, 0.4, 3.2])
    assert s["n_pairs"] == 3 and s["n_overlap"] == 1
    assert s["share_overlap"] == pytest.approx(1 / 3)
    assert s["interval_order_acc"] == 1.0           # (0,2), (1,2): part 2 is better, as y says
    assert s["point_acc_overlap"] == 0.0            # (0,1): pred 1 > 0 but y 0 > 1


def test_pairs_table_within_fold():
    ivl = [dict(fold=f, part_id=f"P{f}{i}", pred=i, y=i, lo=i - 0.6, hi=i + 0.6)
           for f in (0, 1) for i in range(3)]
    pt = eu.pairs_table(ivl)
    assert len(pt) == 6 and set(pt["fold"]) == {0, 1}
    assert pt["overlap"].tolist() == [1, 0, 1] * 2


def test_summary_rows_counts():
    rng = np.random.default_rng(1)
    ivl = []
    for f in range(2):
        for i in range(10):
            y = rng.uniform()
            ivl.append(dict(fold=f, part_id=f"{f}_{i}", y=y, pred=y + 0.05, sd_ens=0.01,
                            lo=y - 0.1, hi=y + 0.2, covered=1, q=0.15, mean_member_rmse=0.06))
    best = dict(config="GNN without UMI", encoder="GAT", per_fold=[(2, "mean")] * 2,
                mean_rho=0.9)
    rows = {q: v for _, q, v in eu.summary_rows(ivl, [], 0.1, best)}
    assert rows["pooled test coverage"] == 1.0
    assert rows["within-fold test pairs"] == 90
    assert rows["mean interval width 2q"] == pytest.approx(0.3)
    assert rows["ensemble mean test RMSE (over folds)"] == pytest.approx(0.05)


# ------------------------------------------------------------ ensemble

def _scaled_toy():
    data = toy_dataset()
    sc = tg.fit_scaler(data)
    return [tg.apply_scaler(g, sc) for g in data]


def test_ensemble_mean_of_members_and_deterministic():
    data = _scaled_toy()
    kw = dict(hidden=8, epochs=3, patience=3)
    models = eu.train_ensemble(data[:18], data[18:], "GAT", 2, "mean", False, [1, 2, 3], **kw)
    mean, sd = eu.ensemble_predict(models, data[18:])
    P = np.vstack([tg.predict(m, data[18:]) for m in models])
    assert np.allclose(mean, P.mean(0)) and np.allclose(sd, P.std(0)) and (sd > 0).all()
    again = eu.train_ensemble(data[:18], data[18:], "GAT", 2, "mean", False, [1, 2, 3], **kw)
    assert np.array_equal(eu.ensemble_predict(again, data[18:])[0], mean)
    module = eu.ensemble_module(models)
    assert [eu.model_output(module, g) for g in data[18:]] == pytest.approx(mean.tolist(), rel=1e-5)


def test_member_seeds_distinct():
    s = {eu.member_seed(1, f, L, ro, m) for f in range(5) for L in (2, 3, 4)
         for ro in tg.READOUTS for m in range(5)}
    assert len(s) == 5 * 3 * 2 * 5


# ------------------------------------------------------------ fidelity and explanations

class SumOfFirstFeature(torch.nn.Module):
    """f(G) = sum of x[:, 0] over the nodes: removing nodes changes it by their values."""

    def forward(self, x, edge_index, edge_attr=None, edge_type=None, batch=None, umi=None):
        return x[:, 0].sum().reshape(1)


def test_fidelity_hand_values():
    rng = np.random.default_rng(5)
    g = tg.apply_scaler(toy_graph(rng, 5, 0.5), tg.fit_scaler([toy_graph(rng, 5, 0.5)]))
    g.x[:, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    m = SumOfFirstFeature()
    assert eu.model_output(m, g) == 15.0
    assert eu.model_output(m, g, [0, 4]) == 6.0
    fp, fm = eu.fidelity(m, g, {1, 2})
    assert fp == 5.0 and fm == 10.0                 # |15 - 10|, |15 - 5|
    fp, fm = eu.fidelity(m, g, range(5))
    assert math.isnan(fp) and fm == 0.0
    fp, fm = eu.fidelity(m, g, [])
    assert math.isnan(fp) and math.isnan(fm)


def test_subgraph_keeps_edge_types():
    rng = np.random.default_rng(6)
    g = toy_graph(rng, 6, 0.5)
    g = tg.apply_scaler(g, tg.fit_scaler([g]))
    torch.manual_seed(0)
    m = eu.ensemble_module([tg.GraphRegressor("RGCN", g.x.shape[1], hidden=8, layers=2)])
    v = eu.model_output(m, g, [0, 1, 2])
    assert np.isfinite(v)


def test_iou_and_top_k():
    assert eu.iou([1, 2, 3], [2, 3, 4]) == 0.5
    assert eu.iou([], [1]) == 0.0
    assert math.isnan(eu.iou([], []))
    assert eu.top_k([0.1, 0.9, 0.5, 0.9], 2) == [1, 3]
    assert eu.top_k([0.3, 0.2], 0) == []


def test_explain_nodes_shape_and_range():
    rng = np.random.default_rng(7)
    g = toy_graph(rng, 7, 0.5)
    g = tg.apply_scaler(g, tg.fit_scaler([g]))
    torch.manual_seed(0)
    models = [tg.GraphRegressor("GAT", g.x.shape[1], hidden=8, layers=2) for _ in range(2)]
    mask = eu.explain_nodes(eu.ensemble_module(models), g, epochs=5, seed=1)
    assert mask.shape == (7,) and ((mask >= 0) & (mask <= 1)).all()
    assert np.array_equal(mask, eu.explain_nodes(eu.ensemble_module(models), g, epochs=5, seed=1))


# ------------------------------------------------------------ parts, bad faces, rules

def part(ftype, **kw):
    p = dict(feature_type=ftype, family_id=0, variant=0, part_id="T", lx=18.0, ly=12.0,
             lz=10.0, r_v=0.0)
    p.update(kw)
    return p


def test_face_meshes_match_face_adjacency_graph():
    p = part("ledge", alpha=30.0, w=4.0, tip=1.0)
    fm = eu.face_meshes(p)
    g = pg.face_adjacency_graph(pg.build_part(p))
    eu.check_faces_match(fm, g["pos"])
    assert np.allclose(fm["mean_nz"], g["x"][:, 7], atol=1e-9)
    assert len(fm["tri_face"]) == len(fm["T"]) and fm["tri_face"].max() == len(g["x"]) - 1
    with pytest.raises(ValueError):
        eu.check_faces_match(fm, g["pos"] + 1.0)


def test_active_terms_thresholds():
    assert eu.active_terms(part("ledge", alpha=30.0)) == ["overhang"]
    assert eu.active_terms(part("ledge", alpha=60.0)) == []
    assert eu.active_terms(part("thin_wall", t=0.3, h=5.0)) == ["thin"]
    assert eu.active_terms(part("thin_wall", t=0.5, h=15.0)) == ["slender"]
    assert eu.active_terms(part("hole", d=8.0, axis="horizontal")) == ["droop"]
    assert eu.active_terms(part("hole", d=8.0, axis="vertical")) == []
    assert eu.active_terms(part("channel", d=3.0, open_ends=0)) == ["closed"]
    assert eu.active_terms(part("channel", d=3.0, open_ends=2)) == []
    assert eu.active_terms(part("fillet", la=12.0, r_f=0.0)) == ["arm", "sharp"]
    assert eu.active_terms(part("fillet", la=4.0, r_f=2.0)) == []


def _faces(p):
    fm = eu.face_meshes(p)
    return fm, pg.face_adjacency_graph(pg.build_part(p))


def test_bad_faces_and_rules_ledge():
    p = part("ledge", alpha=30.0, w=4.0, tip=1.0)
    fm, g = _faces(p)
    bad = eu.bad_faces(p, fm)
    assert len(bad) == 1
    i = bad[0]
    assert fm["mean_nz"][i] == pytest.approx(-math.cos(math.radians(30)), abs=1e-6)
    r = eu.rule_flags(g["x"], g["edge_index"], False, fm)
    assert r["overhang"] == bad and r["thin"] == [] and r["cavity"] == []
    assert eu.bad_faces(part("ledge", alpha=60.0, w=4.0, tip=1.0), _faces(
        part("ledge", alpha=60.0, w=4.0, tip=1.0))[0]) == []


def test_bad_faces_and_rules_thin_wall():
    p = part("thin_wall", lz=6.0, t=0.3, h=8.0, n_walls=1)
    fm, g = _faces(p)
    bad = eu.bad_faces(p, fm)
    assert len(bad) == 5                                    # 2 sides, 2 ends, top
    assert all(fm["centroid"][i, 2] > p["lz"] for i in bad)
    r = eu.rule_flags(g["x"], g["edge_index"], False, fm)
    assert len(r["thin"]) == 2 and set(r["thin"]) <= set(bad)   # the two big sides
    assert all(abs(fm["mean_nz"][i]) < 1e-6 for i in r["thin"])
    q = part("thin_wall", lz=6.0, t=1.5, h=8.0, n_walls=1)
    fq, gq = _faces(q)
    assert eu.bad_faces(q, fq) == []
    assert eu.rule_flags(gq["x"], gq["edge_index"], False, fq)["thin"] == []


def test_bad_faces_and_rules_closed_channel():
    p = part("channel", lz=12.0, d=3.0, open_ends=0)
    fm, g = _faces(p)
    bad = eu.bad_faces(p, fm)
    assert len(bad) == 3                                    # cylinder + two end caps
    r = eu.rule_flags(g["x"], g["edge_index"], True, fm)
    assert r["cavity"] == bad
    assert eu.rule_flags(g["x"], g["edge_index"], False, fm)["cavity"] == []
    assert set(r["any"]) == set(r["overhang"]) | set(r["thin"]) | set(r["cavity"])


def test_ray_thickness_slab():
    import trimesh
    m = trimesh.creation.box((2.0, 2.0, 0.3))
    o = np.array([[0.0, 0.0, 0.15 - 1e-5], [0.5, 0.5, 0.0]])
    d = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    t = eu.ray_thickness(m.vertices, m.faces, o, d)
    assert t[0] == pytest.approx(0.3, abs=1e-4) and t[1] == pytest.approx(0.5)
    assert eu.ray_thickness(m.vertices, m.faces, np.array([[0, 0, 5.0]]),
                            np.array([[0, 0, 1.0]]))[0] == math.inf


def test_cavity_faces_component():
    ei = np.array([[0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]])
    assert eu.cavity_faces(ei, np.array([0.0, 1, 2, 5, 5]), 5) == [3, 4]
    assert eu.cavity_faces(ei, np.array([9.0, 9, 9, 0, 5]), 5) == [0, 1, 2]


def test_select_parts_balanced_and_active():
    rows = []
    for ft in pg.FEATURE_TYPES:
        for k in range(10):
            r = dict(feature_type=ft)
            r.update(dict(ledge=dict(alpha=20.0 + 5 * k), thin_wall=dict(t=0.2 + 0.05 * k, h=4.0),
                          hole=dict(d=4.0 + k, axis="horizontal"),
                          channel=dict(d=3.0, open_ends=k % 3),
                          fillet=dict(la=3.0 + k, r_f=1.0))[ft])
            rows.append(r)
    sel = eu.select_parts(rows, list(range(len(rows))), n=20, seed=3)
    assert len(sel) == 20 and len(set(sel)) == 20
    assert all(eu.active_terms(rows[i]) for i in sel)
    assert sel == eu.select_parts(rows, list(range(len(rows))), n=20, seed=3)
    counts = pd.Series([rows[i]["feature_type"] for i in sel]).value_counts()
    assert (counts == 4).all()
