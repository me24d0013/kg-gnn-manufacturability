"""Tests for src/check_exercise6.py: coverage spread, thin-wall case helpers, redesign."""
import math

import numpy as np
import pandas as pd
import pytest

import check_exercise6 as c6
import explain_uq as eu
import part_graphs as pg
import train_gnn as tg
from pyg_compat import torch  # noqa: F401


# ------------------------------------------------------------ 1: coverage

def test_conformal_coverage_moments_match_simulation():
    mean, sd = c6.conformal_coverage_moments(60, 60, 0.1)
    assert mean == pytest.approx(55 / 61)                   # k = ceil(61 * 0.9) = 55
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(4000):
        e = np.abs(rng.normal(size=120))
        q = eu.conformal_quantile(e[:60], 0.1)
        cov.append(np.mean(e[60:] <= q))
    assert np.mean(cov) == pytest.approx(mean, abs=0.005)
    assert np.std(cov) == pytest.approx(sd, rel=0.08)
    # infinite test fold: only the Beta spread of the calibration draw is left
    _, sd_inf = c6.conformal_coverage_moments(60, 10 ** 9, 0.1)
    assert sd_inf == pytest.approx(math.sqrt(55 * 6 / (61 ** 2 * 62)), rel=1e-6)


def test_coverage_rows_numbers():
    rows = []
    for f in range(2):
        for i in range(10):
            rows.append(dict(fold=f, feature_type="ledge" if i % 2 else "hole", y=0.5,
                             pred=0.5 + (0.3 if (f == 1 and i < 4) else 0.0), q=0.1, n_cal=60,
                             covered=int(not (f == 1 and i < 4))))
    out = {q: v for _, q, v in c6.coverage_rows(pd.DataFrame(rows), 0.1)}
    assert out["fold 0: coverage"] == 1.0 and out["fold 1: coverage"] == 0.6
    assert out["pooled empirical coverage"] == pytest.approx(0.8)
    assert out["gap: pooled coverage - target"] == pytest.approx(-0.1)
    _, sd = c6.conformal_coverage_moments(60, 10, 0.1)
    assert out["sd of pooled coverage under exchangeability"] == pytest.approx(sd / math.sqrt(2))
    assert out["one-sided p-value of a shortfall this large"] < 0.5
    assert "fold 1" in out["explanation"]


# ------------------------------------------------------------ 2: thin-wall case

def wall_part(t=0.24, n_walls=1):
    return dict(feature_type="thin_wall", family_id=0, variant=0, part_id="TW", lx=16.0, ly=12.0,
                lz=5.0, r_v=0.0, t=t, h=10.0, n_walls=n_walls)


def test_choose_thin_wall_part():
    rows = [wall_part(0.3), wall_part(0.2, 2), wall_part(0.25), wall_part(0.8),
            dict(feature_type="ledge", alpha=20.0)]
    assert c6.choose_thin_wall_part(rows) == 2
    with pytest.raises(ValueError):
        c6.choose_thin_wall_part([wall_part(0.8)])


def test_face_roles_and_table_on_built_part():
    p = wall_part()
    fm = eu.face_meshes(p)
    roles = c6.face_roles(p, fm)
    assert sorted(r for r in roles if r.startswith("wall")) == [
        "wall end +y", "wall end -y", "wall side +x", "wall side -x", "wall top"]
    assert roles.count("block bottom") == 1 and roles.count("block top") == 1
    g = pg.face_adjacency_graph(pg.build_part(p))
    mask = np.linspace(0.1, 0.9, len(roles))
    tab = c6.face_table(p, fm, g["x"], g["edge_index"], False, mask)
    assert [t["rank"] for t in tab] == list(range(len(roles), 0, -1))
    sides = [t for t in tab if t["role"].startswith("wall side")]
    assert all(t["rule_thin"] and t["bad"] and t["thin_share"] == 1.0 for t in sides)
    assert sum(t["bad"] for t in tab) == 5


def test_case_rows_and_plot(tmp_path):
    p = wall_part()
    fm = eu.face_meshes(p)
    g = pg.face_adjacency_graph(pg.build_part(p))
    raw = pg.to_data(dict(g, metrics=np.zeros(4)), p, 0.5, 0, 1)
    gs = tg.apply_scaler(raw, tg.fit_scaler([raw]))
    torch.manual_seed(0)
    module = eu.ensemble_module([tg.GraphRegressor("GAT", gs.x.shape[1], hidden=8, layers=2)])
    roles = c6.face_roles(p, fm)
    mask = np.array([0.9 if r.startswith("wall side") else 0.1 for r in roles])
    tab = c6.face_table(p, fm, g["x"], g["edge_index"], False, mask)
    out = {q: v for _, q, v in c6.case_rows(p, tab, module, gs)}
    assert out["GNNExplainer top-k: wall side faces flagged"] == 2
    assert out["rule checker: IoU with wall faces"] == pytest.approx(0.4)
    # top-5 = 2 wall sides + 3 lowest-index block faces (ties): IoU = 2 / 8
    assert out["GNNExplainer top-k: IoU with wall faces"] == pytest.approx(0.25)
    assert "both wall side faces" in out["verdict"]
    path = tmp_path / "case.png"
    c6.plot_case(p, fm, tab, path, 0.5, (0.3, 0.7))
    assert path.stat().st_size > 10_000


# ------------------------------------------------------------ 4: redesign

def test_redesign_thin_wall_uses_ontology_rule():
    import ontology
    q, action, t_min = c6.redesign_thin_wall(wall_part(0.24))
    assert action == ontology.MITIGATIONS["Warpage"] == "IncreaseWallThickness"
    assert t_min == max(m[2] for m in ontology.MATERIALS)
    assert q["t"] == pytest.approx(c6.REDESIGN_MARGIN * t_min) and q["t"] > t_min
    assert q["part_id"] == "TW_R" and q["h"] == 10.0
    assert "thin" not in eu.active_terms(q)
    q2, _, _ = c6.redesign_thin_wall(wall_part(2.0))
    assert q2["t"] == 2.0                                   # never thins a wall


def test_regenerate_labels_with_noise_free_truth():
    q, _, _ = c6.redesign_thin_wall(wall_part(0.24))
    data, z = c6.regenerate(q, seed=3)
    assert float(data.y) == pytest.approx(math.exp(-pg.latent_risk(q)), rel=1e-6)
    assert z == pytest.approx(pg.latent_risk(q))
    assert data.num_nodes == 11 and int(data.seed) == 3
    assert float(data.metrics[0, 1]) < 0.01                 # g_thin of a 0.6 mm wall
