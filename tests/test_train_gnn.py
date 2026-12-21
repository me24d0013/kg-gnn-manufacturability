"""Tests for src/train_gnn.py: folds, losses, scaling, nested UMI, models, CV.

Small synthetic graphs with the part_graphs feature layout keep these fast.
"""
import math

import numpy as np
import pytest

import part_graphs as pg
import train_gnn as tg
from pyg_compat import torch, torch_geometric  # noqa: F401
from torch_geometric.data import Data


def toy_graph(rng, n_nodes, y, family_id=0, feature_type=0, metrics=None):
    """Random graph: n_nodes faces in a ring plus one chord, features in NODE_FEATURES order."""
    x = np.zeros((n_nodes, len(pg.NODE_FEATURES)))
    x[np.arange(n_nodes), rng.integers(0, 2, n_nodes)] = 1.0        # plane / cylinder
    x[:, 6] = rng.uniform(1, 200, n_nodes)                          # area
    x[:, 7] = rng.uniform(-1, 1, n_nodes)                           # mean_nz
    x[:, 8] = (x[:, 7] < -0.7).astype(float)
    x[:, 9] = x[:, 8] * rng.uniform(0, 1, n_nodes)
    x[:, 10] = rng.uniform(0, 20, n_nodes)                          # height
    und = [(i, (i + 1) % n_nodes) for i in range(n_nodes)] + [(0, n_nodes // 2)]
    src, dst, attr = [], [], []
    for a, b in und:
        oh = [0.0, 0.0, 0.0]
        oh[int(rng.integers(0, 3))] = 1.0
        row = oh + [float(rng.uniform(90, 270)), float(rng.uniform(1, 20))]
        src += [a, b]
        dst += [b, a]
        attr += [row, row]
    m = rng.uniform(0, 0.1, 4) if metrics is None else np.asarray(metrics, float)
    return Data(x=torch.tensor(x, dtype=torch.float32),
                edge_index=torch.tensor([src, dst], dtype=torch.long),
                edge_attr=torch.tensor(attr, dtype=torch.float32),
                y=torch.tensor([[y]], dtype=torch.float32),
                metrics=torch.tensor(m[None, :], dtype=torch.float32),
                family_id=torch.tensor([family_id]), feature_type=torch.tensor([feature_type]))


def toy_dataset(n_fam_per_type=4, n_types=2, n_var=3, seed=0):
    """Graphs whose outcome decreases with g_oh (metric 0) and the graph size."""
    rng = np.random.default_rng(seed)
    out, fam = [], 0
    for t in range(n_types):
        for _ in range(n_fam_per_type):
            for _ in range(n_var):
                g_oh = rng.uniform(0, 0.2)
                n = int(rng.integers(4, 9))
                y = math.exp(-(3 * g_oh + 0.05 * n)) + rng.normal(0, 0.01)
                out.append(toy_graph(rng, n, y, fam, t, [g_oh, rng.uniform(0, .01), 0, 0]))
            fam += 1
    return out


# ------------------------------------------------------------ folds

def test_family_folds_hold_out_whole_families_balanced():
    fam = np.repeat(np.arange(50), 6)
    ft = np.repeat(np.arange(50) % 5, 6)
    f = tg.family_folds(fam, ft, k=5, seed=1)
    for fid in range(50):
        assert len(set(f[fam == fid])) == 1
    for k in range(5):
        assert (f == k).sum() == 60
        for t in range(5):
            assert len(set(fam[(f == k) & (ft == t)])) == 2
    assert np.array_equal(f, tg.family_folds(fam, ft, k=5, seed=1))
    assert not np.array_equal(f, tg.family_folds(fam, ft, k=5, seed=2))


def test_inner_split_quarter_of_families():
    fam = np.repeat(np.arange(40), 6)
    ft = np.repeat(np.arange(40) % 5, 6)
    v = tg.inner_split(fam, ft, seed=3)
    assert v.sum() == 60                       # 2 of 8 families per type
    assert all(len(set(v[fam == i])) == 1 for i in range(40))


# ------------------------------------------------------------ metrics and loss

def test_rmse_hand_value():
    assert tg.rmse([1, 2, 3], [1, 2, 5]) == pytest.approx(math.sqrt(4 / 3))


def test_spearman_perfect_and_reversed():
    assert tg.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert tg.spearman([4, 3, 2, 1], [10, 20, 30, 40]) == pytest.approx(-1.0)


def test_pairwise_rank_loss_hand_values():
    loss = tg.pairwise_rank_loss(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]))
    assert loss.item() == pytest.approx(math.log(1 + math.exp(-1)))
    # three items, y order 2 > 1 > 0; pairs (2,1), (2,0), (1,0)
    pred, y = torch.tensor([0.0, 0.5, 2.0]), torch.tensor([0.1, 0.2, 0.3])
    hand = np.mean([math.log1p(math.exp(-d)) for d in (1.5, 2.0, 0.5)])
    assert tg.pairwise_rank_loss(pred, y).item() == pytest.approx(hand, rel=1e-6)
    # reversed predictions cost more; ties in y give no pairs
    assert tg.pairwise_rank_loss(-pred, y).item() > hand
    p = torch.tensor([1.0, 2.0], requires_grad=True)
    z = tg.pairwise_rank_loss(p, torch.tensor([0.5, 0.5]))
    assert z.item() == 0.0
    z.backward()                               # still has a gradient path


# ------------------------------------------------------------ scaling

def test_edge_types_from_convexity():
    ea = torch.tensor([[1., 0, 0, 90, 1], [0, 1, 0, 270, 1], [0, 0, 1, 180, 1]])
    assert tg.edge_types(ea).tolist() == [0, 1, 2]


def test_scaler_standardises_training_columns():
    rng = np.random.default_rng(0)
    graphs = [toy_graph(rng, 6, 0.5) for _ in range(5)]
    sc = tg.fit_scaler(graphs)
    out = [tg.apply_scaler(g, sc) for g in graphs]
    X = torch.cat([g.x for g in out]).double()
    E = torch.cat([g.edge_attr for g in out]).double()
    assert np.allclose(X[:, tg.NODE_Z_COLS].mean(0), 0, atol=1e-5)
    assert np.allclose(X[:, tg.NODE_Z_COLS].std(0, unbiased=False), 1, atol=1e-5)
    assert np.allclose(E[:, tg.EDGE_Z_COLS].mean(0), 0, atol=1e-5)
    # area went through log1p before the z-score
    raw = torch.log1p(torch.cat([g.x for g in graphs])[:, tg.AREA_COL].double())
    z = (raw - raw.mean()) / raw.std(unbiased=False)
    assert np.allclose(X[:, tg.AREA_COL], z, atol=1e-5)
    # one-hots untouched, edge types kept, input graph not modified
    assert torch.equal(out[0].x[:, :6], graphs[0].x[:, :6])
    assert torch.equal(out[0].edge_type, tg.edge_types(graphs[0].edge_attr))
    assert graphs[0].x[:, tg.AREA_COL].min() >= 1.0


# ------------------------------------------------------------ UMI

def test_nested_umi_uses_training_rows_only():
    rng = np.random.default_rng(1)
    M = np.column_stack([rng.uniform(0, .2, 40), rng.uniform(0, .01, 40),
                         np.zeros(40), np.zeros(40)])
    y = np.exp(-3 * M[:, 0]) + rng.normal(0, 0.01, 40)
    tr = np.arange(30)
    u1, cal1 = tg.nested_umi(M, y, tr, seed=0, n_random=100)
    y2 = y.copy()
    y2[30:] = rng.uniform(0, 1, 10)           # change only test outcomes
    u2, cal2 = tg.nested_umi(M, y2, tr, seed=0, n_random=100)
    assert np.array_equal(u1, u2) and np.array_equal(cal1["w"], cal2["w"])
    # cost metrics: more overhang -> lower UMI, others fixed
    Mo = M.copy()
    Mo[:, 1] = M[0, 1]
    u, _ = tg.nested_umi(Mo, y, tr, seed=0, n_random=100)
    o = np.argsort(Mo[:, 0])
    assert np.all(np.diff(u[o]) <= 1e-12)


def test_linear_map_and_standardise():
    a, b = tg.linear_map([0, 1, 2], [1, 3, 5])
    assert (a, b) == pytest.approx((2.0, 1.0))
    assert tg.linear_map([1, 1], [2, 4]) == (0.0, 3.0)
    z = tg.standardise([1.0, 3.0, 100.0], np.array([0, 1]))
    assert z == pytest.approx([-1.0, 1.0, 98.0])


# ------------------------------------------------------------ model

@pytest.mark.parametrize("enc", tg.ENCODERS)
@pytest.mark.parametrize("readout", tg.READOUTS)
@pytest.mark.parametrize("use_umi", [False, True])
def test_graph_regressor_shapes(enc, readout, use_umi):
    from torch_geometric.loader import DataLoader
    rng = np.random.default_rng(2)
    graphs = [toy_graph(rng, n, 0.5) for n in (4, 7, 5)]
    sc = tg.fit_scaler(graphs)
    graphs = tg._with_umi([tg.apply_scaler(g, sc) for g in graphs], [0.1, -0.2, 0.3])
    torch.manual_seed(0)
    model = tg.GraphRegressor(enc, len(pg.NODE_FEATURES), hidden=8, layers=2, readout=readout,
                              use_umi=use_umi).eval()
    b = next(iter(DataLoader(graphs, batch_size=3)))
    assert model(b).shape == (3,)
    assert tg.predict(model, graphs).shape == (3,)


def test_sum_and_mean_readout_differ_with_graph_size():
    rng = np.random.default_rng(3)
    graphs = [toy_graph(rng, n, 0.5) for n in (4, 8)]
    sc = tg.fit_scaler(graphs)
    graphs = [tg.apply_scaler(g, sc) for g in graphs]
    preds = {}
    for ro in tg.READOUTS:
        torch.manual_seed(0)
        m = tg.GraphRegressor("GCN", len(pg.NODE_FEATURES), hidden=8, layers=2, readout=ro).eval()
        preds[ro] = tg.predict(m, graphs)
    assert not np.allclose(preds["mean"], preds["sum"])


def test_umi_input_changes_prediction():
    rng = np.random.default_rng(4)
    g = toy_graph(rng, 5, 0.5)
    sc = tg.fit_scaler([g])
    lo, hi = tg._with_umi([tg.apply_scaler(g, sc)] * 2, [-2.0, 2.0])
    torch.manual_seed(0)
    m = tg.GraphRegressor("RGCN", len(pg.NODE_FEATURES), hidden=8, layers=2, use_umi=True).eval()
    p = tg.predict(m, [lo, hi])
    assert p[0] != pytest.approx(p[1])


def test_train_model_reduces_validation_error():
    data = toy_dataset()
    sc = tg.fit_scaler(data)
    data = [tg.apply_scaler(g, sc) for g in data]
    y = np.array([float(g.y) for g in data])
    model, val, ep = tg.train_model(data[:18], data[18:], "GCN", 2, "mean", False, seed=0,
                                    hidden=16, epochs=60, patience=60)
    assert val < tg.rmse(np.zeros(6), y[18:]) and 1 <= ep <= 60     # beats predicting 0
    assert tg.rmse(tg.predict(model, data[18:]), y[18:]) == pytest.approx(val, rel=1e-5)


# ------------------------------------------------------------ CV end to end

def test_cross_validate_and_summarise_tiny():
    data = toy_dataset(n_fam_per_type=4, n_types=2, n_var=3)
    kw = dict(k=2, seed=5, encoders=("GCN", "RGCN"), layers=(2,), readouts=("mean", "sum"),
              n_random=50, train_kw=dict(hidden=8, epochs=5, patience=5))
    rec, folds = tg.cross_validate(data, **kw)
    rec2, _ = tg.cross_validate(data, **kw)
    assert [r["rho"] for r in rec] == [r["rho"] for r in rec2]          # deterministic
    # per fold: UMI alone + 2 encoders x 2 configs x 2 readouts
    assert len(rec) == 2 * (1 + 2 * 2 * 2)
    tab = tg.summarise(rec, 2, seed=5, rank_weight=0.0)
    assert {"config", "encoder", "layers", "readout", "selected", "mean_rho", "sd_rho",
            "mean_rmse", "sd_rmse", "n_folds", "rho_f0", "rho_f1", "rmse_f0", "rmse_f1",
            "rank_weight", "seed", "chosen"} <= set(tab.columns)
    sel = tab[tab["selected"]]
    assert set(sel["config"]) == set(tg.CONFIGS) and len(sel) == 5
    assert (tab["n_folds"] == 2).all() and (tab["seed"] == 5).all()
    umi_row = sel[sel["config"] == "UMI alone"].iloc[0]
    assert umi_row["mean_rho"] == pytest.approx(
        np.mean([r["rho"] for r in rec if r["config"] == "UMI alone"]))
    # a selected row's per-fold rho is the grid row with the lowest val RMSE in that fold
    for f in range(2):
        cand = [r for r in rec if r["fold"] == f and r["config"] == "GNN with UMI"
                and r["encoder"] == "GCN"]
        best = min(cand, key=lambda r: r["val_rmse"])
        row = sel[(sel["config"] == "GNN with UMI") & (sel["encoder"] == "GCN")].iloc[0]
        assert row[f"rho_f{f}"] == pytest.approx(best["rho"])


def test_rank_weight_option_runs():
    data = toy_dataset()
    sc = tg.fit_scaler(data)
    data = [tg.apply_scaler(g, sc) for g in data]
    _, val, _ = tg.train_model(data[:18], data[18:], "GAT", 2, "sum", False, seed=0,
                               hidden=8, epochs=5, patience=5, rank_weight=0.5)
    assert np.isfinite(val)


def test_plot_results_writes_png(tmp_path):
    data = toy_dataset()
    rec, _ = tg.cross_validate(data, k=2, seed=1, encoders=("GAT",), layers=(2,),
                               readouts=("mean",), n_random=20,
                               train_kw=dict(hidden=8, epochs=2, patience=2))
    tab = tg.summarise(rec, 2, seed=1, rank_weight=0.0)
    path = tmp_path / "fig.png"
    tg.plot_results(tab, path, 2)
    assert path.stat().st_size > 1000
