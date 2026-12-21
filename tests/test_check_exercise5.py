"""Tests for src/check_exercise5.py on small synthetic graphs."""
import numpy as np
import pytest

import check_exercise5 as ex5
import train_gnn as tg
from pyg_compat import torch, torch_geometric  # noqa: F401
from test_train_gnn import toy_dataset
from torch_geometric.data import Data

TINY = dict(hidden=8, epochs=3, patience=3)


def values(rows):
    return {name: value for _, name, value in rows}


def test_mean_cosine_similarity_hand_values():
    same = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    orth = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert ex5.mean_cosine_similarity(same, torch.zeros(3, dtype=torch.long)) == pytest.approx(1.0)
    assert ex5.mean_cosine_similarity(orth, torch.zeros(2, dtype=torch.long)) == pytest.approx(0.0)
    h = torch.cat([same, orth])
    batch = torch.tensor([0, 0, 0, 1, 1])
    assert ex5.mean_cosine_similarity(h, batch) == pytest.approx(0.5)
    # a zero vector is similar to nothing: pairs (a,b)=1, (a,0)=(b,0)=0 -> 1/3
    z = torch.tensor([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0]])
    assert ex5.mean_cosine_similarity(z, torch.zeros(3, dtype=torch.long)) == pytest.approx(1 / 3)


def test_graph_diameter_path_and_ring():
    path = Data(edge_index=torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]]), num_nodes=4)
    assert ex5.graph_diameter(path) == 3
    ring = [(i, (i + 1) % 6) for i in range(6)]
    ei = torch.tensor([[a for a, b in ring] + [b for a, b in ring],
                       [b for a, b in ring] + [a for a, b in ring]])
    assert ex5.graph_diameter(Data(edge_index=ei, num_nodes=6)) == 3


def test_check_leakage_rows_and_nested_matches_train_gnn():
    data = toy_dataset()
    rows = ex5.check_leakage(data, k=2, seed=3, n_random=30, train_kw=TINY)
    v = values(rows)
    nested = v["UMI alone: nested (training folds only) mean test rho"]
    rec, _ = tg.cross_validate(data, k=2, seed=3, encoders=(), n_random=30,
                               configs=("UMI alone",))
    assert nested == pytest.approx(np.mean([r["rho"] for r in rec]))
    assert all(np.isfinite(float(x)) for x in v.values())
    assert 0 <= v["UMI alone: folds where leaked rho > nested rho"] <= 2
    assert any(name.startswith("GNN with UMI (GCN, 2 layers, mean)") for name in v)


def test_umi_scope_all_uses_test_outcomes():
    """With umi_scope='all', changing test outcomes can change the UMI weights."""
    rng = np.random.default_rng(9)
    data = []
    for g in toy_dataset():                         # two informative metrics, so weights matter
        h = g.clone()
        h.metrics = h.metrics.clone()
        h.metrics[0, 1] = float(rng.uniform(0, 0.2))
        h.y = h.y * float(np.exp(-2 * h.metrics[0, 1]))
        data.append(h)
    fam = np.array([int(g.family_id) for g in data])
    ft = np.array([int(g.feature_type) for g in data])
    folds = tg.family_folds(fam, ft, 2, 0)
    shuffled = []                                   # test outcomes replaced by noise
    for g, f in zip(data, folds):
        h = g.clone()
        if f == 0:
            h.y = torch.tensor([[float(rng.uniform(0, 1))]])
        shuffled.append(h)

    def weights(ds, scope):
        return tg.run_fold(ds, folds, 0, encoders=(), umi_scope=scope, n_random=30,
                           configs=("UMI alone",))[0]["umi_w"]

    assert weights(data, "train") == weights(shuffled, "train")
    assert weights(data, "all") != weights(shuffled, "all")
    with pytest.raises(ValueError):
        tg.run_fold(data, folds, 0, encoders=(), umi_scope="test")


def test_check_depth_rows():
    data = toy_dataset()
    rows = ex5.check_depth(data, k=2, seed=1, encoders=("GCN",), depths=(2, 6), train_kw=TINY)
    v = values(rows)
    assert 0 <= v["share of graphs with diameter <= 2"] <= v["share of graphs with diameter <= 6"] <= 1
    for L in (2, 6):
        for kind in ("trained", "random init"):
            assert -1 <= v[f"GCN {L} layers: node cosine similarity, {kind}"] <= 1
    assert v["GCN: rho(6 layers) - rho(2 layers)"] == pytest.approx(
        v["GCN 6 layers: mean test rho"] - v["GCN 2 layers: mean test rho"])


def test_check_reproducibility_exact(tmp_path):
    data = toy_dataset()
    rec, _ = tg.cross_validate(data, k=2, seed=7, encoders=("GAT",), layers=(2,),
                               readouts=("mean",), n_random=30, train_kw=TINY)
    tab = tg.summarise(rec, 2, seed=7, rank_weight=0.0)
    path = tmp_path / "train_gnn_results.csv"
    tab.to_csv(path, index=False)
    v = values(ex5.check_reproducibility(data, path, fold=1, n_random=30,
                                         train_kw=dict(TINY, rank_weight=0.0)))
    assert v["saved seed (train_gnn_results.csv)"] == 7
    for name in ("GNN without UMI GAT 2/mean", "UMI alone"):
        for q in ("rho", "rmse"):
            assert v[f"{name}: |rerun - saved| {q}"] == 0.0
            assert v[f"{name}: rerun 1 == rerun 2 bitwise ({q})"] == 1
