"""Exercise 5 'check yourself' items for the GNN regressors (study guide §5.3-5.5).

1. Leakage. The UMI is calibrated once on ALL 300 parts, test folds included,
   and the same family-wise folds are scored as in train_gnn.py. The check
   compares UMI alone and the GNN with UMI (fixed config) under the leaked and
   the nested calibration. The nested numbers are the only valid ones.
2. Depth. The 2-layer and 6-layer GNNs without UMI (mean readout, no
   selection) are compared on the test folds for GCN, GAT and R-GCN. Next to
   the scores, the check measures over-smoothing (§5.3.4) as the mean pairwise
   cosine similarity of the node embeddings h_v^(L) within each test graph.
   It does so for the trained models and at random initialisation, and also
   records the share of test graphs whose diameter is at most the depth.
3. Reproducibility. One outer fold is rerun with the seed saved in
   out/tables/train_gnn_results.csv, in a 1-thread worker as in the saved run.
   The rerun must reproduce the saved test rho and RMSE exactly, and a second
   rerun must reproduce the first bit for bit.

None of this overwrites out/tables/train_gnn_results.csv. The rows go to
out/tables/exercise5_checks.csv.

    python src/check_exercise5.py --outdir out --workers 5
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import train_gnn as tg

LEAK_ENCODER, LEAK_LAYERS, LEAK_READOUT = "GCN", 2, "mean"
DEPTHS = (2, 6)
REPRO = dict(config="GNN without UMI", encoder="GAT", layers=2, readout="mean")


# ------------------------------------------------------------ helpers

def _pool_map(fn, jobs, workers):
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            return list(ex.map(fn, jobs))
    return [fn(j) for j in jobs]


def _dataset(source):
    """source is either a dataset (list-like) or (root, data_seed) to load in a worker."""
    if isinstance(source, tuple):
        import torch

        torch.set_num_threads(1)
        return tg.load_dataset(*source)
    return source


def _arrays(ds):
    graphs = [ds[i] for i in range(len(ds))]
    fam = np.array([int(g.family_id) for g in graphs])
    ft = np.array([int(g.feature_type) for g in graphs])
    y = np.array([float(g.y) for g in graphs])
    return graphs, fam, ft, y


# ------------------------------------------------------------ check 1: leakage

def _leak_fold(args):
    source, folds, fold, scope, kw = args
    return tg.run_fold(_dataset(source), folds, fold, encoders=(LEAK_ENCODER,),
                       layers=(LEAK_LAYERS,), readouts=(LEAK_READOUT,), umi_scope=scope,
                       configs=("GNN with UMI", "UMI alone"), **kw)


def check_leakage(source, k=5, seed=tg.DEFAULT_SEED, n_random=2000, train_kw=None,
                  workers=1):
    """Rows for check 1: leaked vs nested UMI calibration on the same folds."""
    ds = _dataset(source)
    _, fam, ft, _ = _arrays(ds)
    folds = tg.family_folds(fam, ft, k, seed)
    kw = dict(seed=seed, n_random=n_random, train_kw=train_kw)
    jobs = [(source, folds, f, scope, kw) for scope in ("train", "all") for f in range(k)]
    recs = [r | {"scope": j[3]} for j, out in zip(jobs, _pool_map(_leak_fold, jobs, workers))
            for r in out]
    rows = []
    gnn = f"GNN with UMI ({tg.ENCODER_LABELS[LEAK_ENCODER]}, {LEAK_LAYERS} layers, {LEAK_READOUT})"
    for config, label in (("UMI alone", "UMI alone"), ("GNN with UMI", gnn)):
        res = {}
        for scope in ("train", "all"):
            sub = sorted((r for r in recs if r["config"] == config and r["scope"] == scope),
                         key=lambda r: r["fold"])
            res[scope] = (np.array([r["rho"] for r in sub]), np.array([r["rmse"] for r in sub]))
        name = {"train": "nested (training folds only)", "all": "LEAKED (all data incl. test)"}
        for scope in ("train", "all"):
            rho, err = res[scope]
            rows.append(("1", f"{label}: {name[scope]} mean test rho", rho.mean()))
            rows.append(("1", f"{label}: {name[scope]} mean test RMSE", err.mean()))
        d_rho = res["all"][0] - res["train"][0]
        d_err = res["all"][1] - res["train"][1]
        rows.append(("1", f"{label}: leaked - nested rho (mean over folds)", d_rho.mean()))
        rows.append(("1", f"{label}: leaked - nested RMSE (mean over folds)", d_err.mean()))
        rows.append(("1", f"{label}: folds where leaked rho > nested rho", int((d_rho > 0).sum())))
    return rows


# ------------------------------------------------------------ check 2: depth

def mean_cosine_similarity(h, batch):
    """Mean over graphs of the mean pairwise cosine similarity of node embeddings.

    h (N, d) node embeddings, batch (N,) graph index. Pairs v != u in the same
    graph; a zero vector has similarity 0 with everything. 1 means all node
    embeddings of a graph point the same way (fully over-smoothed).
    """
    import torch

    out = []
    for g in torch.unique(batch):
        x = h[batch == g]
        if len(x) < 2:
            continue
        n = x.norm(dim=1, keepdim=True)
        xn = torch.where(n > 0, x / n.clamp_min(1e-12), torch.zeros_like(x))
        S = xn @ xn.T
        m = len(x)
        out.append(float((S.sum() - S.diagonal().sum()) / (m * (m - 1))))
    return float(np.mean(out))


def graph_diameter(g):
    """Diameter (hops) of the face adjacency graph of a PyG Data (largest component)."""
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(g.num_nodes))
    G.add_edges_from(g.edge_index.T.tolist())
    comp = max(nx.connected_components(G), key=len)
    return nx.diameter(G.subgraph(comp))


def _embed_similarity(model, graphs):
    import torch
    from pyg_compat import torch_geometric  # noqa: F401
    from torch_geometric.loader import DataLoader

    model.eval()
    b = next(iter(DataLoader(graphs, batch_size=len(graphs))))
    with torch.no_grad():
        return mean_cosine_similarity(model.embed(b), b.batch)


def _depth_fold(args):
    source, folds, fold, encoders, depths, seed, train_kw = args
    import torch

    ds = _dataset(source)
    graphs, fam, ft, y = _arrays(ds)
    kw = dict(tg.TRAIN_DEFAULTS, **(train_kw or {}))
    te, tr = np.flatnonzero(folds == fold), np.flatnonzero(folds != fold)
    val = tg.inner_split(fam[tr], ft[tr], seed=seed + 1000 + fold)
    itr, iva = tr[~val], tr[val]
    sc = tg.fit_scaler([graphs[i] for i in itr])
    scaled = [tg.apply_scaler(g, sc) for g in graphs]
    G_tr, G_va, G_te = ([scaled[i] for i in idx] for idx in (itr, iva, te))
    out = []
    for enc in encoders:
        for L in depths:
            t_seed = seed + 100 * fold + 10 * L
            torch.manual_seed(t_seed)
            init = tg.GraphRegressor(enc, G_tr[0].x.shape[1], kw["hidden"], L, "mean", False,
                                     kw["dropout"])
            cos_init = _embed_similarity(init, G_te)
            model, v, ep = tg.train_model(G_tr, G_va, enc, L, "mean", False, t_seed, **kw)
            p = tg.predict(model, G_te)
            out.append(dict(fold=fold, encoder=enc, layers=L, rho=tg.spearman(p, y[te]),
                            rmse=tg.rmse(p, y[te]), val_rmse=v, epochs=ep,
                            cos_trained=_embed_similarity(model, G_te), cos_init=cos_init))
    return out


def check_depth(source, k=5, seed=tg.DEFAULT_SEED, encoders=tg.ENCODERS, depths=DEPTHS,
                train_kw=None, workers=1):
    """Rows for check 2: shallow vs deep GNN without UMI, with over-smoothing measures."""
    ds = _dataset(source)
    graphs, fam, ft, _ = _arrays(ds)
    folds = tg.family_folds(fam, ft, k, seed)
    jobs = [(source, folds, f, tuple(encoders), tuple(depths), seed, train_kw) for f in range(k)]
    recs = [r for out in _pool_map(_depth_fold, jobs, workers) for r in out]
    diam = np.array([graph_diameter(g) for g in graphs])
    rows = [("2", "test graph diameter (hops), median", float(np.median(diam))),
            ("2", "test graph diameter (hops), max", float(diam.max()))]
    for L in depths:
        rows.append(("2", f"share of graphs with diameter <= {L}", float((diam <= L).mean())))
    lo, hi = min(depths), max(depths)
    for enc in encoders:
        lab = tg.ENCODER_LABELS[enc]
        m = {}
        for L in depths:
            sub = [r for r in recs if r["encoder"] == enc and r["layers"] == L]
            m[L] = {q: np.array([r[q] for r in sorted(sub, key=lambda r: r["fold"])])
                    for q in ("rho", "rmse", "cos_trained", "cos_init")}
            rows += [("2", f"{lab} {L} layers: mean test rho", m[L]["rho"].mean()),
                     ("2", f"{lab} {L} layers: mean test RMSE", m[L]["rmse"].mean()),
                     ("2", f"{lab} {L} layers: node cosine similarity, trained",
                      m[L]["cos_trained"].mean()),
                     ("2", f"{lab} {L} layers: node cosine similarity, random init",
                      m[L]["cos_init"].mean())]
        rows += [("2", f"{lab}: rho({hi} layers) - rho({lo} layers)",
                  (m[hi]["rho"] - m[lo]["rho"]).mean()),
                 ("2", f"{lab}: RMSE({hi} layers) - RMSE({lo} layers)",
                  (m[hi]["rmse"] - m[lo]["rmse"]).mean()),
                 ("2", f"{lab}: folds where {hi} layers has lower rho",
                  int((m[hi]["rho"] < m[lo]["rho"]).sum()))]
    return rows


# ------------------------------------------------------------ check 3: reproducibility

def _repro_fold(args):
    source, folds, fold, seed, n_random, train_kw = args
    return tg.run_fold(_dataset(source), folds, fold, encoders=(REPRO["encoder"],),
                       layers=(REPRO["layers"],), readouts=(REPRO["readout"],), seed=seed,
                       n_random=n_random, train_kw=train_kw,
                       configs=(REPRO["config"], "UMI alone"))


def check_reproducibility(source, saved_table, fold=0, n_random=2000, train_kw=None,
                          workers=1):
    """Rows for check 3: rerun one fold twice with the saved seed, compare to the table."""
    import pandas as pd

    tab = pd.read_csv(saved_table)
    seed = int(tab["seed"].iloc[0])
    k = int(tab["n_folds"].iloc[0])
    if train_kw is None:
        train_kw = {q: int(tab[q].iloc[0]) for q in ("epochs", "patience", "hidden")
                    if q in tab.columns}
        train_kw["rank_weight"] = float(tab["rank_weight"].iloc[0])
    ds = _dataset(source)
    _, fam, ft, _ = _arrays(ds)
    folds = tg.family_folds(fam, ft, k, seed)
    job = (source, folds, fold, seed, n_random, train_kw)
    runs = _pool_map(_repro_fold, [job, job], workers)
    grid = tab[(tab["config"] == REPRO["config"])
               & (tab["encoder"] == tg.ENCODER_LABELS[REPRO["encoder"]])
               & (tab["layers"].astype(str) == str(REPRO["layers"]))
               & (tab["readout"] == REPRO["readout"]) & (~tab["selected"].astype(bool))].iloc[0]
    umi_row = tab[tab["config"] == "UMI alone"].iloc[0]
    rows = [("3", "saved seed (train_gnn_results.csv)", seed),
            ("3", "fold rerun", fold)]
    lab = f"{REPRO['config']} {tg.ENCODER_LABELS[REPRO['encoder']]} {REPRO['layers']}/{REPRO['readout']}"
    for config, saved, name in ((REPRO["config"], grid, lab), ("UMI alone", umi_row, "UMI alone")):
        r1 = next(r for r in runs[0] if r["config"] == config)
        r2 = next(r for r in runs[1] if r["config"] == config)
        for q in ("rho", "rmse"):
            s = float(saved[f"{q}_f{fold}"])
            rows += [("3", f"{name}: saved test {q}", s),
                     ("3", f"{name}: rerun test {q}", r1[q]),
                     ("3", f"{name}: |rerun - saved| {q}", abs(r1[q] - s)),
                     ("3", f"{name}: rerun 1 == rerun 2 bitwise ({q})", int(r1[q] == r2[q]))]
    return rows


# ------------------------------------------------------------ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    ap.add_argument("--data-seed", type=int, default=tg.DEFAULT_SEED)
    ap.add_argument("--seed", type=int, default=tg.DEFAULT_SEED, help="CV seed for checks 1-2")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=tg.TRAIN_DEFAULTS["epochs"])
    ap.add_argument("--n-random", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--only", nargs="+", choices=("1", "2", "3"), default=["1", "2", "3"])
    args = ap.parse_args(argv)

    source = (args.outdir / "data" / "part_graphs", args.data_seed)
    kw = dict(epochs=args.epochs)
    rows = []
    if "1" in args.only:
        rows += check_leakage(source, args.folds, args.seed, args.n_random, kw, args.workers)
    if "2" in args.only:
        rows += check_depth(source, args.folds, args.seed, train_kw=kw, workers=args.workers)
    if "3" in args.only:
        rows += check_reproducibility(source, args.outdir / "tables" / "train_gnn_results.csv",
                                      n_random=args.n_random, workers=args.workers)
    for check, name, value in rows:
        print(f"[{check}] {name:72s} {value}")
    path = args.outdir / "tables" / "exercise5_checks.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["check", "quantity", "value"])
        w.writerows((c, n, v if isinstance(v, str) else repr(float(v))) for c, n, v in rows)
    print(f"wrote {path}")
    return rows


if __name__ == "__main__":
    main()
