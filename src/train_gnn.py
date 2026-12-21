"""Graph-level GNN regressors of the build outcome, and the §5.5 leakage comparison.

Data: the face adjacency graphs of src/part_graphs.py (300 parts, 50 design
families x 6 variants). Target: the hidden outcome score s = data.y. It is never
a UMI value (study guide §5.5).

Encoders (one graph-level regressor each, readout -> MLP head -> s_hat):

    GCN    GCNConv, eq. 5.2; edge attributes unused
    GAT    GATConv (4 heads, averaged), eq. 5.3; edge attributes as edge_dim
    RGCN   RGCNConv, eq. 5.4, on the face adjacency graph with the edge
           convexity (convex, concave, smooth) as 3 relation types. This
           stands in for R-GCN on the heterogeneous KG of §5.2.2, not yet built.

with 2-4 layers and mean or sum readout.

Evaluation (Algorithm 5 of §5.9)
--------------------------------
Outer loop: design-family-wise k-fold CV with a fixed seed. Whole families are
held out, balanced over the five feature types. Inside each outer training set,
an inner family-wise split holds out 2 of every 8 families per feature type
(25 %). Every (layers, readout) configuration is trained on the inner-training
part, early-stopped on the inner-validation part, and the configuration with the
lowest inner-validation RMSE is the "selected" one, whose outer-test rho and RMSE
are the headline numbers. All grid configurations are also reported, flagged
selected = False, as diagnostics only: picking among them on test scores would
be optimistic.

The three configurations of §5.5:

    GNN without UMI   graph only
    GNN with UMI      the UMI as a graph-level input, concatenated to the readout
    UMI alone         Spearman rho of the UMI; RMSE of a linear map UMI -> s

UMI, nested: min-max bounds and calibrated (w*, H*) (eq. 1.2, umi.calibrate)
are fitted on training rows only. For the GNN with UMI, on the inner-training
rows the GNN itself is trained on; for UMI alone, on the whole outer training
fold. No test outcome reaches any UMI weight. The UMI uses the four Exercise 1
metrics stored on the graphs (g_oh, g_thin, g_cav, cav_gate), all costs. No AHP
prior is used, because config/ahp_pairwise.csv covers the six O1 metrics of
umi.py, not these four.

Loss: MSE + rank_weight * L_rank, with L_rank the pairwise logistic loss of
eq. 5.7 over the pairs of a mini-batch (multi-task form of eq. 5.5).

    python src/train_gnn.py --seed 20261221 --folds 5 --workers 5
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import part_graphs as pg
import umi as umi_mod

DEFAULT_SEED = pg.DEFAULT_SEED
ENCODERS = ("GCN", "GAT", "RGCN")
ENCODER_LABELS = {"GCN": "GCN", "GAT": "GAT", "RGCN": "R-GCN"}
READOUTS = ("mean", "sum")
CONFIGS = ("GNN without UMI", "GNN with UMI", "UMI alone")
N_RELATIONS = 3                      # convex, concave, smooth
AREA_COL = pg.NODE_FEATURES.index("area")
NODE_Z_COLS = [pg.NODE_FEATURES.index(c) for c in ("area", "mean_nz", "height")]
EDGE_Z_COLS = [pg.EDGE_FEATURES.index(c) for c in ("dihedral_deg", "length")]
UMI_BENEFIT = np.zeros(len(pg.METRIC_NAMES), dtype=bool)   # all four metrics are costs

TRAIN_DEFAULTS = dict(hidden=64, dropout=0.1, lr=1e-3, weight_decay=1e-4, batch_size=32,
                      epochs=300, patience=40, rank_weight=0.0)


# ------------------------------------------------------------ folds

def family_folds(family_id, feature_type, k=5, seed=DEFAULT_SEED):
    """Fold index (0..k-1) of every part, holding out whole design families.

    The families of each feature type are shuffled with default_rng(seed) and
    dealt round-robin to the folds (the deal starts where the previous type
    stopped), so every fold gets about the same number of families of each type.
    """
    family_id = np.asarray(family_id)
    feature_type = np.asarray(feature_type)
    rng = np.random.default_rng(seed)
    fam_fold, start = {}, 0
    for ft in np.unique(feature_type):
        fams = np.unique(family_id[feature_type == ft])
        for j, f in enumerate(rng.permutation(fams)):
            fam_fold[int(f)] = (start + j) % k
        start = (start + len(fams)) % k
    return np.array([fam_fold[int(f)] for f in family_id])


def inner_split(family_id, feature_type, seed):
    """Boolean mask of the inner-validation parts: one of four family-wise folds."""
    return family_folds(family_id, feature_type, k=4, seed=seed) == 0


# ------------------------------------------------------------ metrics and loss

def rmse(pred, y):
    """Root mean squared error."""
    pred, y = np.asarray(pred, float).ravel(), np.asarray(y, float).ravel()
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def spearman(pred, y):
    """Spearman rho (average ranks for ties), umi.spearman."""
    return umi_mod.spearman(np.asarray(pred, float).ravel(), np.asarray(y, float).ravel())


def pairwise_rank_loss(pred, y):
    """Eq. 5.7: mean over pairs (j, l) with y_j > y_l of log(1 + exp(-(s_j - s_l))).

    pred and y are 1-D tensors of one mini-batch. Averaging over the pairs (the
    sum in eq. 5.7 divided by their number) keeps the scale independent of the
    batch size. Returns 0 (with a gradient path) if no pair is ordered.
    """
    import torch
    import torch.nn.functional as F

    pred, y = pred.reshape(-1), y.reshape(-1)
    mask = (y[:, None] - y[None, :]) > 0
    if not bool(mask.any()):
        return pred.sum() * 0.0
    return F.softplus(-(pred[:, None] - pred[None, :]))[mask].mean()


# ------------------------------------------------------------ feature scaling

def edge_types(edge_attr):
    """Relation index of each edge from its convexity one-hot: 0 convex, 1 concave, 2 smooth."""
    return edge_attr[:, :N_RELATIONS].argmax(dim=1)


def fit_scaler(graphs):
    """Means and SDs of the scaled node and edge columns over the training graphs.

    Node area is log1p-transformed first. Columns: NODE_Z_COLS (area, mean_nz,
    height) and EDGE_Z_COLS (dihedral, length). A zero SD is replaced by 1.
    """
    import torch

    X = torch.cat([g.x for g in graphs]).double().clone()
    X[:, AREA_COL] = torch.log1p(X[:, AREA_COL])
    E = torch.cat([g.edge_attr for g in graphs]).double()
    xs, es = X[:, NODE_Z_COLS], E[:, EDGE_Z_COLS]

    def sd(a):
        s = a.std(dim=0, unbiased=False)
        return torch.where(s > 0, s, torch.ones_like(s))

    return dict(x_mean=xs.mean(0), x_sd=sd(xs), e_mean=es.mean(0), e_sd=sd(es))


def apply_scaler(g, scaler):
    """Copy of graph g with scaled features and an edge_type attribute (from the raw one-hots)."""
    import torch

    h = copy.copy(g)
    h.edge_type = edge_types(g.edge_attr)
    x = g.x.double().clone()
    x[:, AREA_COL] = torch.log1p(x[:, AREA_COL])
    x[:, NODE_Z_COLS] = (x[:, NODE_Z_COLS] - scaler["x_mean"]) / scaler["x_sd"]
    e = g.edge_attr.double().clone()
    e[:, EDGE_Z_COLS] = (e[:, EDGE_Z_COLS] - scaler["e_mean"]) / scaler["e_sd"]
    h.x, h.edge_attr = x.float(), e.float()
    return h


# ------------------------------------------------------------ UMI, nested

def nested_umi(M, y, train_idx, seed=0, n_random=2000):
    """UMI of all rows, with bounds and (w*, H*) fitted on the train_idx rows only.

    M (n, 4) raw metrics in METRIC_NAMES order, y (n,) outcomes. Only y[train_idx]
    is read. Returns (u, cal) with u (n,) the UMI (higher = more manufacturable)
    and cal the umi.calibrate result.
    """
    M = np.asarray(M, float)
    y = np.asarray(y, float)
    lo, hi = umi_mod.minmax_fit(M[train_idx])
    Phi = umi_mod.minmax_apply(M, lo, hi, benefit=UMI_BENEFIT)
    cal = umi_mod.calibrate(Phi[train_idx], y[train_idx], ahp_w=None, seed=seed,
                            n_random=n_random)
    return umi_mod.umi(Phi, cal["w"], cal["agg"]), cal


def linear_map(u_train, y_train):
    """(slope, intercept) of the least-squares line y ~ u on the training rows."""
    u_train = np.asarray(u_train, float)
    if np.ptp(u_train) == 0:
        return 0.0, float(np.mean(y_train))
    a, b = np.polyfit(u_train, np.asarray(y_train, float), 1)
    return float(a), float(b)


def standardise(u, train_idx):
    """z-score of u with the mean and SD of the training rows (SD 0 -> 1)."""
    u = np.asarray(u, float)
    m, s = u[train_idx].mean(), u[train_idx].std()
    return (u - m) / (s if s > 0 else 1.0)


# ------------------------------------------------------------ model

def _model_class():
    import torch
    from torch import nn
    from pyg_compat import torch_geometric  # noqa: F401
    from torch_geometric.nn import GATConv, GCNConv, RGCNConv, global_add_pool, global_mean_pool

    class GraphRegressor(nn.Module):
        """Encoder (GCN / GAT / RGCN) x layers -> mean or sum readout -> MLP -> scalar.

        With use_umi, the graph-level attribute `umi` (B, 1) is concatenated to
        the readout before the head.
        """

        def __init__(self, encoder, in_dim, hidden=64, layers=3, readout="mean",
                     use_umi=False, dropout=0.1, edge_dim=len(pg.EDGE_FEATURES)):
            super().__init__()
            if encoder not in ENCODERS:
                raise ValueError(encoder)
            if readout not in READOUTS:
                raise ValueError(readout)
            self.encoder, self.readout, self.use_umi, self.dropout = encoder, readout, use_umi, dropout
            self.convs = nn.ModuleList()
            for i in range(layers):
                d_in = in_dim if i == 0 else hidden
                if encoder == "GCN":
                    conv = GCNConv(d_in, hidden)
                elif encoder == "GAT":
                    conv = GATConv(d_in, hidden, heads=4, concat=False, edge_dim=edge_dim)
                else:
                    conv = RGCNConv(d_in, hidden, num_relations=N_RELATIONS)
                self.convs.append(conv)
            self.head = nn.Sequential(nn.Linear(hidden + int(use_umi), hidden), nn.ReLU(),
                                      nn.Linear(hidden, 1))

        def embed(self, data):
            """Node representations h_v^(L) after the last message passing layer."""
            h = data.x
            for conv in self.convs:
                if self.encoder == "GCN":
                    h = conv(h, data.edge_index)
                elif self.encoder == "GAT":
                    h = conv(h, data.edge_index, data.edge_attr)
                else:
                    h = conv(h, data.edge_index, data.edge_type)
                h = torch.relu(h)
                h = nn.functional.dropout(h, self.dropout, self.training)
            return h

        def forward(self, data):
            h = self.embed(data)
            batch = data.batch if getattr(data, "batch", None) is not None else \
                torch.zeros(h.shape[0], dtype=torch.long)
            pool = global_mean_pool if self.readout == "mean" else global_add_pool
            g = pool(h, batch)
            if self.use_umi:
                g = torch.cat([g, data.umi.reshape(-1, 1)], dim=1)
            return self.head(g).reshape(-1)

    return GraphRegressor


def __getattr__(name):  # lazy, so importing this module does not import PyG
    if name == "GraphRegressor":
        return _model_class()
    raise AttributeError(name)


# ------------------------------------------------------------ training

def predict(model, graphs, batch_size=64):
    """Predictions (n,) of model on a list of graphs, in order."""
    import torch
    from pyg_compat import torch_geometric  # noqa: F401
    from torch_geometric.loader import DataLoader

    model.eval()
    out = []
    with torch.no_grad():
        for b in DataLoader(graphs, batch_size=batch_size, shuffle=False):
            out.append(model(b))
    return torch.cat(out).numpy().astype(float)


def train_model(train_graphs, val_graphs, encoder, layers, readout, use_umi, seed,
                hidden=64, dropout=0.1, lr=1e-3, weight_decay=1e-4, batch_size=32,
                epochs=300, patience=40, rank_weight=0.0):
    """Train one GraphRegressor with Adam, early-stopped on the validation MSE.

    Loss per batch: MSE + rank_weight * pairwise_rank_loss (eq. 5.7). Returns
    (model with the best validation state, best validation RMSE, epochs run).
    """
    import torch
    from pyg_compat import torch_geometric  # noqa: F401
    from torch_geometric.loader import DataLoader

    torch.manual_seed(seed)
    model = _model_class()(encoder, train_graphs[0].x.shape[1], hidden, layers, readout,
                           use_umi, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True, generator=gen)
    y_val = np.array([float(g.y) for g in val_graphs])
    best, best_state, wait, ep = math.inf, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        for b in loader:
            opt.zero_grad()
            pred = model(b)
            y = b.y.reshape(-1)
            loss = torch.nn.functional.mse_loss(pred, y)
            if rank_weight > 0:
                loss = loss + rank_weight * pairwise_rank_loss(pred, y)
            loss.backward()
            opt.step()
        v = rmse(predict(model, val_graphs), y_val)
        if v < best - 1e-6:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, ep


# ------------------------------------------------------------ cross-validation

def _with_umi(graphs, u):
    import torch

    out = []
    for g, v in zip(graphs, u):
        h = copy.copy(g)
        h.umi = torch.tensor([[v]], dtype=torch.float32)
        out.append(h)
    return out


def run_fold(dataset, folds, fold, encoders=ENCODERS, layers=(2, 3, 4), readouts=READOUTS,
             seed=DEFAULT_SEED, n_random=2000, train_kw=None, umi_scope="train",
             configs=CONFIGS):
    """All results of one outer fold: a list of dicts, one per (method, config).

    Keys: fold, config, encoder, layers, readout, rho, rmse, val_rmse, epochs.
    GNN rows are trained on the inner-training rows and early-stopped and
    compared on the inner-validation rows; rho and rmse are on the outer test fold.

    umi_scope "train" (the only valid evaluation) calibrates the UMI on training
    rows as described in the module docstring. "all" deliberately leaks: the UMI
    bounds and weights are fitted on all rows, test fold included. It exists
    only for the leakage demonstration of check_exercise5.py. `configs` limits
    which of CONFIGS are run.
    """
    if umi_scope not in ("train", "all"):
        raise ValueError(umi_scope)
    kw = dict(TRAIN_DEFAULTS, **(train_kw or {}))
    n = len(dataset)
    graphs = [dataset[i] for i in range(n)]
    y = np.array([float(g.y) for g in graphs])
    M = np.vstack([g.metrics.numpy().reshape(-1) for g in graphs]).astype(float)
    fam = np.array([int(g.family_id) for g in graphs])
    ft = np.array([int(g.feature_type) for g in graphs])
    te = np.flatnonzero(folds == fold)
    tr = np.flatnonzero(folds != fold)
    val_mask = inner_split(fam[tr], ft[tr], seed=seed + 1000 + fold)
    itr, iva = tr[~val_mask], tr[val_mask]
    rows = []
    every = np.arange(n)

    # UMI alone: calibrated on the whole outer training fold
    u, cal = nested_umi(M, y, every if umi_scope == "all" else tr, seed=seed + fold,
                        n_random=n_random)
    a, b = linear_map(u[tr], y[tr])
    if "UMI alone" in configs:
        rows.append(dict(fold=fold, config="UMI alone", encoder="UMI", layers="", readout=cal["agg"],
                         rho=spearman(u[te], y[te]), rmse=rmse(a * u[te] + b, y[te]),
                         val_rmse=np.nan, epochs=0,
                         umi_w=";".join(f"{w:.3f}" for w in cal["w"])))

    # GNN inputs: scaler and UMI fitted on the inner-training rows only
    scaler = fit_scaler([graphs[i] for i in itr])
    scaled = [apply_scaler(g, scaler) for g in graphs]
    u_in, cal_in = nested_umi(M, y, every if umi_scope == "all" else itr, seed=seed + 500 + fold,
                              n_random=n_random)
    scaled = _with_umi(scaled, standardise(u_in, itr))
    G_tr, G_va, G_te = ([scaled[i] for i in idx] for idx in (itr, iva, te))
    for enc in encoders:
        for config in [c for c in CONFIGS[:2] if c in configs]:
            use_umi = config == "GNN with UMI"
            for L in layers:
                for ro in readouts:
                    t_seed = seed + 100 * fold + 10 * L + READOUTS.index(ro)
                    model, val, ep = train_model(G_tr, G_va, enc, L, ro, use_umi, t_seed, **kw)
                    p = predict(model, G_te)
                    rows.append(dict(fold=fold, config=config, encoder=enc, layers=L, readout=ro,
                                     rho=spearman(p, y[te]), rmse=rmse(p, y[te]), val_rmse=val,
                                     epochs=ep,
                                     umi_w=(";".join(f"{w:.3f}" for w in cal_in["w"])
                                            if use_umi else "")))
    return rows


def _run_fold_star(args):
    import torch

    torch.set_num_threads(1)
    root, ds_seed, folds, fold, kwargs = args
    return run_fold(load_dataset(root, ds_seed), folds, fold, **kwargs)


def load_dataset(root, seed=DEFAULT_SEED, n_parts=300):
    """The PartGraphDataset under root; raises if the processed file is missing."""
    root = Path(root)
    path = root / "processed" / pg.dataset_filename(seed, n_parts)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python src/part_graphs.py --seed {seed} "
                                "--workers 14` first")
    return pg.PartGraphDataset(root, seed=seed)


def summarise(records, folds_k, seed, rank_weight):
    """One results table: selected and grid rows per (config, encoder), plus UMI alone.

    Per row: mean and sample SD over the outer folds of the test rho and RMSE and
    the per-fold values. A selected row picks, per fold, the (layers, readout)
    with the lowest inner-validation RMSE; `chosen` lists the picks per fold.
    """
    import pandas as pd

    df = pd.DataFrame(records)
    out = []

    def row(sub, config, encoder, layers, readout, selected, chosen=""):
        sub = sub.sort_values("fold")
        r = dict(config=config, encoder=ENCODER_LABELS.get(encoder, encoder), layers=layers,
                 readout=readout, selected=selected,
                 mean_rho=sub["rho"].mean(), sd_rho=sub["rho"].std(ddof=1),
                 mean_rmse=sub["rmse"].mean(), sd_rmse=sub["rmse"].std(ddof=1),
                 n_folds=len(sub), chosen=chosen)
        for f in range(folds_k):
            s = sub[sub["fold"] == f]
            r[f"rho_f{f}"] = float(s["rho"].iloc[0]) if len(s) else np.nan
        for f in range(folds_k):
            s = sub[sub["fold"] == f]
            r[f"rmse_f{f}"] = float(s["rmse"].iloc[0]) if len(s) else np.nan
        r.update(rank_weight=rank_weight, seed=seed)
        out.append(r)

    gnn = df[df["config"] != "UMI alone"]
    for config in CONFIGS[:2]:
        for enc in ENCODERS:
            sub = gnn[(gnn["config"] == config) & (gnn["encoder"] == enc)]
            if sub.empty:
                continue
            best = sub.loc[sub.groupby("fold")["val_rmse"].idxmin()]
            chosen = ";".join(f"{r.layers}/{r.readout}" for r in best.sort_values("fold").itertuples())
            row(best, config, enc, "selected", "selected", True, chosen)
    umi_rows = df[df["config"] == "UMI alone"]
    row(umi_rows, "UMI alone", "UMI", "", "", True,
        ";".join(umi_rows.sort_values("fold")["readout"]))
    for config in CONFIGS[:2]:
        for enc in ENCODERS:
            sub = gnn[(gnn["config"] == config) & (gnn["encoder"] == enc)]
            for (L, ro), s in sub.groupby(["layers", "readout"], sort=True):
                row(s, config, enc, int(L), ro, False)
    return pd.DataFrame(out)


def cross_validate(dataset, k=5, seed=DEFAULT_SEED, encoders=ENCODERS, layers=(2, 3, 4),
                   readouts=READOUTS, n_random=2000, train_kw=None, workers=1, root=None,
                   ds_seed=None, umi_scope="train", configs=CONFIGS, fold_ids=None):
    """Outer family-wise k-fold CV. Returns (records, folds).

    With workers > 1 the folds run in parallel processes, each loading the
    dataset from `root` (seed `ds_seed`). fold_ids restricts the run to some
    outer folds; umi_scope and configs are passed to run_fold.
    """
    fam = np.array([int(dataset[i].family_id) for i in range(len(dataset))])
    ft = np.array([int(dataset[i].feature_type) for i in range(len(dataset))])
    folds = family_folds(fam, ft, k, seed)
    kwargs = dict(encoders=tuple(encoders), layers=tuple(layers), readouts=tuple(readouts),
                  seed=seed, n_random=n_random, train_kw=train_kw, umi_scope=umi_scope,
                  configs=tuple(configs))
    fold_ids = list(range(k)) if fold_ids is None else list(fold_ids)
    if workers > 1 and root is not None:
        jobs = [(root, ds_seed, folds, f, kwargs) for f in fold_ids]
        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            parts = list(ex.map(_run_fold_star, jobs))
    else:
        parts = [run_fold(dataset, folds, f, **kwargs) for f in fold_ids]
    return [r for p in parts for r in p], folds


# ------------------------------------------------------------ plotting

COLORS = {"GNN without UMI": "#257de0", "GNN with UMI": "#f47230", "UMI alone": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def plot_results(table, path, k):
    """Two panels (test rho, test RMSE): selected GNN per encoder without / with UMI,
    and UMI alone; bars are means over the outer folds, whiskers the fold SD."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = table[table["selected"].astype(bool)]
    encs = [ENCODER_LABELS[e] for e in ENCODERS if ENCODER_LABELS[e] in set(sel["encoder"])]
    groups = encs + ["UMI alone"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (m, s, lab) in zip(axes, [("mean_rho", "sd_rho", "Spearman ρ on test folds (higher is better)"),
                                       ("mean_rmse", "sd_rmse", "RMSE of s on test folds (lower is better)")]):
        width = 0.36
        for gi, grp in enumerate(groups):
            if grp == "UMI alone":
                bars = [("UMI alone", sel[sel["config"] == "UMI alone"], 0.0)]
            else:
                bars = [(c, sel[(sel["config"] == c) & (sel["encoder"] == grp)], off)
                        for c, off in (("GNN without UMI", -width / 2 - 0.01),
                                       ("GNN with UMI", width / 2 + 0.01))]
            for config, r, off in bars:
                if r.empty:
                    continue
                v, e = float(r[m].iloc[0]), float(r[s].iloc[0])
                ax.bar(gi + off, v, width, color=COLORS[config], yerr=e,
                       error_kw=dict(ecolor=TEXT2, elinewidth=1, capsize=3),
                       label=config if gi in (0, len(groups) - 1) else None)
                ax.annotate(f"{v:.2f}", (gi + off, v + e), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=8,
                            color=TEXT)
        ax.set_xticks(range(len(groups)), groups, color=TEXT)
        ax.set_title(lab, fontsize=10, color=TEXT)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bbbbbb")
        ax.tick_params(colors=TEXT2, labelsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(c) for c in CONFIGS if c in labels]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
               ncol=3, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle(f"Graph-level regression of the outcome score s: {k}-fold design-family-wise CV, "
                 "UMI calibrated inside the training folds\nGNN bars: layers and readout chosen "
                 "on an inner validation split; whiskers: SD over folds",
                 fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="CV / training seed")
    ap.add_argument("--data-seed", type=int, default=DEFAULT_SEED, help="dataset generator seed")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=ENCODERS)
    ap.add_argument("--layers", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--readouts", nargs="+", default=list(READOUTS), choices=READOUTS)
    ap.add_argument("--rank-weight", type=float, default=0.0, help="weight of L_rank, eq. 5.7")
    ap.add_argument("--epochs", type=int, default=TRAIN_DEFAULTS["epochs"])
    ap.add_argument("--patience", type=int, default=TRAIN_DEFAULTS["patience"])
    ap.add_argument("--hidden", type=int, default=TRAIN_DEFAULTS["hidden"])
    ap.add_argument("--n-random", type=int, default=2000, help="Dirichlet UMI candidates")
    ap.add_argument("--workers", type=int, default=5, help="parallel outer folds")
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    args = ap.parse_args(argv)

    root = args.outdir / "data" / "part_graphs"
    ds = load_dataset(root, args.data_seed)
    train_kw = dict(epochs=args.epochs, patience=args.patience, hidden=args.hidden,
                    rank_weight=args.rank_weight)
    t0 = time.time()
    records, folds = cross_validate(ds, args.folds, args.seed, args.encoders, args.layers,
                                    args.readouts, args.n_random, train_kw, args.workers,
                                    root, args.data_seed)
    print(f"trained in {time.time() - t0:.0f} s")
    fam = np.array([int(ds[i].family_id) for i in range(len(ds))])
    for f in range(args.folds):
        print(f"fold {f}: test families {sorted(set(fam[folds == f].tolist()))}")

    table = summarise(records, args.folds, args.seed, args.rank_weight)
    for key, val in dict(data_seed=args.data_seed, epochs=args.epochs, patience=args.patience,
                         hidden=args.hidden, n_parts=len(ds)).items():
        table[key] = val
    tab_path = args.outdir / "tables" / "train_gnn_results.csv"
    tab_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(tab_path, index=False)
    fig_path = args.outdir / "fig" / "train_gnn_results.png"
    plot_results(table, fig_path, args.folds)
    import pandas as pd
    with pd.option_context("display.width", 140, "display.precision", 3):
        print(table[table["selected"]][["config", "encoder", "mean_rho", "sd_rho", "mean_rmse",
                                        "sd_rmse", "chosen"]].to_string(index=False))
    print(f"wrote {tab_path}, {fig_path}")
    return table


if __name__ == "__main__":
    main()
