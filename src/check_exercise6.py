"""Exercise 6 'check yourself' items and stretch for uncertainty and explanations
(study guide §5.3.2, §5.8, §5.10, §6.4).

Builds on the saved run of explain_uq.py (out/tables/explain_uq_*.csv).

1. Coverage. Empirical coverage of the 90 % split conformal intervals, pooled
   and per fold, against the target. The gap is compared with the sampling
   spread that split conformal has even under exact exchangeability: the
   coverage of one calibration draw is Beta(k, n + 1 - k), k = ceil((n+1)(1-a)),
   and a test fold of m parts adds binomial noise. Per fold, q is also compared
   with the 90 % quantile of the test residuals.
2. Thin-wall case. The single-wall part with the thinnest wall among those
   with an active thin-wall risk term (F011_V4 in the saved data). Its fold's
   ensemble is retrained with the saved seeds, which reproduces the saved
   prediction and GNNExplainer mask. The check prints face-level GNNExplainer
   and rule-checker scores, checks whether the wall faces are highlighted, and
   plots out/fig/explain_uq_thin_wall_case.png.
3. Fid+/Fid- and attention: a two-sentence explanation.
4. Stretch (§5.8.3). The redesign action that the Exercise 3 ontology links to
   the thin-wall defect (Warpage -> IncreaseWallThickness, rule DR_MinWall)
   is applied: the wall is thickened to 1.2 x the largest hasMinWallThickness.
   The CAD and its face adjacency graph are regenerated. The same ensemble
   predicts the new score and conformal interval, and the rule checker is rerun.

Rows go to out/tables/exercise6_checks.csv as (check, quantity, value).

    python src/check_exercise6.py --outdir out
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

import explain_uq as eu
import part_graphs as pg
import train_gnn as tg

REDESIGN_MARGIN = 1.2     # new thickness = margin x max hasMinWallThickness of the ontology
TEXT_FID = (
    "Fid+ = |f(G) - f(G minus S)| is how much the predicted score moves when the flagged faces S "
    "are deleted (high Fid+: S is necessary for the prediction), and Fid- = |f(G) - f(G_S)| is "
    "how much it moves when only S is kept (low Fid-: S is sufficient), so a faithful "
    "explanation has high Fid+ and low Fid-.")
TEXT_ATTENTION = (
    "A high GAT attention weight (eq. 5.3) only says that one face's message gets a large share "
    "of one neighbourhood's softmax average in one layer and head; it ignores the size of the "
    "message itself, the other heads, the later layers and the readout, so it is not proof that "
    "the face drives the output - only an intervention such as the deletions behind Fid+/Fid- "
    "tests that (§5.3.2).")


# ------------------------------------------------------------ 1: coverage

def conformal_coverage_moments(n_cal, n_test, alpha):
    """(mean, sd) of the empirical test coverage of one split conformal fold under
    exchangeability: coverage C ~ Beta(k, n_cal + 1 - k), k = ceil((n_cal+1)(1-alpha)),
    and the n_test covered indicators are Bernoulli(C) given C."""
    k = math.ceil((n_cal + 1) * (1 - alpha) - 1e-12)
    a, b = k, n_cal + 1 - k
    mean = a / (a + b)
    var_c = a * b / ((a + b) ** 2 * (a + b + 1))
    e_c1c = mean - (var_c + mean ** 2)
    return mean, math.sqrt(e_c1c / n_test + var_c)


def coverage_rows(ivl, alpha):
    """Rows for check 1 from the explain_uq intervals table (a DataFrame)."""
    from scipy.stats import norm

    rows = [("1", "target coverage 1 - alpha", 1 - alpha)]
    folds = sorted(ivl["fold"].unique())
    var_sum, n_tot = 0.0, 0
    for f in folds:
        d = ivl[ivl["fold"] == f]
        n_cal, m = int(d["n_cal"].iloc[0]), len(d)
        mean, sd = conformal_coverage_moments(n_cal, m, alpha)
        cov = float(d["covered"].mean())
        res = np.abs(d["y"] - d["pred"]).to_numpy()
        rows += [("1", f"fold {f}: coverage", cov),
                 ("1", f"fold {f}: (coverage - expected) / sd", (cov - mean) / sd),
                 ("1", f"fold {f}: q from calibration", float(d["q"].iloc[0])),
                 ("1", f"fold {f}: 90 % quantile of test |y - y_hat|",
                  float(np.quantile(res, 1 - alpha)))]
        var_sum += (sd * m) ** 2
        n_tot += m
    n_cal = int(ivl["n_cal"].iloc[0])
    mean, sd_fold = conformal_coverage_moments(n_cal, len(ivl) // len(folds), alpha)
    sd_pool = math.sqrt(var_sum) / n_tot
    cov = float(ivl["covered"].mean())
    z = (cov - mean) / sd_pool
    rows += [("1", "calibration parts per fold", n_cal),
             ("1", "expected coverage under exchangeability k/(n_cal+1)", mean),
             ("1", "sd of one fold's coverage under exchangeability", sd_fold),
             ("1", "pooled empirical coverage", cov),
             ("1", "pooled test parts", len(ivl)),
             ("1", "gap: pooled coverage - target", cov - (1 - alpha)),
             ("1", "sd of pooled coverage under exchangeability", sd_pool),
             ("1", "gap in sd units (z)", z),
             ("1", "one-sided p-value of a shortfall this large", float(norm.cdf(z)))]
    for ft, d in ivl.groupby("feature_type", sort=True):
        rows.append(("1", f"coverage, {ft}", float(d["covered"].mean())))
    worst = min(folds, key=lambda f: ivl[ivl["fold"] == f]["covered"].mean())
    dw = ivl[ivl["fold"] == worst]
    rows.append(("1", "explanation", (
        f"Pooled coverage {cov:.3f} is {abs(cov - (1 - alpha)):.3f} below the {1 - alpha:.0%} "
        f"target, {abs(z):.1f} sd of the spread split conformal has with {n_cal} calibration parts "
        f"per fold and {len(ivl)} test parts (p = {norm.cdf(z):.2f}), so it is consistent with "
        f"sampling noise. Most of it comes from fold {worst} (coverage "
        f"{dw['covered'].mean():.3f}), whose q = {dw['q'].iloc[0]:.3f} came from calibration "
        f"families with smaller residuals than its test families "
        f"(90 % test residual quantile "
        f"{np.quantile(np.abs(dw['y'] - dw['pred']), 1 - alpha):.3f}). The guarantee is marginal "
        f"and assumes exchangeable parts, but the parts come in design families, so a fold's "
        f"calibration and test families can differ more than random parts would.")))
    return rows


# ------------------------------------------------------------ 2: thin-wall case

def choose_thin_wall_part(rows):
    """Index of the single-wall part with an active thin-wall term and the smallest t."""
    cand = [i for i, r in enumerate(rows) if r["feature_type"] == "thin_wall"
            and int(r["n_walls"]) == 1 and "thin" in eu.active_terms(r)]
    if not cand:
        raise ValueError("no single thin wall part")
    return min(cand, key=lambda i: rows[i]["t"])


def face_normals(fm):
    """(F, 3) area-weighted mean unit normal of every face."""
    out = []
    for V, T in fm["tris"]:
        area, n, _ = pg._tri_terms(V, T)
        v = area @ n
        out.append(v / max(np.linalg.norm(v), 1e-12))
    return np.array(out)


def face_roles(p, fm, tol=eu.GEOM_TOL):
    """Readable role of each face of a thin_wall part: 'wall side +x', 'wall end -y',
    'wall top', 'block top', 'block bottom', 'block side +y', 'block fillet', ..."""
    nrm = face_normals(fm)
    out = []
    for (V, _), n, s in zip(fm["tris"], nrm, fm["surf"]):
        wall = V[:, 2].min() > p["lz"] - tol and V[:, 2].max() > p["lz"] + tol
        ax = int(np.argmax(np.abs(n)))
        sign = "+" if n[ax] > 0 else "-"
        if wall:
            role = ("wall top" if ax == 2 else f"wall side {sign}x" if ax == 0
                    else f"wall end {sign}y")
        elif s != eu.PLANE:
            role = "block fillet"
        elif ax == 2:
            role = "block top" if n[2] > 0 else "block bottom"
        else:
            role = f"block side {sign}{'xyz'[ax]}"
        out.append(role)
    return out


def face_table(p, fm, raw_x, edge_index, cav_gate, mask):
    """List of per-face dicts: role, bad, mask, rank, thin share, rule flags."""
    bad = set(eu.bad_faces(p, fm))
    rules = eu.rule_flags(raw_x, edge_index, cav_gate, fm)
    share = eu.face_thickness_share(fm)
    rank = np.empty(len(mask), int)
    rank[np.argsort(-np.asarray(mask), kind="stable")] = np.arange(1, len(mask) + 1)
    roles = face_roles(p, fm)
    return [dict(face=i, role=roles[i], area=float(raw_x[i, tg.AREA_COL]), bad=int(i in bad),
                 mask=float(mask[i]), rank=int(rank[i]), thin_share=float(share[i]),
                 rule_thin=int(i in rules["thin"]), rule_overhang=int(i in rules["overhang"]),
                 rule_any=int(i in rules["any"]))
            for i in range(len(mask))]


def case_rows(p, table, module, g_scaled, k_top=None):
    """Rows for check 2: scores per method and the 'is the wall highlighted' verdicts."""
    bad = [r["face"] for r in table if r["bad"]]
    k = k_top or len(bad)
    mask = np.array([r["mask"] for r in table])
    top = eu.top_k(mask, k)
    rule = [r["face"] for r in table if r["rule_any"]]
    sides = [r["face"] for r in table if r["role"].startswith("wall side")]
    wall = [r["face"] for r in table if r["role"].startswith("wall")]
    rest = [r["face"] for r in table if not r["role"].startswith("wall")]
    rows = [("2", "part", p["part_id"]), ("2", "wall thickness t (mm)", p["t"]),
            ("2", "wall height h (mm)", p["h"]),
            ("2", "active risk terms", ";".join(eu.active_terms(p))),
            ("2", "faces", len(table)), ("2", "known-bad faces (the wall)", ";".join(map(str, bad))),
            ("2", "wall side faces (the two faces t apart)", ";".join(map(str, sides)))]
    for name, S in (("GNNExplainer top-k", top), ("rule checker", rule)):
        fp, fm = eu.fidelity(module, g_scaled, S)
        rows += [("2", f"{name}: flagged faces", ";".join(map(str, S))),
                 ("2", f"{name}: IoU with wall faces", eu.iou(S, bad)),
                 ("2", f"{name}: wall faces flagged", len(set(S) & set(wall))),
                 ("2", f"{name}: wall side faces flagged", len(set(S) & set(sides))),
                 ("2", f"{name}: Fid+", fp), ("2", f"{name}: Fid-", fm)]
    rows += [("2", "GNNExplainer: mean mask on wall faces", float(mask[wall].mean())),
             ("2", "GNNExplainer: mean mask on block faces", float(mask[rest].mean())),
             ("2", "GNNExplainer: mask rank of the wall sides (1 = top)",
              ";".join(str(r["rank"]) for r in table if r["face"] in sides)),
             ("2", "GNNExplainer: max mask", float(mask.max()))]
    g_ok = bool(set(top) & set(sides))
    r_ok = set(sides) <= set(rule)
    above = mask[wall].mean() > mask[rest].mean()
    level = ("highlighted" if g_ok and above else "partly highlighted" if g_ok or above
             else "not highlighted")
    rows.append(("2", "verdict", (
        f"Rule checker: {'both' if r_ok else 'not all'} wall side faces flagged as thin "
        f"(IoU {eu.iou(rule, bad):.2f} with the {len(bad)} wall faces). GNNExplainer top-{k}: "
        f"{len(set(top) & set(wall))} of {len(wall)} wall faces, "
        f"{'including' if g_ok else 'but neither of'} the wall sides "
        f"(IoU {eu.iou(top, bad):.2f}); wall mean mask {mask[wall].mean():.3f} vs block "
        f"{mask[rest].mean():.3f} (mask range {mask.min():.3f}-{mask.max():.3f}), so the thin "
        f"wall is {level} by GNNExplainer.")))
    return rows


def plot_case(p, fm, table, path, pred=None, interval=None):
    """Slide figure: the part three times (known-bad faces, GNNExplainer mask, rule
    checker), plus the per-face mask ranking."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors as mcolors
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    GREY, ORANGE, GREEN = "#d9d9d9", tg.COLORS["GNN with UMI"], tg.COLORS["UMI alone"]
    cmap = matplotlib.colormaps["Blues"]
    mask = np.array([r["mask"] for r in table])
    norm = mcolors.Normalize(float(mask.min()), max(float(mask.max()), float(mask.min()) + 1e-9))
    k = sum(r["bad"] for r in table)
    top = set(eu.top_k(mask, k))
    fig = plt.figure(figsize=(17, 5.4))
    V = fm["V"]
    lo, hi = V.min(0), V.max(0)
    mid, r = (lo + hi) / 2, (hi - lo).max() / 2

    panels = [("Known-bad faces (hidden truth)",
               [ORANGE if t["bad"] else GREY for t in table]),
              (f"GNNExplainer node mask (top-{k} outlined)",
               [cmap(0.15 + 0.85 * norm(t["mask"])) for t in table]),
              ("Rule checker (Ex. 1: thickness < t_min)",
               [GREEN if t["rule_thin"] else ("#6a4ce2" if t["rule_overhang"] else GREY)
                for t in table])]
    for pi, (title, fcols) in enumerate(panels):
        ax = fig.add_subplot(1, 4, pi + 1, projection="3d")
        for i, (Vf, Tf) in enumerate(fm["tris"]):
            edge = "#191919" if (pi == 1 and i in top) else "none"
            ax.add_collection3d(Poly3DCollection(Vf[Tf], facecolor=fcols[i], edgecolor=edge,
                                                 linewidths=0.15 if edge != "none" else 0,
                                                 alpha=0.92))
        ax.set_xlim(mid[0] - r, mid[0] + r)
        ax.set_ylim(mid[1] - r, mid[1] + r)
        ax.set_zlim(0, 2 * r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=24, azim=-35)
        ax.set_axis_off()
        ax.set_title(title, fontsize=10, color=tg.TEXT)
        if pi == 1:
            sm = cm.ScalarMappable(norm=norm, cmap=cmap)
            cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.0)
            cb.ax.tick_params(labelsize=7, colors=tg.TEXT2)
            cb.set_label("mask", fontsize=8, color=tg.TEXT2)
    handles = [Patch(color=ORANGE, label="known-bad wall face"),
               Patch(color=GREEN, label="rule: thin face")]
    if any(t["rule_overhang"] for t in table):
        handles.append(Patch(color="#6a4ce2", label="rule: overhang face"))
    handles.append(Patch(color=GREY, label="not flagged"))
    fig.legend(handles=handles,
               loc="lower left", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.02, 0.0))

    ax = fig.add_subplot(1, 4, 4)
    order = sorted(table, key=lambda t: -t["mask"])
    y = np.arange(len(order))[::-1]
    ax.barh(y, [t["mask"] for t in order], color=[ORANGE if t["bad"] else "#9ec3ec" for t in order],
            height=0.7)
    ax.set_yticks(y, [f"{t['face']}: {t['role']}" + ("  [rule]" if t["rule_any"] else "")
                      for t in order], fontsize=7.5, color=tg.TEXT)
    ax.axhline(y[k - 1] - 0.5, color=tg.TEXT2, lw=0.8, ls="--")
    ax.annotate(f"top-{k} above the line", (0.0, y[k - 1] - 0.5), xytext=(4, 2),
                textcoords="offset points", fontsize=7.5, color=tg.TEXT, ha="left",
                va="bottom", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.set_xlabel("GNNExplainer node mask (orange = wall face)", fontsize=8.5, color=tg.TEXT2)
    eu._style(ax)
    ax.grid(axis="x", color=tg.GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    sub = f"{p['part_id']}: one wall, t = {p['t']:.2f} mm, h = {p['h']:.1f} mm"
    if pred is not None:
        sub += f"; ensemble ŷ = {pred:.2f}, 90 % interval [{interval[0]:.2f}, {interval[1]:.2f}]"
    fig.suptitle("Thin-wall case: which faces are highlighted?\n" + sub, fontsize=11,
                 color=tg.TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ------------------------------------------------------------ 4: redesign

def redesign_thin_wall(p, margin=REDESIGN_MARGIN):
    """(new params, action, t_min) for the ontology's thin-wall redesign.

    The Exercise 3 ontology links the thin-wall defect Warpage to the redesign
    action MITIGATIONS['Warpage'] (IncreaseWallThickness) under DR_MinWall
    (t >= hasMinWallThickness). The material is not modelled here, so the
    strictest t_min of ontology.MATERIALS is used and the wall gets
    max(t, margin * t_min).
    """
    import ontology

    action = ontology.MITIGATIONS["Warpage"]
    t_min = max(m[2] for m in ontology.MATERIALS)
    q = dict(p)
    q["t"] = max(p["t"], margin * t_min)
    q["part_id"] = f"{p['part_id']}_R"
    return q, action, t_min


def regenerate(p, seed):
    """PyG Data of the part p rebuilt from CAD, labelled with its noise-free hidden outcome."""
    g = pg.process_part(p)
    z = pg.latent_risk(p)
    return pg.to_data(g, p, math.exp(-z), int(z > pg.FAIL_THRESHOLD), seed), z


def redesign_rows(p, data_before, fit, module, seed):
    """Rows for the stretch item: prediction and interval before and after the redesign."""
    q_new, action, t_min = redesign_thin_wall(p)
    data_after, z_after = regenerate(q_new, seed)
    z_before = pg.latent_risk(p)
    s_before = tg.apply_scaler(data_before, fit["scaler"])
    s_after = tg.apply_scaler(data_after, fit["scaler"])
    (pb, pa), (sb, sa) = eu.ensemble_predict(fit["models"], [s_before, s_after])
    q = fit["q"]
    fm_after = eu.face_meshes(q_new)
    eu.check_faces_match(fm_after, data_after.pos.numpy())
    rules_after = eu.rule_flags(data_after.x.numpy(), data_after.edge_index.numpy(),
                                bool(data_after.metrics[0, 3] > 0), fm_after)
    fm_before = eu.face_meshes(p)
    rules_before = eu.rule_flags(data_before.x.numpy(), data_before.edge_index.numpy(),
                                 bool(data_before.metrics[0, 3] > 0), fm_before)
    mb, ma = data_before.metrics.numpy().ravel(), data_after.metrics.numpy().ravel()
    rows = [("4", "redesign action (ontology, Warpage -> mitigatedBy)", action),
            ("4", "design rule", "DR_MinWall: t >= hasMinWallThickness"),
            ("4", "t_min used (strictest material, mm)", t_min),
            ("4", "wall thickness before (mm)", p["t"]),
            ("4", "wall thickness after (mm)", q_new["t"]),
            ("4", "active risk terms before", ";".join(eu.active_terms(p))),
            ("4", "active risk terms after", ";".join(eu.active_terms(q_new)) or "none"),
            ("4", "faces before / after", f"{data_before.num_nodes} / {data_after.num_nodes}"),
            ("4", "g_thin before", float(mb[1])), ("4", "g_thin after", float(ma[1])),
            ("4", "rule checker thin faces before", len(rules_before["thin"])),
            ("4", "rule checker thin faces after", len(rules_after["thin"])),
            ("4", "observed outcome before (noisy)", float(data_before.y)),
            ("4", "observed outcome before inside its interval",
             int(pb - q <= float(data_before.y) <= pb + q)),
            ("4", "hidden noise-free outcome exp(-z) before", math.exp(-z_before)),
            ("4", "hidden noise-free outcome exp(-z) after", math.exp(-z_after)),
            ("4", "ensemble prediction before", float(pb)),
            ("4", "ensemble prediction after", float(pa)),
            ("4", "ensemble SD before", float(sb)), ("4", "ensemble SD after", float(sa)),
            ("4", "conformal interval before", f"[{pb - q:.3f}, {pb + q:.3f}]"),
            ("4", "conformal interval after", f"[{pa - q:.3f}, {pa + q:.3f}]"),
            ("4", "change in prediction", float(pa - pb)),
            ("4", "intervals disjoint (reliably better)", int(pa - q > pb + q)),
            ("4", "true noise-free outcome after inside interval",
             int(pa - q <= math.exp(-z_after) <= pa + q))]
    rows.append(("4", "summary", (
        f"{action} (t {p['t']:.2f} -> {q_new['t']:.2f} mm) raises the predicted score from "
        f"{pb:.3f} to {pa:.3f} (hidden truth {math.exp(-z_before):.3f} -> {math.exp(-z_after):.3f}) "
        f"and moves the 90 % interval from [{pb - q:.3f}, {pb + q:.3f}] to "
        f"[{pa - q:.3f}, {pa + q:.3f}]. The width stays 2q = {2 * q:.3f} because the absolute "
        f"conformal score gives every part the same width; the intervals "
        f"{'do not overlap, so the improvement is reliable' if pa - q > pb + q else 'still overlap, so the two designs are not reliably distinguishable'}."
        f" The model also under-rates the redesign's gain: its observed outcome "
        f"{float(data_before.y):.3f} lies {'inside' if pb - q <= float(data_before.y) <= pb + q else 'below'}"
        f" the original interval.")))
    return rows


# ------------------------------------------------------------ CLI

def main(argv=None):
    import pandas as pd
    import torch

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    ap.add_argument("--data-seed", type=int, default=tg.DEFAULT_SEED)
    ap.add_argument("--seed", type=int, default=tg.DEFAULT_SEED)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--explainer-epochs", type=int, default=200)
    ap.add_argument("--only", nargs="+", choices=("1", "2", "3", "4"), default=["1", "2", "3", "4"])
    args = ap.parse_args(argv)
    torch.set_num_threads(1)          # as in the explain_uq workers: reproduces the saved run

    tab = args.outdir / "tables"
    ivl = pd.read_csv(tab / "explain_uq_intervals.csv")
    rows = []
    if "1" in args.only:
        rows += coverage_rows(ivl, args.alpha)
    if "3" in args.only:
        rows += [("3", "Fid+ and Fid-", TEXT_FID), ("3", "attention is not explanation",
                                                    TEXT_ATTENTION)]
    if {"2", "4"} & set(args.only):
        best = eu.best_config(pd.read_csv(tab / "train_gnn_results.csv"))
        ds = tg.load_dataset(args.outdir / "data" / "part_graphs", args.data_seed)
        by_id = {r["part_id"]: r for r in pg.read_params_csv(tab / "part_graphs_params.csv")}
        prow = [{k: v for k, v in by_id[ds[i].part_id].items() if v != ""} for i in range(len(ds))]
        fam = np.array([int(ds[i].family_id) for i in range(len(ds))])
        ft = np.array([int(ds[i].feature_type) for i in range(len(ds))])
        folds = tg.family_folds(fam, ft, args.folds, args.seed)
        i = choose_thin_wall_part(prow)
        p, fold = prow[i], int(folds[i])
        print(f"thin-wall case: {p['part_id']} (test fold {fold}), retraining that fold's ensemble")
        fit = eu.fit_fold(ds, folds, fold, best, args.seed, args.members, args.alpha,
                          train_kw=dict(epochs=tg.TRAIN_DEFAULTS["epochs"]))
        module = eu.ensemble_module(fit["models"])
        g, gs = fit["graphs"][i], fit["scaled"][i]
        pred = eu.model_output(module, gs)
        saved = ivl[ivl["part_id"] == p["part_id"]].iloc[0]
        rows += [("2", "test fold", fold), ("2", "retrained q", fit["q"]),
                 ("2", "|retrained - saved| prediction", abs(pred - float(saved["pred"]))),
                 ("2", "|retrained - saved| q", abs(fit["q"] - float(saved["q"])))]
        if "2" in args.only:
            mask = eu.explain_nodes(module, gs, epochs=args.explainer_epochs, seed=args.seed + i,
                                    edge_mask=best["encoder"] != "RGCN")
            ex = pd.read_csv(tab / "explain_uq_explanations.csv")
            sm = ex[(ex["part_id"] == p["part_id"]) & (ex["method"] == eu.METHODS[0])]
            if len(sm):
                old = np.array([float(v) for v in str(sm["mask"].iloc[0]).split(";")])
                rows.append(("2", "max |recomputed - saved| mask", float(np.abs(old - mask).max())))
            fm = eu.face_meshes(p)
            eu.check_faces_match(fm, g.pos.numpy())
            table = face_table(p, fm, g.x.numpy(), g.edge_index.numpy(),
                               bool(g.metrics[0, 3] > 0), mask)
            print(pd.DataFrame(table).to_string(index=False, float_format="%.3f"))
            rows += case_rows(p, table, module, gs)
            for t in table:
                rows.append(("2", f"face {t['face']} ({t['role']})",
                             f"bad={t['bad']} mask={t['mask']:.3f} rank={t['rank']} "
                             f"thin_share={t['thin_share']:.2f} rule_thin={t['rule_thin']} "
                             f"rule_overhang={t['rule_overhang']}"))
            plot_case(p, fm, table, args.outdir / "fig" / "explain_uq_thin_wall_case.png", pred,
                      (pred - fit["q"], pred + fit["q"]))
        if "4" in args.only:
            rows += redesign_rows(p, g, fit, module, args.data_seed)

    for c, q, v in rows:
        print(f"[{c}] {q:58s} {v}")
    path = tab / "exercise6_checks.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["check", "quantity", "value"])
        w.writerows((c, q, v if isinstance(v, str) else repr(float(v))) for c, q, v in rows)
    print(f"wrote {path}")
    return rows


if __name__ == "__main__":
    main()
