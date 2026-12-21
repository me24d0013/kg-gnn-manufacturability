"""Unified Manufacturability Index on synthetic data, study guide §3.5-3.9.

Pipeline (notation of eq. 1.1 and eq. 1.2):

    synthetic alternatives a_i with K = 6 metrics and hidden outcome score s_i
    -> min-max normalisation phi_k (benefit / cost), §3.5
    -> weights w: CRITIC (§3.6.2), AHP (§3.6.1), or calibrated (§3.6.3)
    -> aggregation H: weighted sum H_A or weighted geometric mean H_G, §3.7
    -> calibration (w*, H*) = argmax rho_S(UMI, s), eq. 1.2, inside k-fold CV
    -> Sobol first- and total-order indices of the final UMI, eq. 3.16

Leakage rule (§5.5): the min-max bounds, CRITIC weights and calibrated weights
of each fold are fitted on that fold's training rows only. The test-fold rho is
the only number that estimates how well the UMI predicts outcomes.

    python src/umi.py --n 200 --seed 20261221 --folds 5 \
        --ahp config/ahp_pairwise.csv --sobol-n 4096 --outdir out
"""
from __future__ import annotations

import argparse
import json
import warnings
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit, softmax  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

# ----------------------------------------------------------------- metrics

GEOMETRY = ("g_oh", "g_sup", "g_thin")
PROCESS = ("q_LoF", "q_KH", "q_VED")
METRICS = GEOMETRY + PROCESS
# True = benefit (larger is more manufacturable), False = cost
BENEFIT = np.array([False, False, False, True, True, True])

# Hidden-truth coefficients of the latent manufacturability eta (Def. 1.7).
# Deliberately unequal so that equal, CRITIC and AHP weights are all "wrong".
ETA_COEF = {
    "oh_convex": 2.0,     # * (1 - g_oh)^2
    "thin_exp": 1.2,      # * exp(-thin_rate * g_thin)
    "thin_rate": 5.0,
    "sup_lin": -1.0,      # * g_sup
    "defect_softmin": 2.5,  # * softmin_tau(q_LoF, q_KH)
    "softmin_tau": 0.1,
    "oh_x_lof": 1.0,      # * (1 - g_oh) * q_LoF
    "ved_lin": 0.3,       # * q_VED
    "centre": 2.5,        # s = sigmoid(eta - centre) + noise
}
NOISE_SD = 0.05
DEFAULT_SEED = 20261221


def softmin(a, b, tau):
    """Smooth minimum -tau log(exp(-a/tau) + exp(-b/tau)); -> min(a, b) as tau -> 0."""
    return -tau * np.logaddexp(-np.asarray(a) / tau, -np.asarray(b) / tau)


def latent_eta(X, coef=ETA_COEF):
    """Hidden latent manufacturability eta(a) from raw metrics X (n x 6, METRICS order)."""
    X = np.asarray(X, dtype=float)
    g_oh, g_sup, g_thin, q_lof, q_kh, q_ved = X.T
    c = coef
    return (c["oh_convex"] * (1 - g_oh) ** 2
            + c["thin_exp"] * np.exp(-c["thin_rate"] * g_thin)
            + c["sup_lin"] * g_sup
            + c["defect_softmin"] * softmin(q_lof, q_kh, c["softmin_tau"])
            + c["oh_x_lof"] * (1 - g_oh) * q_lof
            + c["ved_lin"] * q_ved)


def generate_alternatives(n=200, seed=DEFAULT_SEED, noise_sd=NOISE_SD):
    """n synthetic alternatives: six raw metrics, hidden eta and outcome score s in [0, 1].

    The generator seed is stored in the 'seed' column (CLAUDE.md rule).
    """
    rng = np.random.default_rng(seed)
    g_oh = rng.beta(2, 5, n)
    g_sup = 0.6 * g_oh + 0.4 * rng.beta(2, 6, n)
    g_thin = rng.beta(1.2, 8, n)
    q_lof = rng.uniform(-0.3, 1.0, n)
    q_kh = rng.uniform(-0.3, 1.0, n)
    q_ved = rng.uniform(-0.2, 1.0, n)
    X = np.column_stack([g_oh, g_sup, g_thin, q_lof, q_kh, q_ved])
    eta = latent_eta(X)
    s = np.clip(expit(eta - ETA_COEF["centre"]) + rng.normal(0, noise_sd, n), 0, 1)
    df = pd.DataFrame(X, columns=METRICS)
    df["eta"] = eta
    df["s"] = s
    df["seed"] = seed
    return df


# ----------------------------------------------------------- normalisation

def minmax_fit(X):
    """Column minima and maxima (lo, hi) of the training matrix X."""
    X = np.asarray(X, dtype=float)
    return X.min(axis=0), X.max(axis=0)


def minmax_apply(X, lo, hi, benefit=BENEFIT):
    """Min-max normalisation phi_k in [0, 1], 1 = most manufacturable (§3.5).

    benefit: (g - lo)/(hi - lo); cost: (hi - g)/(hi - lo). Values outside the
    fitted range (test rows) are clipped. A constant column (hi == lo) maps to 1,
    which changes neither the weighted-sum nor the weighted-geometric ranking.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    benefit = np.broadcast_to(np.asarray(benefit, bool), lo.shape)
    span = hi - lo
    const = span <= 0
    safe = np.where(const, 1.0, span)
    up = (X - lo) / safe
    phi = np.where(benefit, up, 1.0 - up)
    phi = np.where(const, 1.0, phi)
    return np.clip(phi, 0.0, 1.0)


# ------------------------------------------------------------------ weights

def critic_weights(Phi):
    """CRITIC weights w_k ∝ sigma_k * sum_l (1 - r_kl), §3.6.2.

    sigma_k is the sample standard deviation (ddof=1) of column k of the
    normalised matrix and r_kl the Pearson correlation. A constant column gets
    sigma = 0 and therefore weight 0.
    """
    Phi = np.asarray(Phi, dtype=float)
    sigma = Phi.std(axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.corrcoef(Phi, rowvar=False)
    r = np.nan_to_num(r, nan=0.0)
    info = sigma * (1.0 - r).sum(axis=1)
    if info.sum() <= 0:
        return np.full(Phi.shape[1], 1.0 / Phi.shape[1])
    return info / info.sum()


# Saaty's random consistency index RI_K for K = 1..10
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24,
                7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def _parse_cell(x):
    x = str(x).strip()
    if x == "" or x.lower() == "nan":
        return np.nan
    return float(Fraction(x))


def load_pairwise(path, criteria=METRICS, rtol=1e-3):
    """Read an AHP pairwise matrix from CSV (first column = row labels).

    Entries may be '3' or '1/3'. A blank lower triangle is filled with
    reciprocals a_ji = 1/a_ij. Raises ValueError for labels that do not match
    `criteria`, non-positive entries, a diagonal != 1, or a given lower entry
    that is not the reciprocal of the upper one.
    """
    raw = pd.read_csv(path, index_col=0, dtype=str, keep_default_na=False)
    if list(raw.index) != list(criteria) or list(raw.columns) != list(criteria):
        raise ValueError(f"rows and columns must be {list(criteria)}")
    A = np.vectorize(_parse_cell)(raw.to_numpy())
    K = len(criteria)
    for i in range(K):
        if not np.isclose(A[i, i], 1.0):
            raise ValueError(f"diagonal entry {criteria[i]} must be 1")
        for j in range(i + 1, K):
            a = A[i, j]
            if np.isnan(a) or a <= 0:
                raise ValueError(f"upper entry ({criteria[i]}, {criteria[j]}) must be > 0")
            if np.isnan(A[j, i]):
                A[j, i] = 1.0 / a
            elif not np.isclose(A[j, i] * a, 1.0, rtol=rtol):
                raise ValueError(f"({criteria[j]}, {criteria[i]}) = {A[j, i]} is not 1/{a}")
    return A


def ahp_weights(A):
    """AHP principal-eigenvector weights and consistency, eq. 3.12.

    Returns (w, lambda_max, CI, CR) with CI = (lambda_max - K)/(K - 1) and
    CR = CI/RI_K. Warns (does not abort) when CR > 0.1.
    """
    A = np.asarray(A, dtype=float)
    K = A.shape[0]
    vals, vecs = np.linalg.eig(A)
    i = np.argmax(vals.real)
    lam = float(vals[i].real)
    w = np.abs(vecs[:, i].real)
    w = w / w.sum()
    ci = (lam - K) / (K - 1) if K > 1 else 0.0
    ri = RANDOM_INDEX.get(K)
    if ri is None:
        raise ValueError(f"no random index for K = {K}")
    cr = ci / ri if ri > 0 else 0.0
    if cr > 0.1:
        warnings.warn(f"AHP consistency ratio CR = {cr:.3f} > 0.1: revise judgements")
    return w, lam, ci, cr


# -------------------------------------------------------------- aggregation

def weighted_sum(Phi, w):
    """H_A = sum_k w_k phi_k (fully compensatory), §3.7. w may be (K,) or (K, M)."""
    return np.asarray(Phi, float) @ np.asarray(w, float)


def weighted_geometric(Phi, w, eps=1e-3):
    """H_G = prod_k max(phi_k, eps)^w_k (partially compensatory), §3.7.

    The floor eps exists because min-max sends the worst training alternative
    on each criterion to exactly 0, which would make H_G = 0 for many
    alternatives and create artificial ties. With the floor, a zero criterion
    still pulls the score down to at most eps^w_k.
    """
    return np.exp(np.log(np.maximum(np.asarray(Phi, float), eps)) @ np.asarray(w, float))


AGGREGATORS = {"sum": weighted_sum, "geometric": weighted_geometric}


def umi(Phi, w, agg):
    """UMI(a) = H(phi(a); w), eq. 1.1, with agg in {'sum', 'geometric'}."""
    return AGGREGATORS[agg](Phi, w)


# -------------------------------------------------------------- calibration

def spearman(u, s):
    """Spearman rho of each column of u (n or n x M) with s, average ranks for ties."""
    u = np.asarray(u, float)
    single = u.ndim == 1
    U = u[:, None] if single else u
    ru = rankdata(U, axis=0)
    rs = rankdata(np.asarray(s, float))
    ru = ru - ru.mean(axis=0)
    rs = rs - rs.mean()
    den = np.sqrt((ru ** 2).sum(axis=0) * (rs ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.where(den > 0, (ru * rs[:, None]).sum(axis=0) / np.where(den > 0, den, 1), 0.0)
    return float(rho[0]) if single else rho


def calibrate(Phi, s, ahp_w=None, seed=0, n_random=2000, polish=True):
    """Eq. 1.2: (w*, H*) = argmax_{w in simplex, H} rho_S(UMI(a_i; w, H), s_i).

    For each aggregator, the candidates equal, CRITIC(Phi), AHP and n_random
    Dirichlet(1) draws are scored; the best is polished with Nelder-Mead on
    softmax parameters (w = softmax(theta) keeps w on the simplex). Returns a
    dict with keys w, agg, rho (training rho) and per_agg.
    """
    Phi = np.asarray(Phi, float)
    s = np.asarray(s, float)
    K = Phi.shape[1]
    rng = np.random.default_rng(seed)
    cands = [np.full(K, 1.0 / K), critic_weights(Phi)]
    if ahp_w is not None:
        cands.append(np.asarray(ahp_w, float))
    if n_random > 0:
        cands.extend(rng.dirichlet(np.ones(K), n_random))
    W = np.column_stack(cands)  # K x M

    best, per_agg = None, {}
    for agg in AGGREGATORS:
        rhos = spearman(umi(Phi, W, agg), s)
        j = int(np.argmax(rhos))
        w, rho = W[:, j], float(rhos[j])
        if polish:
            theta0 = np.log(np.maximum(w, 1e-9))
            res = minimize(lambda th: -spearman(umi(Phi, softmax(th), agg), s), theta0,
                           method="Nelder-Mead",
                           options={"maxiter": 400 * K, "xatol": 1e-4, "fatol": 1e-6})
            if -res.fun > rho:
                w, rho = softmax(res.x), float(-res.fun)
        per_agg[agg] = {"w": w, "rho": rho}
        if best is None or rho > best["rho"]:
            best = {"w": w, "agg": agg, "rho": rho}
    best["per_agg"] = per_agg
    return best


def cross_validate(df, ahp_w, k=5, seed=DEFAULT_SEED, n_random=2000):
    """Calibrate inside k-fold CV and score every method on the held-out fold.

    Per fold, the min-max bounds, CRITIC weights and calibrated (w, H) use
    training rows only. Returns (folds, scores): folds has one row per fold
    with the calibrated choice; scores has one row per (fold, method) with
    the test-fold Spearman rho against s.
    """
    X = df[list(METRICS)].to_numpy(float)
    s = df["s"].to_numpy(float)
    eta = df["eta"].to_numpy(float)
    K = X.shape[1]
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    fold_rows, score_rows = [], []
    for f, (tr, te) in enumerate(kf.split(X)):
        lo, hi = minmax_fit(X[tr])
        P_tr, P_te = minmax_apply(X[tr], lo, hi), minmax_apply(X[te], lo, hi)
        cal = calibrate(P_tr, s[tr], ahp_w, seed=seed + f, n_random=n_random)
        test_rho = spearman(umi(P_te, cal["w"], cal["agg"]), s[te])
        fold_rows.append({"fold": f, "n_train": len(tr), "n_test": len(te),
                          "agg": cal["agg"], "train_rho": cal["rho"], "test_rho": test_rho,
                          **{f"w_{m}": wk for m, wk in zip(METRICS, cal["w"])},
                          "test_idx": te})

        def add(method, rho):
            score_rows.append({"fold": f, "method": method, "test_rho": rho})

        add(f"calibrated ({cal['agg']})", test_rho)
        fixed = {"equal": np.full(K, 1 / K), "CRITIC": critic_weights(P_tr), "AHP": ahp_w}
        for name, w in fixed.items():
            for agg in AGGREGATORS:
                add(f"{name} + {agg}", spearman(umi(P_te, w, agg), s[te]))
        k_best = int(np.argmax([spearman(P_tr[:, j], s[tr]) for j in range(K)]))
        add(f"best single metric ({METRICS[k_best]})", spearman(P_te[:, k_best], s[te]))
        add("oracle eta (ceiling)", spearman(eta[te], s[te]))
    folds = pd.DataFrame(fold_rows)
    scores = pd.DataFrame(score_rows)
    # calibrated rows carry the aggregator in the name; pool them for the summary
    scores["method_group"] = scores["method"].where(
        ~scores["method"].str.startswith("calibrated"), "calibrated (w*, H*)")
    scores["method_group"] = scores["method_group"].where(
        ~scores["method_group"].str.startswith("best single"), "best single metric (train-chosen)")
    return folds, scores


def summarise(scores):
    """Mean and sample SD of test-fold rho per method group."""
    g = scores.groupby("method_group", sort=False)["test_rho"]
    out = pd.DataFrame({"mean_test_rho": g.mean(), "sd_test_rho": g.std(ddof=1),
                        "n_folds": g.size()})
    return out.sort_values("mean_test_rho", ascending=False).reset_index()


# -------------------------------------------------------------------- Sobol

def sobol_indices(w, agg, N=4096, seed=DEFAULT_SEED, names=METRICS):
    """First-order S_i and total-order ST_i of UMI(phi; w, H), eq. 3.16.

    Inputs phi_k ~ U[0, 1] independent; Saltelli/Sobol' sampling with
    N base samples, N (K + 2) model runs. Returns a DataFrame with columns
    metric, S1, S1_conf, ST, ST_conf (95 % bootstrap half-widths).
    """
    from SALib.analyze import sobol as sobol_analyze
    from SALib.sample import sobol as sobol_sample

    problem = {"num_vars": len(names), "names": list(names),
               "bounds": [[0.0, 1.0]] * len(names)}
    Xs = sobol_sample.sample(problem, N, calc_second_order=False, seed=seed)
    Y = umi(Xs, w, agg)
    res = sobol_analyze.analyze(problem, Y, calc_second_order=False, seed=seed)
    return pd.DataFrame({"metric": list(names), "S1": res["S1"], "S1_conf": res["S1_conf"],
                         "ST": res["ST"], "ST_conf": res["ST_conf"]})


def plot_sobol(tab, w, agg, path):
    """Grouped bars of S1 and ST with 95 % CI error bars."""
    x = np.arange(len(tab))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(x - 0.2, tab["S1"], 0.4, yerr=tab["S1_conf"], capsize=3, label="first order $S_i$")
    ax.bar(x + 0.2, tab["ST"], 0.4, yerr=tab["ST_conf"], capsize=3, label="total order $S_{T_i}$")
    ax.set_xticks(x, [f"{m}\nw={wk:.2f}" for m, wk in zip(tab["metric"], w)])
    ax.axvline(2.5, color="0.6", lw=0.8, ls=":")
    ax.set_ylabel("Sobol index")
    ax.set_title(f"Sobol indices of the calibrated UMI (H = {agg}), "
                 "$\\phi_k \\sim U[0,1]$")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=200, help="number of alternatives")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="generator / CV seed")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--ahp", type=Path,
                    default=Path(__file__).resolve().parent.parent / "config" / "ahp_pairwise.csv")
    ap.add_argument("--n-random", type=int, default=2000, help="Dirichlet candidates per aggregator")
    ap.add_argument("--sobol-n", type=int, default=4096, help="Sobol base sample size (power of 2)")
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    args = ap.parse_args(argv)

    fig_dir, tab_dir = args.outdir / "fig", args.outdir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # data + seed
    df = generate_alternatives(args.n, args.seed)
    df.to_csv(tab_dir / "umi_synthetic_alternatives.csv", index_label="alternative")
    meta = {"seed": args.seed, "n": args.n, "noise_sd": NOISE_SD, "eta_coef": ETA_COEF,
            "metrics": list(METRICS), "benefit": BENEFIT.tolist(),
            "generator": "umi.generate_alternatives"}
    (tab_dir / "umi_synthetic_meta.json").write_text(json.dumps(meta, indent=2))

    # AHP
    A = load_pairwise(args.ahp)
    ahp_w, lam, ci, cr = ahp_weights(A)
    ahp_tab = pd.DataFrame({"metric": METRICS, "w_AHP": ahp_w})
    ahp_tab["lambda_max"], ahp_tab["CI"], ahp_tab["CR"] = lam, ci, cr
    ahp_tab.to_csv(tab_dir / "umi_ahp_weights.csv", index=False)
    print(f"AHP: lambda_max = {lam:.4f}, CI = {ci:.4f}, CR = {cr:.4f}"
          f" ({'OK' if cr <= 0.1 else 'REVISE'}, threshold 0.1)")

    # nested calibration in k-fold CV
    folds, scores = cross_validate(df, ahp_w, args.folds, args.seed, args.n_random)
    folds.drop(columns="test_idx").to_csv(tab_dir / "umi_cv_folds.csv", index=False)
    summary = summarise(scores)
    summary.to_csv(tab_dir / "umi_cv_summary.csv", index=False)
    with pd.option_context("display.width", 120, "display.precision", 3):
        print(folds[["fold", "agg", "train_rho", "test_rho"]].to_string(index=False))
        print(summary.to_string(index=False))

    # final UMI on all rows: for Sobol only, NOT evaluated
    X = df[list(METRICS)].to_numpy(float)
    lo, hi = minmax_fit(X)
    final = calibrate(minmax_apply(X, lo, hi), df["s"].to_numpy(), ahp_w,
                      seed=args.seed, n_random=args.n_random)
    tab = sobol_indices(final["w"], final["agg"], args.sobol_n, args.seed)
    tab.insert(1, "w_final", final["w"])
    tab["agg_final"] = final["agg"]
    tab["note"] = "final UMI calibrated on all rows; not evaluated"
    tab.to_csv(tab_dir / "umi_sobol_indices.csv", index=False)
    plot_sobol(tab, final["w"], final["agg"], fig_dir / "umi_sobol_indices.png")
    print(f"final UMI (all rows, not evaluated): H = {final['agg']}, w = "
          + ", ".join(f"{m}={wk:.3f}" for m, wk in zip(METRICS, final["w"])))
    print(tab[["metric", "S1", "ST"]].round(3).to_string(index=False))

    ct = folds["test_rho"]
    print(f"mean test-fold rho = {ct.mean():.3f} +/- {ct.std(ddof=1):.3f} "
          f"({args.folds}-fold CV, seed {args.seed})")
    return folds, summary, tab


if __name__ == "__main__":
    main()
