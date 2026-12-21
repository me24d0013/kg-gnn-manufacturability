"""Exercise 2 'check yourself' items for the UMI pipeline (study guide §3.5-3.9).

1. AHP consistency ratio CR < 0.1; one CRITIC weight recomputed by hand from
   the standard deviations and the correlation matrix of the normalised data.
2. The metric ranked first by Sobol sensitivity of the calibrated UMI is the
   metric with the largest weight in the hidden ground-truth formula eta.
   "Largest weight" is checked two ways, because eta is nonlinear:
   (a) the sum of |coefficients| of the eta terms each metric enters, and
   (b) the Sobol total-order index of eta itself, on the same input space as
       the UMI analysis (phi_k ~ U[0,1], mapped back to raw metrics with the
       data's min-max bounds).
3. Training-fold vs test-fold Spearman rho of the nested calibration.

    python src/check_exercise2.py --seed 20261221 --outdir out
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import umi

# Terms of umi.latent_eta that each metric enters (coefficient names in ETA_COEF)
ETA_TERMS = {
    "g_oh": ("oh_convex", "oh_x_lof"),
    "g_sup": ("sup_lin",),
    "g_thin": ("thin_exp",),
    "q_LoF": ("defect_softmin", "oh_x_lof"),
    "q_KH": ("defect_softmin",),
    "q_VED": ("ved_lin",),
}


def critic_by_hand(Phi, k):
    """CRITIC weight of column k from plain sums, independent of umi.critic_weights.

    sigma_j = sqrt(sum (x - mean)^2 / (n - 1)); r_kl = cov_kl / (sigma_k sigma_l);
    C_j = sigma_j * sum_l (1 - r_jl); w_k = C_k / sum_j C_j.
    Returns (w_k, sigma, r_row_k, C).
    """
    Phi = np.asarray(Phi, float)
    n, K = Phi.shape
    cols = [Phi[:, j].tolist() for j in range(K)]
    mean = [sum(c) / n for c in cols]
    sigma = [(sum((x - mean[j]) ** 2 for x in cols[j]) / (n - 1)) ** 0.5 for j in range(K)]

    def r(a, b):
        cov = sum((x - mean[a]) * (y - mean[b]) for x, y in zip(cols[a], cols[b])) / (n - 1)
        return cov / (sigma[a] * sigma[b])

    R = [[r(a, b) for b in range(K)] for a in range(K)]
    C = [sigma[j] * sum(1 - R[j][l] for l in range(K)) for j in range(K)]
    return C[k] / sum(C), sigma, R[k], C


def eta_coefficient_weight(coef=umi.ETA_COEF):
    """Sum of |coefficient| of the eta terms each metric enters (ETA_TERMS)."""
    return {m: sum(abs(coef[t]) for t in terms) for m, terms in ETA_TERMS.items()}


def eta_sobol_total(lo, hi, N=4096, seed=0):
    """Sobol ST of the hidden eta with phi_k ~ U[0,1] mapped to raw metrics.

    Inverse of umi.minmax_apply: benefit g = lo + phi (hi - lo); cost
    g = hi - phi (hi - lo). Same input space as the UMI Sobol analysis.
    """
    from SALib.analyze import sobol as sobol_analyze
    from SALib.sample import sobol as sobol_sample

    problem = {"num_vars": 6, "names": list(umi.METRICS), "bounds": [[0.0, 1.0]] * 6}
    P = sobol_sample.sample(problem, N, calc_second_order=False, seed=seed)
    lo, hi = np.asarray(lo), np.asarray(hi)
    X = np.where(umi.BENEFIT, lo + P * (hi - lo), hi - P * (hi - lo))
    res = sobol_analyze.analyze(problem, umi.latent_eta(X), calc_second_order=False, seed=seed)
    return dict(zip(umi.METRICS, res["ST"]))


def run_checks(seed=umi.DEFAULT_SEED, n=200, folds=5, n_random=2000, sobol_n=4096,
               ahp_path=None):
    """Return a list of (check, quantity, value) rows."""
    ahp_path = ahp_path or Path(__file__).resolve().parent.parent / "config" / "ahp_pairwise.csv"
    rows = []
    df = umi.generate_alternatives(n, seed)
    X = df[list(umi.METRICS)].to_numpy(float)
    lo, hi = umi.minmax_fit(X)
    Phi = umi.minmax_apply(X, lo, hi)

    # ---- 1: AHP CR and one CRITIC weight by hand
    ahp_w, lam, ci, cr = umi.ahp_weights(umi.load_pairwise(ahp_path))
    rows += [("1", "AHP lambda_max", lam), ("1", "AHP CI", ci), ("1", "AHP CR", cr),
             ("1", "AHP CR < 0.1", int(cr < 0.1))]
    k = 0  # g_oh
    w_hand, sigma, r_row, C = critic_by_hand(Phi, k)
    w_code = umi.critic_weights(Phi)
    rows.append(("1", f"CRITIC sigma_{umi.METRICS[k]} (all rows, ddof=1)", sigma[k]))
    for l, m in enumerate(umi.METRICS):
        rows.append(("1", f"CRITIC r({umi.METRICS[k]},{m})", r_row[l]))
    rows += [("1", f"CRITIC sum_l (1 - r_{umi.METRICS[k]},l)", sum(1 - x for x in r_row)),
             ("1", f"CRITIC C_{umi.METRICS[k]} = sigma * sum", C[k]),
             ("1", "CRITIC sum_j C_j", sum(C)),
             ("1", f"CRITIC w_{umi.METRICS[k]} by hand", w_hand),
             ("1", f"CRITIC w_{umi.METRICS[k]} umi.critic_weights", w_code[k]),
             ("1", "|hand - code|", abs(w_hand - w_code[k]))]

    # ---- 2: Sobol top metric vs ground-truth weight
    final = umi.calibrate(Phi, df["s"].to_numpy(), ahp_w, seed=seed, n_random=n_random)
    sob = umi.sobol_indices(final["w"], final["agg"], sobol_n, seed)
    coefw = eta_coefficient_weight()
    eta_st = eta_sobol_total(lo, hi, sobol_n, seed)
    for m, st in zip(sob["metric"], sob["ST"]):
        rows.append(("2", f"UMI Sobol ST {m}", st))
    for m in umi.METRICS:
        rows.append(("2", f"eta sum|coef| {m}", coefw[m]))
    for m in umi.METRICS:
        rows.append(("2", f"eta Sobol ST {m}", eta_st[m]))
    top_umi = sob.loc[sob["ST"].idxmax(), "metric"]
    top_coef = max(coefw, key=coefw.get)
    top_eta = max(eta_st, key=eta_st.get)
    rows += [("2", f"top by UMI Sobol: {top_umi}", umi.METRICS.index(top_umi)),
             ("2", f"top by eta sum|coef|: {top_coef}", umi.METRICS.index(top_coef)),
             ("2", f"top by eta Sobol ST: {top_eta}", umi.METRICS.index(top_eta)),
             ("2", "UMI top == eta top (both criteria)",
              int(top_umi == top_coef == top_eta))]

    # ---- 3: train vs test rho per fold
    fold_tab, _ = umi.cross_validate(df, ahp_w, folds, seed, n_random)
    for _, r in fold_tab.iterrows():
        rows.append(("3", f"fold {r['fold']} train rho ({r['agg']})", r["train_rho"]))
        rows.append(("3", f"fold {r['fold']} test rho", r["test_rho"]))
    rows += [("3", "mean train rho", fold_tab["train_rho"].mean()),
             ("3", "mean test rho", fold_tab["test_rho"].mean()),
             ("3", "sd test rho", fold_tab["test_rho"].std(ddof=1)),
             ("3", "mean train - test", (fold_tab["train_rho"] - fold_tab["test_rho"]).mean())]
    return [(c, name, float(v)) for c, name, v in rows]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=umi.DEFAULT_SEED)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-random", type=int, default=2000)
    ap.add_argument("--sobol-n", type=int, default=4096)
    ap.add_argument("--ahp", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    args = ap.parse_args(argv)

    rows = run_checks(args.seed, args.n, args.folds, args.n_random, args.sobol_n, args.ahp)
    for check, name, value in rows:
        print(f"[{check}] {name:44s} {value:.6g}")

    tab_dir = args.outdir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    path = tab_dir / "exercise2_checks.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check", "quantity", "value"])
        w.writerows((c, n, repr(v)) for c, n, v in rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
