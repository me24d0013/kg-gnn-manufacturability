"""Tests for src/umi.py (study guide §3.5-3.9) against hand-worked values."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

import umi

AHP_CSV = Path(__file__).resolve().parent.parent / "config" / "ahp_pairwise.csv"


# ---------------------------------------------------------------- generator

def test_generator_reproducible_and_seeded():
    a = umi.generate_alternatives(50, seed=7)
    b = umi.generate_alternatives(50, seed=7)
    c = umi.generate_alternatives(50, seed=8)
    assert a.equals(b)
    assert not np.allclose(a["s"], c["s"])
    assert (a["seed"] == 7).all()
    assert list(a.columns) == [*umi.METRICS, "eta", "s", "seed"]


def test_generator_ranges():
    df = umi.generate_alternatives(500, seed=1)
    assert len(df) == 500
    for m in ("g_oh", "g_sup", "g_thin"):
        assert df[m].between(0, 1).all()
    assert df["q_LoF"].between(-0.3, 1).all() and df["q_KH"].between(-0.3, 1).all()
    assert df["q_VED"].between(-0.2, 1).all()
    assert df["s"].between(0, 1).all()
    # g_sup is built from g_oh, so they correlate
    assert np.corrcoef(df["g_oh"], df["g_sup"])[0, 1] > 0.5


def test_softmin_limits():
    assert umi.softmin(0.2, 0.2, 0.1) == pytest.approx(0.2 - 0.1 * np.log(2))
    assert umi.softmin(0.0, 1.0, 1e-3) == pytest.approx(0.0, abs=1e-6)


def test_latent_eta_hand_value():
    # g_oh=0, g_sup=0, g_thin=0, q_LoF=q_KH=1, q_VED=1
    x = np.array([[0, 0, 0, 1, 1, 1]], float)
    c = umi.ETA_COEF
    expected = (c["oh_convex"] + c["thin_exp"]
                + c["defect_softmin"] * (1 - c["softmin_tau"] * np.log(2))
                + c["oh_x_lof"] + c["ved_lin"])
    assert umi.latent_eta(x)[0] == pytest.approx(expected)


def test_latent_eta_directions():
    # worsening any cost metric or any benefit margin lowers eta
    base = np.array([0.3, 0.3, 0.1, 0.5, 0.5, 0.5])
    e0 = umi.latent_eta(base[None])[0]
    for k in range(6):
        x = base.copy()
        x[k] += -0.1 if umi.BENEFIT[k] else 0.1
        assert umi.latent_eta(x[None])[0] < e0


# ------------------------------------------------------------ normalisation

def test_minmax_benefit_and_cost():
    X = np.array([[0.0, 10.0], [0.5, 20.0], [1.0, 30.0]])
    lo, hi = umi.minmax_fit(X)
    assert lo.tolist() == [0.0, 10.0] and hi.tolist() == [1.0, 30.0]
    phi = umi.minmax_apply(X, lo, hi, benefit=[True, False])
    assert phi[:, 0].tolist() == [0.0, 0.5, 1.0]
    assert phi[:, 1].tolist() == [1.0, 0.5, 0.0]


def test_minmax_clips_out_of_range_test_rows():
    phi = umi.minmax_apply([[-1.0, 40.0], [2.0, 0.0]], [0.0, 10.0], [1.0, 30.0],
                           benefit=[True, False])
    assert phi.tolist() == [[0.0, 0.0], [1.0, 1.0]]


def test_minmax_constant_column_is_one():
    X = np.array([[0.2, 1.0], [0.2, 2.0]])
    lo, hi = umi.minmax_fit(X)
    phi = umi.minmax_apply(X, lo, hi, benefit=[False, True])
    assert phi[:, 0].tolist() == [1.0, 1.0]


# ------------------------------------------------------------------ CRITIC

def test_critic_hand_worked():
    # 4 alternatives x 3 criteria
    P = np.array([[0.0, 0.0, 1.0],
                  [1.0, 1.0, 0.0],
                  [0.5, 1.0, 1.0],
                  [0.5, 0.0, 0.0]])
    # sigma (ddof=1): c1 = sqrt(1/6), c2 = c3 = sqrt(1/3)
    # r12 = 1/sqrt2, r13 = -1/sqrt2, r23 = 0
    s1, s2 = np.sqrt(1 / 6), np.sqrt(1 / 3)
    r = 1 / np.sqrt(2)
    info = np.array([s1 * ((1 - r) + (1 + r)),
                     s2 * ((1 - r) + 1),
                     s2 * ((1 + r) + 1)])
    w = umi.critic_weights(P)
    assert w == pytest.approx(info / info.sum())
    assert w.sum() == pytest.approx(1.0)


def test_critic_constant_column_gets_zero():
    P = np.array([[0.1, 0.5], [0.9, 0.5], [0.4, 0.5]])
    assert umi.critic_weights(P)[1] == 0.0


# --------------------------------------------------------------------- AHP

def test_ahp_consistent_matrix_recovers_weights():
    w = np.array([0.4, 0.3, 0.2, 0.1])
    A = w[:, None] / w[None, :]
    w_hat, lam, ci, cr = umi.ahp_weights(A)
    assert w_hat == pytest.approx(w)
    assert lam == pytest.approx(4.0)
    assert ci == pytest.approx(0.0, abs=1e-12) and cr == pytest.approx(0.0, abs=1e-12)


def test_ahp_textbook_3x3():
    # Saaty-type example: lambda_max = 3.0385, CI = 0.0193, CR = 0.033 (RI_3 = 0.58)
    A = np.array([[1, 3, 5], [1 / 3, 1, 3], [1 / 5, 1 / 3, 1]])
    w, lam, ci, cr = umi.ahp_weights(A)
    assert lam == pytest.approx(3.0385, abs=1e-4)
    assert ci == pytest.approx(0.0193, abs=1e-4)
    assert cr == pytest.approx(0.0332, abs=1e-4)
    assert w == pytest.approx([0.637, 0.258, 0.105], abs=1e-3)


def test_ahp_inconsistent_warns():
    A = np.array([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]])
    with pytest.warns(UserWarning, match="CR"):
        _, _, _, cr = umi.ahp_weights(A)
    assert cr > 0.1


def test_random_index_k6():
    assert umi.RANDOM_INDEX[6] == 1.24


def test_default_csv_is_consistent():
    A = umi.load_pairwise(AHP_CSV)
    assert A.shape == (6, 6)
    assert np.allclose(A * A.T, 1.0)
    w, _, _, cr = umi.ahp_weights(A)
    assert cr < 0.1
    assert w.sum() == pytest.approx(1.0)


def _write(tmp_path, rows):
    p = tmp_path / "A.csv"
    p.write_text("criterion,a,b,c\n" + "\n".join(rows) + "\n")
    return p


def test_load_pairwise_fractions_and_fill(tmp_path):
    p = _write(tmp_path, ["a,1,3,1/5", "b,,1,2", "c,,,1"])
    A = umi.load_pairwise(p, criteria=("a", "b", "c"))
    assert A[0, 2] == pytest.approx(0.2)
    assert A[2, 0] == pytest.approx(5.0)
    assert A[1, 0] == pytest.approx(1 / 3)


def test_load_pairwise_rejects_non_reciprocal(tmp_path):
    p = _write(tmp_path, ["a,1,3,1", "b,3,1,1", "c,1,1,1"])
    with pytest.raises(ValueError, match="not 1/"):
        umi.load_pairwise(p, criteria=("a", "b", "c"))


def test_load_pairwise_rejects_bad_diagonal_and_labels(tmp_path):
    p = _write(tmp_path, ["a,2,3,1", "b,,1,1", "c,,,1"])
    with pytest.raises(ValueError, match="diagonal"):
        umi.load_pairwise(p, criteria=("a", "b", "c"))
    with pytest.raises(ValueError, match="rows and columns"):
        umi.load_pairwise(p, criteria=("x", "b", "c"))


# -------------------------------------------------------------- aggregation

def test_aggregators_hand_values():
    phi = np.array([[0.25, 1.0]])
    w = np.array([0.5, 0.5])
    assert umi.weighted_sum(phi, w)[0] == pytest.approx(0.625)
    assert umi.weighted_geometric(phi, w)[0] == pytest.approx(0.5)


def test_geometric_zero_hits_floor():
    phi = np.array([[0.0, 1.0]])
    w = np.array([0.3, 0.7])
    assert umi.weighted_geometric(phi, w, eps=1e-3)[0] == pytest.approx(1e-3 ** 0.3)


def test_aggregators_monotone():
    # Proposition 3.1: non-decreasing in each phi_k for w > 0
    rng = np.random.default_rng(0)
    w = rng.dirichlet(np.ones(6))
    phi = rng.uniform(0.05, 0.9, (20, 6))
    for agg in umi.AGGREGATORS:
        base = umi.umi(phi, w, agg)
        for k in range(6):
            up = phi.copy()
            up[:, k] += 0.05
            assert np.all(umi.umi(up, w, agg) > base)


def test_aggregators_accept_weight_matrix():
    phi = np.random.default_rng(1).uniform(size=(5, 3))
    W = np.array([[0.2, 0.5], [0.3, 0.25], [0.5, 0.25]])
    for agg in umi.AGGREGATORS:
        out = umi.umi(phi, W, agg)
        assert out.shape == (5, 2)
        assert out[:, 1] == pytest.approx(umi.umi(phi, W[:, 1], agg))


# -------------------------------------------------------------- calibration

def test_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(2)
    u = rng.integers(0, 5, 40).astype(float)
    s = rng.normal(size=40)
    assert umi.spearman(u, s) == pytest.approx(spearmanr(u, s).statistic)
    U = np.column_stack([u, -u, s])
    assert umi.spearman(U, s) == pytest.approx(
        [spearmanr(u, s).statistic, -spearmanr(u, s).statistic, 1.0])


def test_calibrate_recovers_exact_weighted_sum():
    rng = np.random.default_rng(3)
    phi = rng.uniform(size=(150, 6))
    w_true = np.array([0.4, 0.05, 0.05, 0.3, 0.15, 0.05])
    s = phi @ w_true
    cal = umi.calibrate(phi, s, ahp_w=np.full(6, 1 / 6), seed=0, n_random=500)
    assert cal["agg"] == "sum"
    assert cal["rho"] > 0.995
    assert cal["w"].sum() == pytest.approx(1.0) and np.all(cal["w"] >= 0)
    # never worse than the fixed candidates
    for w in (np.full(6, 1 / 6), umi.critic_weights(phi)):
        assert cal["rho"] >= umi.spearman(umi.weighted_sum(phi, w), s) - 1e-12


def test_cross_validate_no_leakage_and_partition():
    df = umi.generate_alternatives(80, seed=5)
    ahp_w = umi.ahp_weights(umi.load_pairwise(AHP_CSV))[0]
    folds, scores = umi.cross_validate(df, ahp_w, k=4, seed=5, n_random=200)
    idx = np.concatenate(folds["test_idx"].to_list())
    assert sorted(idx.tolist()) == list(range(80))
    assert set(scores["fold"]) == {0, 1, 2, 3}

    # scramble the outcomes of fold 0's test rows: fold 0's calibration must not move
    te0 = folds.loc[0, "test_idx"]
    df2 = df.copy()
    df2.loc[te0, "s"] = np.random.default_rng(9).uniform(size=len(te0))
    folds2, _ = umi.cross_validate(df2, ahp_w, k=4, seed=5, n_random=200)
    wcols = [f"w_{m}" for m in umi.METRICS]
    assert folds2.loc[0, wcols].to_numpy(float) == pytest.approx(folds.loc[0, wcols].to_numpy(float))
    assert folds2.loc[0, "train_rho"] == pytest.approx(folds.loc[0, "train_rho"])
    assert folds2.loc[0, "agg"] == folds.loc[0, "agg"]


def test_summarise_mean_sd():
    import pandas as pd
    scores = pd.DataFrame({"fold": [0, 1, 0, 1], "method_group": ["a", "a", "b", "b"],
                           "test_rho": [0.8, 0.6, 0.5, 0.5]})
    out = umi.summarise(scores).set_index("method_group")
    assert out.loc["a", "mean_test_rho"] == pytest.approx(0.7)
    assert out.loc["a", "sd_test_rho"] == pytest.approx(np.sqrt(0.02))
    assert out.index[0] == "a"


# -------------------------------------------------------------------- Sobol

def test_sobol_weighted_sum_analytic():
    # additive model with U[0,1] inputs: S_i = ST_i = w_i^2 / sum w^2
    w = np.array([0.4, 0.05, 0.1, 0.3, 0.1, 0.05])
    tab = umi.sobol_indices(w, "sum", N=4096, seed=1)
    exact = w ** 2 / (w ** 2).sum()
    assert tab["S1"].to_numpy() == pytest.approx(exact, abs=0.05)
    assert tab["ST"].to_numpy() == pytest.approx(exact, abs=0.05)


def test_sobol_geometric_has_interactions():
    w = np.full(6, 1 / 6)
    tab = umi.sobol_indices(w, "geometric", N=2048, seed=1)
    assert np.all(tab["ST"] >= tab["S1"] - 0.02)
    assert tab["ST"].sum() > tab["S1"].sum()


# --------------------------------------------------------------------- main

def test_main_writes_outputs(tmp_path):
    umi.main(["--n", "60", "--seed", "11", "--folds", "3", "--n-random", "50",
              "--sobol-n", "256", "--outdir", str(tmp_path)])
    tabs = tmp_path / "tables"
    for name in ("umi_synthetic_alternatives.csv", "umi_ahp_weights.csv", "umi_cv_folds.csv",
                 "umi_cv_summary.csv", "umi_sobol_indices.csv"):
        assert (tabs / name).stat().st_size > 0
    assert (tmp_path / "fig" / "umi_sobol_indices.png").stat().st_size > 0
    meta = json.loads((tabs / "umi_synthetic_meta.json").read_text())
    assert meta["seed"] == 11 and meta["n"] == 60
