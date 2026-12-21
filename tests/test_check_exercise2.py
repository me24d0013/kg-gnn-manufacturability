import numpy as np
import pytest

import check_exercise2 as ex2
import umi


def test_critic_by_hand_matches_code():
    rng = np.random.default_rng(4)
    Phi = rng.uniform(size=(30, 6))
    Phi[:, 1] = 0.7 * Phi[:, 0] + 0.3 * Phi[:, 1]  # some correlation
    w_code = umi.critic_weights(Phi)
    for k in range(6):
        w_hand, sigma, r_row, C = ex2.critic_by_hand(Phi, k)
        assert w_hand == pytest.approx(w_code[k], abs=1e-12)
        assert r_row[k] == pytest.approx(1.0)
        assert sigma[k] == pytest.approx(Phi[:, k].std(ddof=1))


def test_eta_coefficient_weight_hand():
    c = umi.ETA_COEF
    w = ex2.eta_coefficient_weight()
    assert w["q_LoF"] == pytest.approx(c["defect_softmin"] + c["oh_x_lof"])  # 3.5
    assert w["g_oh"] == pytest.approx(c["oh_convex"] + c["oh_x_lof"])  # 3.0
    assert w["g_sup"] == pytest.approx(abs(c["sup_lin"]))
    assert set(w) == set(umi.METRICS)


def test_eta_sobol_total_ranks_q_lof_first():
    df = umi.generate_alternatives(200, umi.DEFAULT_SEED)
    lo, hi = umi.minmax_fit(df[list(umi.METRICS)].to_numpy())
    st = ex2.eta_sobol_total(lo, hi, N=1024, seed=0)
    assert max(st, key=st.get) == "q_LoF"
    assert all(v >= -0.05 for v in st.values())


def test_run_checks_and_main(tmp_path):
    v = {name: value for _, name, value in
         ex2.run_checks(n=80, folds=4, n_random=100, sobol_n=512)}
    assert v["AHP CR"] < 0.1
    assert v["|hand - code|"] < 1e-12
    assert v["mean test rho"] > 0.5
    ex2.main(["--n", "60", "--folds", "3", "--n-random", "50", "--sobol-n", "256",
              "--outdir", str(tmp_path)])
    assert (tmp_path / "tables" / "exercise2_checks.csv").stat().st_size > 0
