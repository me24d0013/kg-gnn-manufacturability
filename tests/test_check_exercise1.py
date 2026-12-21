import numpy as np
import pytest

import check_exercise1 as ex1


def test_run_checks_values():
    v = {name: value for _, name, value in ex1.run_checks(pitch=0.2)}
    assert v["g_oh cube, b=+z"] == 0.0
    assert v["g_oh ledge, b=+z"] == pytest.approx(100 / (650 * np.sqrt(3) + 75), abs=1e-12)
    diffs = [v[f"|smooth - hard|, kappa={k}"] for k in ex1.KAPPAS]
    # Not monotone at small kappa: at kappa = 5 the vertical faces' sigma(-3.5)
    # weight partly offsets the underside's sigma(0.79) < 1. From kappa = 10 on
    # the gap shrinks strictly and vanishes.
    assert diffs[1] > diffs[0]
    tail = diffs[1:]
    assert all(a > b or b == 0 for a, b in zip(tail, tail[1:]))
    assert diffs[-1] < 1e-9
    assert v["gate 1[g_cav>0] sealed sphere"] == 1
    assert v["gate 1[g_cav>0] sphere + 2 mm drain"] == 0


def test_main_writes_table(tmp_path):
    ex1.main(["--pitch", "0.25", "--outdir", str(tmp_path)])
    assert (tmp_path / "tables" / "exercise1_checks.csv").stat().st_size > 0
