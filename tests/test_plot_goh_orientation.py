import csv

import numpy as np
import pytest

import parts
import plot_goh_orientation as pgo


def test_sweep_matches_hand_values():
    thetas = list(pgo.HAND_CHECKS)
    data = pgo.sweep(parts.ledge_part(), thetas, 45.0, 20.0)
    assert data[:, 0] == pytest.approx(thetas)
    assert data[:, 1] == pytest.approx(list(pgo.HAND_CHECKS.values()), abs=1e-12)
    assert np.all((data[:, 2] >= 0) & (data[:, 2] <= 1))


def test_main_writes_figure_and_table(tmp_path):
    pgo.main(["--step", "30", "--outdir", str(tmp_path)])
    assert (tmp_path / "fig" / "goh_vs_orientation_ledge.png").stat().st_size > 0
    with (tmp_path / "tables" / "goh_vs_orientation_ledge.csv").open() as f:
        rows = list(csv.reader(f))
    assert len(rows) == 1 + 7  # header + 0, 30, ..., 180
    assert float(rows[2][1]) == pytest.approx(pgo.HAND_CHECKS[30], abs=1e-6)
