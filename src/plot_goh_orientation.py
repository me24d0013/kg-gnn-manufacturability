"""Overhang area fraction g_oh (eq. 3.2) of the ledge part against build orientation.

The part is rotated by theta about x, from 0 to 180 deg. Rotating the part with
b = +z is the same as keeping the part and using b = R_x(theta)^T e_z =
(0, sin theta, cos theta). Writes a figure to <outdir>/fig/ and a table to
<outdir>/tables/.

    python src/plot_goh_orientation.py --step 1 --kappa 20 --alpha-crit 45 --outdir out
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import metrics  # noqa: E402
import parts  # noqa: E402

# Hand-worked values (tests/test_metrics.py); A = 650 + 75/sqrt3
_A = 650 + 75 / np.sqrt(3)
HAND_CHECKS = {0: 100 / np.sqrt(3) / _A, 30: 100 / _A, 90: 0.0, 150: 150 / _A, 180: 0.0}


def sweep(mesh, thetas_deg, alpha_crit_deg, kappa):
    """Hard and smooth g_oh for each rotation angle about x."""
    rows = []
    for th in thetas_deg:
        t = np.radians(th)
        b = (0.0, np.sin(t), np.cos(t))
        rows.append((th,
                     metrics.overhang_fraction(mesh, b, alpha_crit_deg),
                     metrics.overhang_fraction_smooth(mesh, b, alpha_crit_deg, kappa)))
    return np.array(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", type=float, default=1.0, help="angle step, deg")
    ap.add_argument("--kappa", type=float, default=20.0, help="logistic steepness")
    ap.add_argument("--alpha-crit", type=float, default=45.0, help="critical angle, deg")
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    args = ap.parse_args(argv)

    thetas = np.arange(0.0, 180.0 + 1e-9, args.step)
    data = sweep(parts.ledge_part(), thetas, args.alpha_crit, args.kappa)

    fig_dir, tab_dir = args.outdir / "fig", args.outdir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    tab_path = tab_dir / "goh_vs_orientation_ledge.csv"
    with tab_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["theta_x_deg", "g_oh", f"g_oh_smooth_kappa{args.kappa:g}"])
        w.writerows(data.round(6).tolist())

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(data[:, 0], data[:, 1], lw=1.8, label="g_oh, eq. 3.2")
    ax.plot(data[:, 0], data[:, 2], lw=1.2, ls="--",
            label=f"smooth, \u03ba = {args.kappa:g}")
    if args.alpha_crit == 45.0:
        ax.plot(list(HAND_CHECKS), list(HAND_CHECKS.values()), "ko", ms=5,
                label="hand-worked values")
    ax.set_xlabel("rotation about x, \u03b8 (deg)")
    ax.set_ylabel("overhang area fraction g_oh")
    ax.set_title(f"Ledge part (30\u00b0 underside), \u03b1_crit = {args.alpha_crit:g}\u00b0")
    ax.set_xlim(0, 180)
    ax.set_xticks(range(0, 181, 15))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig_path = fig_dir / "goh_vs_orientation_ledge.png"
    fig.savefig(fig_path, dpi=150)
    print(f"wrote {fig_path} and {tab_path}")


if __name__ == "__main__":
    main()
