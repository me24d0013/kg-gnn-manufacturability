"""Exercise 1 'check yourself' items for the geometry metrics (study guide §3.3).

1. g_oh = 0 for the plain cube; g_oh of the ledge part equals the hand value
   100 / (650 sqrt3 + 75).
2. Smooth g_oh approaches hard g_oh as kappa increases.
3. Sealed sphere is flagged by the cavity gate; sphere with a 2 mm drain hole is not.

    python src/check_exercise1.py --outdir out
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import metrics
import parts

KAPPAS = (5, 10, 20, 50, 100, 1000, 10000)


def run_checks(pitch=0.1):
    """Return a list of (check, quantity, value) rows."""
    rows = []
    ledge = parts.ledge_part()

    g_cube = metrics.overhang_fraction(parts.cube(10))
    g_ledge = metrics.overhang_fraction(ledge)
    hand = 100 / (650 * np.sqrt(3) + 75)
    rows += [("1", "g_oh cube, b=+z", g_cube),
             ("1", "g_oh ledge, b=+z", g_ledge),
             ("1", "g_oh ledge, hand 100/(650*sqrt3+75)", hand),
             ("1", "|computed - hand|", abs(g_ledge - hand))]

    for k in KAPPAS:
        s = metrics.overhang_fraction_smooth(ledge, kappa=k)
        rows.append(("2", f"g_oh smooth ledge, kappa={k}", s))
        rows.append(("2", f"|smooth - hard|, kappa={k}", abs(s - g_ledge)))

    solid, origin = metrics.voxelize(parts.cube_with_sealed_sphere(10, 3), pitch)
    drained = parts.carve_drain(solid, origin, pitch, (5, 5, 5), (1, 0, 0), 2.0)
    for name, vox in (("sealed sphere", solid), ("sphere + 2 mm drain", drained)):
        g, gate = metrics.cavity_fraction_from_voxels(vox, pitch)
        rows.append(("3", f"g_cav {name}", g))
        rows.append(("3", f"gate 1[g_cav>0] {name}", int(gate)))
    rows.append(("3", "g_cav sealed, hand (4/3 pi 27)/(1000-36 pi)",
                 (4 / 3 * np.pi * 27) / (1000 - 36 * np.pi)))
    return [(c, n, float(v)) for c, n, v in rows]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pitch", type=float, default=0.1, help="voxel size for g_cav, mm")
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    args = ap.parse_args(argv)

    rows = run_checks(args.pitch)
    for check, name, value in rows:
        print(f"[{check}] {name:48s} {value!r}")

    tab_dir = args.outdir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    path = tab_dir / "exercise1_checks.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check", "quantity", "value"])
        w.writerows((c, n, repr(v)) for c, n, v in rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
