"""Tests for src/part_graphs.py: face adjacency graphs, sampling, hidden truth, dataset.

Hand values: mm, degrees, b = +z, alpha_crit = 45 deg.
"""
import math

import cadquery as cq
import numpy as np
import pytest

import metrics
import part_graphs as pg

IDX = {n: i for i, n in enumerate(pg.NODE_FEATURES)}
EDX = {n: i for i, n in enumerate(pg.EDGE_FEATURES)}


def kinds(g):
    """Convexity counts (convex, concave, smooth) over undirected edges."""
    ea = g["edge_attr"][::2]
    return tuple(np.bincount(ea[:, :3].argmax(1), minlength=3))


def base_params(**kw):
    p = dict(feature_type="ledge", family_id=0, variant=0, part_id="T", lx=16.0, ly=12.0,
             lz=10.0, r_v=0.0)
    p.update(kw)
    return p


# ------------------------------------------------------------ graph structure

def test_box_graph():
    g = pg.face_adjacency_graph(cq.Workplane().box(10, 10, 10, centered=False).val())
    x, ea = g["x"], g["edge_attr"]
    assert x.shape == (6, len(pg.NODE_FEATURES))
    assert g["edge_index"].shape == (2, 24)          # 12 edges, both directions
    assert kinds(g) == (12, 0, 0)
    assert np.allclose(ea[:, EDX["dihedral_deg"]], 90.0)
    assert np.allclose(ea[:, EDX["length"]], 10.0)
    assert np.all(x[:, IDX["is_plane"]] == 1)
    assert np.allclose(x[:, IDX["area"]], 100.0)
    assert sorted(np.round(x[:, IDX["mean_nz"]], 12)) == [-1, 0, 0, 0, 0, 1]
    assert sorted(np.round(x[:, IDX["height"]], 9)) == [0, 5, 5, 5, 5, 10]
    assert x[:, IDX["overhang_flag"]].sum() == 0    # the down face lies on the plate


def test_edges_symmetric_with_equal_attributes():
    g = pg.face_adjacency_graph(pg.build_part(base_params(alpha=30.0, w=4.0, tip=1.0)))
    ei, ea = g["edge_index"], g["edge_attr"]
    assert np.array_equal(ei[:, 0::2], ei[::-1, 1::2])
    assert np.array_equal(ea[0::2], ea[1::2])
    assert not np.any(ei[0] == ei[1])


def test_l_block_has_one_concave_edge_at_270():
    s = (cq.Workplane("XZ").polyline([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
         .close().extrude(-5).val())
    g = pg.face_adjacency_graph(s)
    assert kinds(g) == (17, 1, 0)
    ea = g["edge_attr"][::2]
    assert ea[ea[:, EDX["concave"]] == 1, EDX["dihedral_deg"]] == pytest.approx([270.0])


def test_vertical_hole_rims_convex_and_seam_skipped():
    s = cq.Workplane().box(10, 10, 10).faces(">Z").workplane().hole(3).val()
    g = pg.face_adjacency_graph(s)
    assert len(g["x"]) == 7 and kinds(g) == (14, 0, 0)  # 12 box edges + 2 rims, no seam
    cyl = np.flatnonzero(g["x"][:, IDX["is_cylinder"]] == 1)
    assert len(cyl) == 1
    assert g["x"][cyl[0], IDX["area"]] == pytest.approx(math.pi * 3 * 10)
    assert g["x"][cyl[0], IDX["mean_nz"]] == pytest.approx(0.0, abs=1e-9)


def test_sealed_channel_rims_are_concave():
    s = cq.Workplane().box(10, 10, 10).cut(
        cq.Solid.makeCylinder(2, 6, cq.Vector(-3, 0, 0), cq.Vector(1, 0, 0))).val()
    g = pg.face_adjacency_graph(s)
    assert kinds(g) == (12, 2, 0)
    ea = g["edge_attr"][::2]
    assert np.allclose(ea[ea[:, EDX["concave"]] == 1, EDX["dihedral_deg"]], 270.0)
    assert np.allclose(ea[ea[:, EDX["concave"]] == 1, EDX["length"]], 2 * math.pi * 2)


def test_fillet_edges_are_smooth():
    g = pg.face_adjacency_graph(cq.Workplane().box(10, 10, 10).edges("|Z").fillet(2).val())
    assert kinds(g) == (16, 0, 8)
    ea = g["edge_attr"][::2]
    assert np.allclose(ea[ea[:, EDX["smooth"]] == 1, EDX["dihedral_deg"]], 180.0)


def test_inclined_edge_dihedral():
    # The ledge underside (rising at alpha) meets the +y block face (going down).
    # The empty wedge between them spans 90 + alpha, so the interior angle of the
    # solid is 360 - (90 + alpha) = 270 - alpha (concave). The two ledge end
    # faces meet the +y face at 270.
    alpha = 30.0
    g = pg.face_adjacency_graph(pg.build_part(base_params(alpha=alpha, w=4.0, tip=1.0)))
    ea = g["edge_attr"][::2]
    concave = sorted(ea[ea[:, EDX["concave"]] == 1, EDX["dihedral_deg"]])
    assert concave == pytest.approx([270.0 - alpha, 270.0, 270.0])


@pytest.mark.parametrize("name, idx", [("PLANE", 0), ("CYLINDER", 1), ("CONE", 2),
                                       ("SPHERE", 3), ("TORUS", 4), ("BSPLINE", 5),
                                       ("OTHER", 5)])
def test_surface_type_index(name, idx):
    class F:
        def geomType(self):
            return name
    assert pg.surface_type(F()) == idx


# ------------------------------------------------------------ overhang features

def test_ledge_underside_overhang_node():
    alpha = 30.0
    g = pg.face_adjacency_graph(pg.build_part(base_params(alpha=alpha, w=4.0, tip=1.0)))
    x = g["x"]
    flagged = np.flatnonzero(x[:, IDX["overhang_flag"]] == 1)
    assert len(flagged) == 1
    f = flagged[0]
    assert x[f, IDX["mean_nz"]] == pytest.approx(-math.cos(math.radians(alpha)))
    assert x[f, IDX["overhang_frac"]] == pytest.approx(1.0)
    # underside centroid: z between lz - tip - drop and lz - tip
    drop = 4.0 * math.tan(math.radians(alpha))
    assert x[f, IDX["height"]] == pytest.approx(10.0 - 1.0 - drop / 2)


def test_steep_ledge_has_no_overhang_node():
    g = pg.face_adjacency_graph(pg.build_part(base_params(alpha=60.0, w=4.0, tip=1.0)))
    assert g["x"][:, IDX["overhang_flag"]].sum() == 0


def test_horizontal_hole_top_quarter_overhangs():
    p = base_params(feature_type="hole", lx=16.0, ly=16.0, lz=16.0, d=8.0,
                    axis="horizontal", n_holes=1)
    g = pg.face_adjacency_graph(pg.build_part(p))
    x = g["x"]
    cyl = np.flatnonzero(x[:, IDX["is_cylinder"]] == 1)
    assert len(cyl) == 1 and x[cyl[0], IDX["overhang_flag"]] == 1
    # |angle from the top| < 45 deg -> 90 of 360 deg of the circumference
    assert x[cyl[0], IDX["overhang_frac"]] == pytest.approx(0.25, abs=0.03)


def test_node_overhang_areas_sum_to_eq_3_2():
    g = pg.face_adjacency_graph(pg.build_part(base_params(alpha=20.0, w=4.0, tip=1.0)))
    mesh = pg.closed_mesh(g["vertices"], g["faces"])
    x = g["x"]
    g_nodes = (x[:, IDX["overhang_frac"]] * x[:, IDX["area"]]).sum() / x[:, IDX["area"]].sum()
    assert g_nodes == pytest.approx(metrics.overhang_fraction(mesh), rel=1e-6)


# ------------------------------------------------------------ metrics

def test_metrics_sealed_vs_open_channel():
    p = base_params(feature_type="channel", lx=12.0, ly=10.0, lz=10.0, d=4.0)
    sealed = pg.build_part(dict(p, open_ends=0))
    opened = pg.build_part(dict(p, open_ends=2))
    gs = pg.face_adjacency_graph(sealed)
    go = pg.face_adjacency_graph(opened)
    ms = pg.geometry_metrics(pg.closed_mesh(gs["vertices"], gs["faces"]), pitch=0.2)
    mo = pg.geometry_metrics(pg.closed_mesh(go["vertices"], go["faces"]), pitch=0.2)
    hand = math.pi * 4 * 8 / sealed.Volume()   # pi r^2 L / V, L = 12 - 2 * 2
    assert ms[3] == 1 and mo[3] == 0 and mo[2] == 0
    assert ms[2] == pytest.approx(hand, rel=0.1)
    assert ms[0] > 0 and mo[0] > 0               # channel crown overhangs in both


def test_thin_wall_raises_g_thin():
    p = base_params(feature_type="thin_wall", lz=5.0, h=6.0, n_walls=1)
    out = []
    for t in (0.25, 1.5):
        g = pg.face_adjacency_graph(pg.build_part(dict(p, t=t)))
        out.append(pg.geometry_metrics(pg.closed_mesh(g["vertices"], g["faces"]), pitch=0.05)[1])
    assert out[0] > 5 * out[1]


# ------------------------------------------------------------ sampling

def test_sample_parts_structure_and_seed():
    parts = pg.sample_parts(seed=7)
    assert len(parts) == 300
    assert len({p["part_id"] for p in parts}) == 300
    assert len({p["family_id"] for p in parts}) == 50
    for ft in pg.FEATURE_TYPES:
        assert sum(p["feature_type"] == ft for p in parts) == 60
    assert parts == pg.sample_parts(seed=7)
    assert parts != pg.sample_parts(seed=8)


def test_family_shares_base_and_stratifies_primary():
    rng = np.random.default_rng(0)
    fam = pg.sample_family(rng, 0, n_variants=6)       # ledge family
    assert len({(p["lx"], p["ly"], p["lz"], p["r_v"]) for p in fam}) == 1
    strata = sorted(int((p["alpha"] - 10.0) / 10.0) for p in fam)
    assert strata == [0, 1, 2, 3, 4, 5]


def test_sampled_parameters_in_range_and_buildable_ledges():
    for p in pg.sample_parts(seed=3):
        if p["feature_type"] == "ledge":
            assert 10 <= p["alpha"] <= 70
            assert p["w"] * math.tan(math.radians(p["alpha"])) + p["tip"] <= p["lz"] - 1 + 1e-9
        elif p["feature_type"] == "thin_wall":
            assert 0.2 <= p["t"] <= 2.0 and p["n_walls"] in (1, 2, 3)
        elif p["feature_type"] == "hole":
            assert 1.0 <= p["d"] and p["axis"] in ("horizontal", "vertical")
        elif p["feature_type"] == "channel":
            assert 1.0 <= p["d"] <= 6.0 and p["open_ends"] in (0, 1, 2)
        else:
            assert 3 <= p["la"] <= 15 and 0 <= p["r_f"] < p["la"]


# ------------------------------------------------------------ hidden truth

def test_latent_risk_hand_value():
    T = pg.TRUTH
    p = base_params(feature_type="channel", lz=10.0, d=3.0, open_ends=0)
    hand = (T["heat_per_20mm"] * 10 / 20 + T["ch_closed"]
            + T["ch_droop_amp"] / (1 + math.exp(-(3.0 - 5.0) / 0.4)))
    assert pg.latent_risk(p) == pytest.approx(hand)


def test_latent_risk_directions():
    led = base_params(w=4.0, tip=1.0)
    assert pg.latent_risk(dict(led, alpha=15)) > pg.latent_risk(dict(led, alpha=60))
    tw = base_params(feature_type="thin_wall", lz=5.0, h=8.0, n_walls=1)
    assert pg.latent_risk(dict(tw, t=0.25)) > pg.latent_risk(dict(tw, t=1.5))
    ch = base_params(feature_type="channel", d=3.0)
    z = [pg.latent_risk(dict(ch, open_ends=k)) for k in (0, 1, 2)]
    assert z[0] > z[1] > z[2]
    br = base_params(feature_type="fillet", la=10.0, ta=2.0)
    assert pg.latent_risk(dict(br, r_f=0.0)) > pg.latent_risk(dict(br, r_f=3.0))
    # the nuisance vertical-edge fillet r_v has no effect
    assert pg.latent_risk(dict(led, alpha=30, r_v=1.5)) == pg.latent_risk(dict(led, alpha=30))


def test_hidden_outcomes_formula():
    parts = pg.sample_parts(seed=11)
    z, e, y, fail = pg.hidden_outcomes(parts, np.random.default_rng(5))
    assert np.allclose(y, np.exp(-(z + e)))
    assert np.array_equal(fail, (z + e > pg.FAIL_THRESHOLD).astype(int))
    assert abs(e.std() - pg.NOISE_SD) < 0.02
    assert 0.1 < fail.mean() < 0.7


# ------------------------------------------------------------ dataset

def test_generate_and_dataset_roundtrip(tmp_path):
    data_list, rows, graphs = pg.generate(seed=4, n_families=5, n_variants=1, pitch=0.3,
                                          step_dir=tmp_path / "step")
    assert len(data_list) == 5 and len(list((tmp_path / "step").glob("*.step"))) == 5
    assert [r["feature_type"] for r in rows] == list(pg.FEATURE_TYPES)
    for d, r in zip(data_list, rows):
        assert d.x.shape == (r["n_faces"], len(pg.NODE_FEATURES))
        assert d.edge_attr.shape == (2 * r["n_edges"], len(pg.EDGE_FEATURES))
        assert d.metrics.shape == (1, len(pg.METRIC_NAMES))
        assert d.y.item() == pytest.approx(r["y"], rel=1e-6)
        assert d.seed.item() == 4 and d.part_id == r["part_id"]
        assert not hasattr(d, "z_true")            # hidden truth is not on the graph
    # the hidden outcome depends on parameters only: same seed, same y
    _, rows2, _ = pg.generate(seed=4, n_families=5, n_variants=1, pitch=0.3)
    assert [r["y"] for r in rows] == [r["y"] for r in rows2]

    root = tmp_path / "ds"
    path = root / "processed" / pg.dataset_filename(4, 5)
    path.parent.mkdir(parents=True)
    pg.PartGraphDataset.save(data_list, str(path))
    ds = pg.PartGraphDataset(root, seed=4, n_families=5, n_variants=1)
    assert len(ds) == 5
    assert ds[2].part_id == rows[2]["part_id"]
    assert ds[2].x.shape == data_list[2].x.shape


def test_read_params_csv_and_pick_examples(tmp_path):
    import csv
    rows = [dict(part_id="a", feature_type="ledge", alpha=30.5, open_ends="", r_f=""),
            dict(part_id="b", feature_type="ledge", alpha=12.0, open_ends="", r_f=""),
            dict(part_id="c", feature_type="channel", alpha="", open_ends=0, r_f=""),
            dict(part_id="d", feature_type="fillet", alpha="", open_ends="", r_f=0.5),
            dict(part_id="e", feature_type="fillet", alpha="", open_ends="", r_f=2.5)]
    path = tmp_path / "p.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    back = pg.read_params_csv(path)
    assert back[0]["alpha"] == 30.5 and back[2]["open_ends"] == 0 and back[0]["r_f"] == ""
    assert pg.pick_examples(back) == [1, 2, 4]
