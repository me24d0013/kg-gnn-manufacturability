"""Tests for src/metrics.py against answers worked out by hand.

Conventions: mm, degrees, b = +z, alpha_crit = 45 deg (cos 45 = 0.7071).
"""
import numpy as np
import pytest
import trimesh

import metrics
import parts

S3 = np.sqrt(3.0)
A_LEDGE = 650 + 75 / S3  # total surface area of the ledge part, mm^2


def b_about_x(theta_deg):
    """Build direction equivalent to rotating the part by theta about x with b = +z."""
    t = np.radians(theta_deg)
    return np.array([0.0, np.sin(t), np.cos(t)])


# ------------------------------------------------------------------ g_oh

def test_goh_cube_is_zero():
    # bottom face lies on the plate, sides are vertical, top faces up
    assert metrics.overhang_fraction(parts.cube(10)) == 0.0


def test_goh_ledge_build_up():
    # only the 30-deg underside counts: n.b = -cos30 = -0.866 < -0.707,
    # area 10 * 5/cos30 = 100/sqrt3; g = (100/sqrt3)/(650 + 75/sqrt3)
    g = metrics.overhang_fraction(parts.ledge_part())
    assert g == pytest.approx(100 / (650 * S3 + 75))  # 0.083276


@pytest.mark.parametrize("theta, expected", [
    (0, 100 / S3 / A_LEDGE),   # underside
    (30, 100 / A_LEDGE),       # old bottom: n.b = -cos30, centroid 2.5 mm up
    (90, 0.0),                 # old y=0 face points down but lies on the plate
    (150, 150 / A_LEDGE),      # old top: n.b = -cos30, centroid -4.91 > plate -8.66
    (180, 0.0),                # old top lies on the plate
])
def test_goh_ledge_orientations(theta, expected):
    g = metrics.overhang_fraction(parts.ledge_part(), b=b_about_x(theta))
    assert g == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("theta", [0, 17, 30, 63, 90, 120, 150, 180])
def test_goh_rotating_mesh_equals_rotating_b(theta):
    m = parts.ledge_part()
    rotated = m.copy()
    rotated.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(theta), [1, 0, 0]))
    assert metrics.overhang_fraction(rotated) == pytest.approx(
        metrics.overhang_fraction(m, b=b_about_x(theta)), abs=1e-12)


def test_goh_alpha_crit_changes_ledge():
    # with alpha_crit = 25 deg the 30-deg underside is no longer critical
    # (-cos30 = -0.866 is not < -cos25 = -0.906)
    assert metrics.overhang_fraction(parts.ledge_part(), alpha_crit_deg=25) == 0.0


def test_logistic():
    assert metrics.logistic(0.0, 5.0) == pytest.approx(0.5)
    assert metrics.logistic(1.0, 2.0) == pytest.approx(1 / (1 + np.exp(-2.0)))


def test_goh_smooth_unit_cube():
    # unit cube, kappa = 10: 4 sides with n.b = 0, top with n.b = 1, bottom on plate
    # g = [4 sigma(10(-0.7071)) + sigma(10(-1.7071))] / 6
    c = np.cos(np.pi / 4)
    sig = lambda u: 1 / (1 + np.exp(-u))
    expected = (4 * sig(10 * -c) + sig(10 * (-c - 1))) / 6
    assert expected == pytest.approx(5.658e-4, rel=1e-3)
    g = metrics.overhang_fraction_smooth(parts.cube(1.0), kappa=10)
    assert g == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("theta", [0, 30, 150])
def test_goh_smooth_tends_to_hard(theta):
    m = parts.ledge_part()
    b = b_about_x(theta)
    assert metrics.overhang_fraction_smooth(m, b=b, kappa=1e4) == pytest.approx(
        metrics.overhang_fraction(m, b=b), abs=1e-9)


# ------------------------------------------------------------- voxeliser

def test_voxelize_cube_volume_exact():
    solid, origin = metrics.voxelize(parts.cube(10), pitch=0.5)
    assert solid.sum() * 0.5 ** 3 == pytest.approx(1000.0)
    assert origin == pytest.approx([-0.5, -0.5, -0.5])
    # one empty voxel of padding on every side
    assert not solid[0].any() and not solid[-1].any()
    assert not solid[:, :, 0].any() and not solid[:, :, -1].any()


def test_voxelize_keeps_sealed_cavity_empty():
    h = 0.25
    solid, origin = metrics.voxelize(parts.cube_with_sealed_sphere(10, 3), h)
    centre = np.floor((np.array([5.0, 5.0, 5.0]) - origin) / h).astype(int)
    assert not solid[tuple(centre)]
    v = solid.sum() * h ** 3
    assert v == pytest.approx(1000 - 4 / 3 * np.pi * 27, rel=0.01)


def test_voxelize_ledge_volume():
    h = 0.1
    solid, _ = metrics.voxelize(parts.ledge_part(), h)
    assert solid.sum() * h ** 3 == pytest.approx(10 * (100 + 25 / (2 * S3)), rel=2e-3)


# ---------------------------------------------------------------- g_thin

def opened_box_volume(a, b, c, r):
    """Volume of a box opened by a ball of radius r (rounded box, Steiner formula)."""
    a2, b2, c2 = a - 2 * r, b - 2 * r, c - 2 * r
    return (a2 * b2 * c2 + 2 * r * (a2 * b2 + b2 * c2 + a2 * c2)
            + np.pi * r ** 2 * (a2 + b2 + c2) + 4 / 3 * np.pi * r ** 3)


def test_opened_box_volume_hand_values():
    assert opened_box_volume(10, 10, 10, 0.5) == pytest.approx(
        729 + 243 + 6.75 * np.pi + np.pi / 6)  # 993.7294
    assert opened_box_volume(10, 10, 5, 0.5) == pytest.approx(
        324 + 153 + 5.5 * np.pi + np.pi / 6)  # 494.8024


def test_open_by_ball_slab():
    # a slab 6 voxels thick survives opening by r = 2.5 voxels, but not r = 3.5
    h = 1.0
    slab = np.zeros((30, 30, 10), bool)
    slab[:, :, 2:8] = True
    assert metrics.open_by_ball(slab, h, 2.5)[10:20, 10:20, 2:8].all()
    assert not metrics.open_by_ball(slab, h, 3.5).any()


def test_gthin_cube_edge_rounding_only():
    # no thin features; eq. 3.4 still counts the convex edges/corners
    expected = 1 - opened_box_volume(10, 10, 10, 0.5) / 1000  # 0.006271
    g = metrics.thin_feature_fraction(parts.cube(10), t_min=1.0, pitch=0.05)
    assert g == pytest.approx(expected, abs=1.5e-3)


def test_gthin_thin_wall():
    # whole 0.4 mm wall (20 mm^3) + block edge rounding (500 - 494.80) over 520 mm^3
    expected = (20 + 500 - opened_box_volume(10, 10, 5, 0.5)) / 520  # 0.048457
    g = metrics.thin_feature_fraction(parts.thin_wall_part(), t_min=1.0, pitch=0.05)
    assert g == pytest.approx(expected, abs=3e-3)


def test_gthin_wall_not_thin_below_its_thickness():
    # t_min = 0.3 < 0.4: the wall is printable; only edge rounding (r = 0.15) remains
    m = parts.thin_wall_part()
    block_loss = 500 - opened_box_volume(10, 10, 5, 0.15)
    wall_loss = 20 - opened_box_volume(0.4, 10, 5, 0.15)  # upper bound: wall as a free box
    g = metrics.thin_feature_fraction(m, t_min=0.3, pitch=0.05)
    assert g < (block_loss + wall_loss) / 520 + 2e-3
    assert g < 0.02  # far below the 0.048 found at t_min = 1


# ----------------------------------------------------------------- g_cav

def test_gcav_sealed_sphere():
    # (4/3 pi 27) / (1000 - 36 pi) = 113.097 / 886.903
    expected = (4 / 3 * np.pi * 27) / (1000 - 36 * np.pi)  # 0.12752
    g, gate = metrics.cavity_fraction(parts.cube_with_sealed_sphere(10, 3), pitch=0.1)
    assert g == pytest.approx(expected, rel=0.03)
    assert gate


@pytest.mark.parametrize("make", [parts.cube, parts.ledge_part, parts.thin_wall_part])
def test_gcav_no_cavity(make):
    g, gate = metrics.cavity_fraction(make(), pitch=0.2)
    assert g == 0.0
    assert not gate


def sphere_part_voxels(pitch=0.1, drain_d=None):
    """Cube 10 with sealed R = 3 sphere, optionally with a drain hole of diameter
    drain_d from the sphere centre (5,5,5) out through the +x face."""
    solid, origin = metrics.voxelize(parts.cube_with_sealed_sphere(10, 3), pitch)
    if drain_d is not None:
        solid = parts.carve_drain(solid, origin, pitch, (5, 5, 5), (1, 0, 0), drain_d)
    return solid


def test_carve_drain_removed_volume():
    # solid removed = cylinder rho <= 1 from the sphere surface x = 5 + sqrt(9 - rho^2)
    # to x = 10: 5 pi - (2 pi / 3)(27 - 8^1.5) = 6.549 mm^3
    h = 0.1
    expected = 5 * np.pi - 2 * np.pi / 3 * (27 - 8 ** 1.5)
    removed = (sphere_part_voxels(h).sum() - sphere_part_voxels(h, 2.0).sum()) * h ** 3
    assert removed == pytest.approx(expected, rel=0.05)


def test_gcav_sphere_with_2mm_drain_not_flagged():
    solid = sphere_part_voxels(0.1, drain_d=2.0)
    assert metrics.cavity_fraction_from_voxels(solid, 0.1) == (0.0, False)
    # powder balls up to 2 mm still escape through the 2 mm hole
    assert metrics.cavity_fraction_from_voxels(solid, 0.1, d_esc=1.5) == (0.0, False)
    # a 3 mm escape requirement does not fit through it: the cavity is trapped
    g, gate = metrics.cavity_fraction_from_voxels(solid, 0.1, d_esc=3.0)
    assert gate and g > 0.1


def vented_hollow_box():
    """20^3 voxel grid: solid cube at indices 2..17 (16^3), cavity 6..13 (8^3),
    vent 1 voxel wide from the cavity to the outside along +x (x = 14..17)."""
    solid = np.zeros((20, 20, 20), bool)
    solid[2:18, 2:18, 2:18] = True
    solid[6:14, 6:14, 6:14] = False
    solid[14:18, 9, 9] = False
    return solid


def test_gcav_vent_wider_than_none_escapes():
    g, gate = metrics.cavity_fraction_from_voxels(vented_hollow_box(), 0.1, d_esc=None)
    assert g == 0.0 and not gate


def test_gcav_vent_narrower_than_desc_traps():
    # vent 0.1 mm < d_esc = 0.3 mm: cavity (512) + vent (4) voxels trapped;
    # solid = 4096 - 516 = 3580 voxels
    g, gate = metrics.cavity_fraction_from_voxels(vented_hollow_box(), 0.1, d_esc=0.3)
    assert g == pytest.approx(516 / 3580)  # 0.144134
    assert gate


def test_gcav_sealed_voxel_cavity():
    solid = vented_hollow_box()
    solid[14:18, 9, 9] = True  # close the vent
    g, _ = metrics.cavity_fraction_from_voxels(solid, 0.1)
    assert g == pytest.approx(512 / (4096 - 512))
