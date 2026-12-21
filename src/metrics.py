"""Geometry-based manufacturability metrics, study guide §3.3.

Notation follows the guide: Omega is the part (a closed triangle mesh in mm),
b the unit build direction (default +z), alpha_crit the critical overhang
angle (default 45 deg).

    g_oh   eq. 3.2  overhang area fraction (hard and logistic-smooth versions)
    g_thin eq. 3.4  thin feature fraction from local thickness
    g_cav  eq. 3.5  enclosed-cavity fraction and its binary gate
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.special import expit

# Tiny fixed in-plane offset of the voxeliser rays (fraction of the pitch), so
# that rays never pass exactly through a mesh edge or vertex. Different in x and
# y so rays also miss diagonal edges with x = y.
_RAY_JITTER = (1.234567e-4, 2.718281e-4)


# ---------------------------------------------------------------- g_oh (3.2)

def _unit(b):
    b = np.asarray(b, dtype=float)
    return b / np.linalg.norm(b)


def _overhang_terms(mesh, b, eps):
    """Face areas A_i, n_i . b and the build-plate indicator 1[z_i > z_plate + eps]."""
    b = _unit(b)
    areas = mesh.area_faces
    ndotb = mesh.face_normals @ b
    z_i = mesh.triangles_center @ b
    z_plate = (mesh.vertices @ b).min()
    off_plate = z_i > z_plate + eps
    return areas, ndotb, off_plate


def overhang_fraction(mesh, b=(0.0, 0.0, 1.0), alpha_crit_deg=45.0, eps=1e-3):
    """g_oh(Omega, b), eq. 3.2.

    Fraction of the total surface area made of down-facing triangles with
    n_i . b < -cos(alpha_crit) whose centroid lies more than eps (mm) above
    the build plate (the lowest point of Omega along b).
    """
    areas, ndotb, off_plate = _overhang_terms(mesh, b, eps)
    down = ndotb < -np.cos(np.radians(alpha_crit_deg))
    return float(np.sum(areas * down * off_plate) / np.sum(areas))


def logistic(u, kappa):
    """sigma_kappa(u) = 1 / (1 + exp(-kappa u))."""
    return expit(kappa * np.asarray(u, dtype=float))


def overhang_fraction_smooth(mesh, b=(0.0, 0.0, 1.0), alpha_crit_deg=45.0,
                             kappa=20.0, eps=1e-3):
    """Smooth g_oh: the angle indicator 1[n.b < -cos a] becomes
    sigma_kappa(-cos a - n.b). The build-plate indicator stays hard."""
    areas, ndotb, off_plate = _overhang_terms(mesh, b, eps)
    w = logistic(-np.cos(np.radians(alpha_crit_deg)) - ndotb, kappa)
    return float(np.sum(areas * w * off_plate) / np.sum(areas))


# ------------------------------------------------------------- voxelisation

def voxelize(mesh, pitch, pad=1):
    """Solid voxelisation of a closed mesh by +z ray parity.

    Voxel (i, j, k) has centre origin + (i + 0.5, j + 0.5, k + 0.5) * pitch and
    is solid if a ray from below crosses the surface an odd number of times
    before reaching it. Sealed internal voids therefore stay empty, unlike
    trimesh's ``voxelized().fill()``.

    Returns (solid: bool array, origin: (3,) array). The grid has `pad` empty
    voxels on every side.
    """
    h = float(pitch)
    lo, hi = mesh.bounds
    n = np.ceil((hi - lo) / h - 1e-9).astype(int) + 2 * pad
    origin = lo - pad * h
    xs = origin[0] + (np.arange(n[0]) + 0.5 + _RAY_JITTER[0]) * h
    ys = origin[1] + (np.arange(n[1]) + 0.5 + _RAY_JITTER[1]) * h

    hit_i, hit_j, hit_z = [], [], []
    for tri in mesh.triangles:
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = tri
        det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(det) < 1e-14:  # vertical triangle: parallel to the ray
            continue
        i_lo = np.searchsorted(xs, min(x0, x1, x2))
        i_hi = np.searchsorted(xs, max(x0, x1, x2))
        j_lo = np.searchsorted(ys, min(y0, y1, y2))
        j_hi = np.searchsorted(ys, max(y0, y1, y2))
        if i_lo >= i_hi or j_lo >= j_hi:
            continue
        I, J = np.meshgrid(np.arange(i_lo, i_hi), np.arange(j_lo, j_hi), indexing="ij")
        px, py = xs[I], ys[J]
        l1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / det
        l2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / det
        l0 = 1.0 - l1 - l2
        inside = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not inside.any():
            continue
        hit_i.append(I[inside])
        hit_j.append(J[inside])
        hit_z.append((l0 * z0 + l1 * z1 + l2 * z2)[inside])

    solid = np.zeros(n, dtype=bool)
    if not hit_i:
        return solid, origin
    hi_, hj_, hz_ = (np.concatenate(a) for a in (hit_i, hit_j, hit_z))
    order = np.lexsort((hz_, hj_, hi_))
    hi_, hj_, hz_ = hi_[order], hj_[order], hz_[order]
    col = hi_ * n[1] + hj_
    # rank of each hit within its column; odd count means a broken mesh
    starts = np.r_[0, np.flatnonzero(np.diff(col)) + 1]
    counts = np.diff(np.r_[starts, len(col)])
    if np.any(counts % 2):
        raise ValueError("odd number of surface crossings: mesh is not closed")
    rank = np.arange(len(col)) - np.repeat(starts, counts)
    k = (hz_ - origin[2]) / h - 0.5  # continuous voxel index of each hit
    enter = rank % 2 == 0
    # solid voxels in a column: ceil(k_in) .. floor(k_out)
    k_in = np.clip(np.ceil(k[enter]).astype(int), 0, n[2])
    k_out = np.clip(np.floor(k[~enter]).astype(int) + 1, 0, n[2])
    delta = np.zeros((n[0], n[1], n[2] + 1), dtype=np.int32)
    np.add.at(delta, (hi_[enter], hj_[enter], k_in), 1)
    np.add.at(delta, (hi_[~enter], hj_[~enter], k_out), -1)
    solid = np.cumsum(delta, axis=2)[:, :, :-1] > 0
    return solid, origin


# -------------------------------------------------------- morphology helpers

def _ball_centres(mask, pitch, r):
    """Voxels of `mask` whose centre is at least r (mm) from the boundary of
    `mask`, i.e. centres of balls of radius r that fit inside it."""
    d = ndimage.distance_transform_edt(mask) * pitch - pitch / 2.0
    return mask & (d >= r - 1e-9)


def _union_of_balls(centres, pitch, r):
    """Voxels within distance r (mm) of any centre voxel."""
    if not centres.any():
        return np.zeros_like(centres)
    return ndimage.distance_transform_edt(~centres) * pitch <= r + 1e-9


def open_by_ball(mask, pitch, r):
    """Morphological opening of `mask` by a ball of radius r (mm): the union of
    all balls of radius r contained in it."""
    return _union_of_balls(_ball_centres(mask, pitch, r), pitch, r) & mask


# --------------------------------------------------------------- g_thin (3.4)

def thick_region(solid, pitch, t_min, levels=4):
    """Voxels with local thickness delta(x) >= t_min (eq. 3.4).

    delta(x) is the diameter of the largest inscribed ball containing x. x is
    thick if some voxel centre c with inscribed radius d(c) >= r = t_min/2 has
    |x - c| <= d(c). In the continuum this is the opening of Omega by a ball
    of radius r. On the lattice, using radius r for every centre biases g_thin
    upward, because lattice centres lie up to one voxel inside the true centre
    locus and their balls stop short of edges and corners. Each centre
    therefore gets its own radius d(c), rounded down to one of `levels` + 1
    values r, r + h/levels, ..., r + h. Larger balls add nothing, because each
    contains an inscribed ball of radius r + h through the same point.
    """
    solid = np.asarray(solid, dtype=bool)
    r = t_min / 2.0
    d = ndimage.distance_transform_edt(solid) * pitch - pitch / 2.0
    thick = np.zeros_like(solid)
    for j in range(levels + 1):
        rho = r + j * pitch / levels
        thick |= _union_of_balls(solid & (d >= rho - 1e-9), pitch, rho)
    return thick & solid


def thin_fraction_from_voxels(solid, pitch, t_min, levels=4):
    """g_thin = V{x in Omega : delta(x) < t_min} / V(Omega), eq. 3.4.

    Convex edges and corners count as thin: this is the literal eq. 3.4. The
    solid needs at least one empty voxel on every side.
    """
    solid = np.asarray(solid, dtype=bool)
    thick = thick_region(solid, pitch, t_min, levels)
    return float((solid & ~thick).sum() / solid.sum())


def thin_feature_fraction(mesh, t_min, pitch=0.05, levels=4):
    """g_thin of a mesh, computed on a voxelised copy at `pitch` (mm)."""
    solid, _ = voxelize(mesh, pitch)
    return thin_fraction_from_voxels(solid, pitch, t_min, levels)


# ---------------------------------------------------------------- g_cav (3.5)

def cavity_fraction_from_voxels(solid, pitch, d_esc=None):
    """g_cav, eq. 3.5, and the gate 1[g_cav > 0].

    d_esc=None: the trapped voids are the bounded components of the void
    (complement of Omega), i.e. fully enclosed cavities.

    d_esc given: powder escapes only through openings at least d_esc wide.
    The void is opened by a ball of diameter d_esc. The escape region E is the
    part of that opening connected to the outside. A component of (void \\ E)
    counts as trapped if it contains a ball of diameter d_esc (meets the
    opening), so slivers in exterior concave corners do not count. Trapped
    volume includes the narrow vents leading to a trapped chamber. Cavities
    smaller than d_esc are not counted in this mode.

    Returns (g_cav, gate).
    """
    solid = np.asarray(solid, dtype=bool)
    r = 0.0 if d_esc is None else d_esc / 2.0
    pad = int(np.ceil(r / pitch)) + 2
    void = np.pad(~solid, pad, constant_values=True)

    opened = void if d_esc is None else open_by_ball(void, pitch, r)
    lab, _ = ndimage.label(opened)
    border = np.unique(np.concatenate([
        lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
        lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    escape = np.isin(lab, border[border > 0])

    rest, _ = ndimage.label(void & ~escape)
    trapped_ids = np.unique(rest[opened & (rest > 0)])
    trapped = np.isin(rest, trapped_ids[trapped_ids > 0])

    g = float(trapped.sum() / solid.sum())
    return g, g > 0


def cavity_fraction(mesh, pitch=0.1, d_esc=None):
    """g_cav of a mesh, computed on a voxelised copy at `pitch` (mm)."""
    solid, _ = voxelize(mesh, pitch)
    return cavity_fraction_from_voxels(solid, pitch, d_esc)
