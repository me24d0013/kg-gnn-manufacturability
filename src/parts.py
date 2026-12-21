"""Synthetic test parts Omega for the geometry metrics (study guide §3.3).

All parts are closed triangle meshes in mm, resting on the build plate z = 0
for b = +z. The installed trimesh has no boolean or polygon-extrusion backend,
so parts are built from hand-triangulated prisms or by concatenating shells.
"""
from __future__ import annotations

import numpy as np
import trimesh

SQRT3 = np.sqrt(3.0)


def prism(polygon, cap_triangles, length, axis="x"):
    """Extrude a simple 2-D polygon (u, v) by `length` along `axis`.

    axis="x": (u, v) -> (y, z), extruded along x.
    axis="y": (u, v) -> (x, z), extruded along y.
    `cap_triangles` triangulates the polygon by vertex index; it must share
    vertices only (no T-junctions) so the result is watertight.
    """
    poly = np.asarray(polygon, dtype=float)
    n = len(poly)
    t0 = np.zeros(n)
    t1 = np.full(n, float(length))
    if axis == "x":
        ring0 = np.column_stack([t0, poly[:, 0], poly[:, 1]])
        ring1 = np.column_stack([t1, poly[:, 0], poly[:, 1]])
    elif axis == "y":
        ring0 = np.column_stack([poly[:, 0], t0, poly[:, 1]])
        ring1 = np.column_stack([poly[:, 0], t1, poly[:, 1]])
    else:
        raise ValueError("axis must be 'x' or 'y'")
    vertices = np.vstack([ring0, ring1])
    faces = []
    for a, b, c in cap_triangles:
        faces.append([a, b, c])
        faces.append([c + n, b + n, a + n])
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, j + n])
        faces.append([i, j + n, i + n])
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces), process=True)
    mesh.fix_normals()
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def cube(L=10.0):
    """Axis-aligned cube [0, L]^3."""
    mesh = trimesh.creation.box(extents=[L, L, L])
    mesh.apply_translation([L / 2, L / 2, L / 2])
    return mesh


def ledge_part(L=10.0, w=5.0, angle_deg=30.0):
    """Cube [0, L]^3 with a wedge ledge on the +y face, flush with the top.

    The ledge sticks out `w` in +y and its underside is inclined `angle_deg`
    from horizontal. Defaults: L = 10, w = 5, 30 deg.
    """
    drop = w * np.tan(np.radians(angle_deg))
    polygon = [(0, 0), (L, 0), (L, L - drop), (L + w, L), (0, L)]
    tris = [(0, 1, 2), (0, 2, 4), (4, 2, 3)]
    return prism(polygon, tris, L, axis="x")


def thin_wall_part(block=(10.0, 10.0, 5.0), wall_t=0.4, wall_h=5.0):
    """Block a x b x c with a thin wall (thickness wall_t in x, full length in y,
    height wall_h) centred on top."""
    a, b, c = block
    x0, x1 = a / 2 - wall_t / 2, a / 2 + wall_t / 2
    polygon = [(0, 0), (a, 0), (a, c), (x1, c), (x1, c + wall_h),
               (x0, c + wall_h), (x0, c), (0, c)]
    tris = [(0, 1, 2), (0, 2, 3), (0, 3, 6), (0, 6, 7), (6, 3, 4), (6, 4, 5)]
    return prism(polygon, tris, b, axis="y")


def cube_with_sealed_sphere(L=10.0, R=3.0, subdivisions=4):
    """Cube [0, L]^3 containing a sealed spherical void of radius R at its centre.

    The void is an inverted icosphere shell, so normals point into the void
    (out of the solid) and the signed volume is V(cube) - V(icosphere).
    """
    outer = cube(L)
    inner = trimesh.creation.icosphere(subdivisions=subdivisions, radius=R)
    inner.apply_translation([L / 2, L / 2, L / 2])
    inner.invert()
    return trimesh.util.concatenate([outer, inner])


def carve_drain(solid, origin, pitch, start, direction, diameter):
    """Voxel-level drain hole: remove a cylinder of `diameter` (mm) starting at
    `start` (mm) and running along `direction` to the edge of the grid.

    Used because the installed trimesh has no boolean backend. Returns a copy.
    """
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    idx = np.indices(solid.shape).reshape(3, -1).T
    p = origin + (idx + 0.5) * pitch - np.asarray(start, float)
    along = p @ d
    radial = np.linalg.norm(p - np.outer(along, d), axis=1)
    hole = ((along >= 0) & (radial <= diameter / 2)).reshape(solid.shape)
    return solid & ~hole
