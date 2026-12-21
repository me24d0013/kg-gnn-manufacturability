"""Face adjacency graphs of parametric LPBF test parts (study guide §5.2.1).

Generates parametric B-rep test parts with CadQuery, turns each into its face
adjacency graph G = (V_F, E_F) (one node per B-rep face, one edge per shared
B-rep edge), computes the Exercise 1 geometry metrics (g_oh eq. 3.2, g_thin
eq. 3.4, g_cav eq. 3.5) and a hidden synthetic build outcome, and saves
everything as a PyTorch Geometric InMemoryDataset.

Parts and design families
-------------------------
Five feature types, each a block on the build plate (z = 0, b = +z, mm):

    ledge      wedge ledge on the +y face, underside at alpha deg from horizontal
    thin_wall  1-3 vertical walls of thickness t on top of a block
    hole       1-2 through holes of diameter d, horizontal (along y) or vertical
    channel    internal channel of diameter d along x with 0, 1 or 2 open ends
    fillet     bracket: horizontal arm (a 0-deg overhang) with a concave fillet
               of radius r_f under it

The parts are grouped in design families (study guide §6.2.2): a family fixes
the feature type and the base block (size and the nuisance vertical-edge fillet
r_v), and its variants vary the feature parameters, the primary one stratified
over its range. The default is 50 families x 6 variants = 300 parts, so later
evaluation can hold out whole families (§5.9, §6).

Graph features
--------------
Node x (NODE_FEATURES): surface type one-hot (plane, cylinder, cone, sphere,
torus, freeform), area (mm^2), area-weighted mean normal z-component n_z,
overhang flag, overhang area fraction of the face, height of the face centroid
above the plate (mm). A tessellated triangle is overhanging as in eq. 3.2:
n.b < -cos(alpha_crit) and its centroid more than eps above the plate. The flag
is 1 if any part of the face overhangs, so the top of a horizontal hole counts.

Edge edge_attr (EDGE_FEATURES): convexity one-hot (convex, concave, smooth),
interior dihedral angle in degrees (90 = box edge, 270 = inside corner,
180 = tangent/smooth), edge length (mm). Each B-rep edge gives both directions.
Seam edges (a face meeting itself) are skipped.

Leakage (study guide §5.5)
--------------------------
The hidden outcome is a function of the part parameters plus noise, never of
the metrics or of any UMI. The Exercise 1 metrics are stored as the separate
graph attribute ``metrics`` and not in x, so a GNN can be trained with or
without them. No UMI is computed here: it must be calibrated inside the
training folds. ``z_true`` (noise-free latent risk) is kept in the params table
for analysis only and is not stored on the graphs.

    python src/part_graphs.py --seed 20261221 --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FEATURE_TYPES = ("ledge", "thin_wall", "hole", "channel", "fillet")
SURFACE_TYPES = ("plane", "cylinder", "cone", "sphere", "torus", "freeform")
NODE_FEATURES = tuple(f"is_{s}" for s in SURFACE_TYPES) + (
    "area", "mean_nz", "overhang_flag", "overhang_frac", "height")
EDGE_FEATURES = ("convex", "concave", "smooth", "dihedral_deg", "length")
METRIC_NAMES = ("g_oh", "g_thin", "g_cav", "cav_gate")

DEFAULT_SEED = 20261221
ALPHA_CRIT = 45.0      # deg, critical overhang angle
EPS_PLATE = 1e-3       # mm, build-plate tolerance of eq. 3.2
T_MIN = 0.4            # mm, minimum printable thickness for g_thin (§2.6)
SMOOTH_TOL_DEG = 2.0   # normals closer than this across an edge -> smooth
TESS_TOL = 0.02        # mm, linear tessellation tolerance
TESS_ANG = 0.15        # rad, angular tessellation tolerance

# Hidden ground truth: latent risk z (higher = worse), outcome y = exp(-(z + e)),
# e ~ N(0, NOISE_SD^2), failure if z + e > FAIL_THRESHOLD. Coefficients:
TRUTH = {
    "oh_amp": 1.2, "oh_alpha0": 45.0, "oh_scale": 6.0, "oh_w_ref": 5.0,
    "thin_amp": 1.0, "thin_t0": 0.45, "thin_scale": 0.08,
    "slender_amp": 0.5, "slender_r0": 25.0, "slender_scale": 5.0, "wall_count": 0.05,
    "hole_droop_amp": 0.9, "hole_droop_d0": 7.0, "hole_droop_scale": 0.8,
    "hole_close_amp": 0.6, "hole_close_d0": 1.0, "hole_close_scale": 0.15,
    "ch_closed": 1.0,
    "ch_blind_amp": 0.5, "ch_blind_d0": 3.0, "ch_blind_scale": 0.5,
    "ch_open_amp": 0.25, "ch_open_d0": 2.0, "ch_open_scale": 0.4,
    "ch_droop_amp": 0.3, "ch_droop_d0": 5.0, "ch_droop_scale": 0.4,
    "arm_amp": 1.1, "arm_fillet_relief": 0.7, "arm_l0": 6.0, "arm_scale": 1.5,
    "sharp_amp": 0.35, "sharp_r0": 0.8, "sharp_scale": 0.25,
    "heat_per_20mm": 0.15,
}
NOISE_SD = 0.08
FAIL_THRESHOLD = 0.7


# ------------------------------------------------------------ sampling

def _sig(u):
    return 1.0 / (1.0 + math.exp(-u))


def sample_family(rng, family_id, n_variants=6):
    """Parameters of the n_variants parts of one design family.

    The feature type cycles through FEATURE_TYPES with family_id. The base block
    (lx, ly, lz) and the nuisance vertical-edge fillet r_v are shared by the
    family; the primary feature parameter is stratified over its range (one
    variant per stratum, in random order). Units mm and deg.
    """
    ftype = FEATURE_TYPES[family_id % len(FEATURE_TYPES)]
    lx = float(rng.uniform(14, 22))
    r_v = float(rng.uniform(0.5, 2.0)) if rng.random() < 0.4 else 0.0
    if ftype == "thin_wall":
        ly, lz = rng.uniform(10, 18), rng.uniform(4, 8)
    elif ftype == "hole":
        ly, lz = rng.uniform(14, 20), rng.uniform(14, 20)
    else:
        ly, lz = rng.uniform(10, 18), rng.uniform(8, 16)
    base = dict(feature_type=ftype, family_id=family_id, lx=lx, ly=float(ly),
                lz=float(lz), r_v=r_v)
    u = (rng.permutation(n_variants) + rng.random(n_variants)) / n_variants
    out = []
    for k in range(n_variants):
        p = dict(base, variant=k, part_id=f"F{family_id:03d}_V{k}")
        p.update(_sample_feature(rng, ftype, base, float(u[k])))
        out.append(p)
    return out


def _sample_feature(rng, ftype, base, u):
    lx, ly, lz, r_v = base["lx"], base["ly"], base["lz"], base["r_v"]
    if ftype == "ledge":
        alpha = 10.0 + 60.0 * u
        tip = float(rng.uniform(0.5, 2.0))
        w = float(rng.uniform(3.0, 7.0))
        w = min(w, (lz - 1.0 - tip) / math.tan(math.radians(alpha)))
        return dict(alpha=alpha, w=w, tip=tip)
    if ftype == "thin_wall":
        n = int(rng.integers(1, 4))
        return dict(t=0.2 + 1.8 * u, h=float(rng.uniform(4.0, 16.0)), n_walls=n)
    if ftype == "hole":
        axis = "horizontal" if rng.random() < 0.6 else "vertical"
        d = 1.0 + 10.0 * u
        span = ly if axis == "vertical" else min(ly, lz)
        d = min(d, span - 3.0, lx - 3.0 - 2 * r_v)
        n = int(rng.integers(1, 3))
        if n * (d + 3.0) > lx - 2 * r_v:
            n = 1
        return dict(d=d, axis=axis, n_holes=n)
    if ftype == "channel":
        d = min(1.0 + 5.0 * u, min(ly, lz) - 3.0 - 2 * r_v)
        return dict(d=d, open_ends=int(rng.integers(0, 3)))
    if ftype == "fillet":
        la = 3.0 + 12.0 * u
        ta = float(rng.uniform(1.5, 4.0))
        r_f = 0.0 if rng.random() < 0.2 else float(rng.uniform(0.3, 4.0))
        r_f = min(r_f, la - 0.5, lz - ta - 0.5)
        return dict(la=la, ta=ta, r_f=r_f)
    raise ValueError(ftype)


def sample_parts(seed=DEFAULT_SEED, n_families=50, n_variants=6, rng=None):
    """All part parameter dicts. Drawn from `rng` if given (generate() goes on
    to draw the outcome noise from it), else from default_rng(seed)."""
    rng = np.random.default_rng(seed) if rng is None else rng
    parts = []
    for f in range(n_families):
        parts += sample_family(rng, f, n_variants)
    return parts


def part_height(p):
    """Total part height H above the plate (mm)."""
    if p["feature_type"] == "thin_wall":
        return p["lz"] + p["h"]
    return p["lz"]


def latent_risk(p, truth=TRUTH):
    """Noise-free hidden risk z(p) of one part from its parameters (higher = worse).

    Terms by feature type (sigma = logistic):
      ledge     oh_amp sigma((alpha0 - alpha)/s) min(w/w_ref, 1.4)
      thin_wall thin_amp sigma((t0 - t)/s) + slender_amp sigma((h/t - r0)/s)
                + wall_count (n_walls - 1)
      hole      horizontal only: droop sigma((d - d0)/s); all: closing sigma((d0 - d)/s)
      channel   closed: ch_closed; one open end: blind sigma((d0 - d)/s);
                two: open sigma((d0 - d)/s); all: droop sigma((d - d0)/s)
      fillet    arm_amp sigma((la - relief r_f - l0)/s) + sharp sigma((r0 - r_f)/s)
    plus heat accumulation heat_per_20mm H/20 for every part. r_v has no effect.
    """
    t = truth
    f = p["feature_type"]
    z = t["heat_per_20mm"] * part_height(p) / 20.0
    if f == "ledge":
        z += (t["oh_amp"] * _sig((t["oh_alpha0"] - p["alpha"]) / t["oh_scale"])
              * min(p["w"] / t["oh_w_ref"], 1.4))
    elif f == "thin_wall":
        z += t["thin_amp"] * _sig((t["thin_t0"] - p["t"]) / t["thin_scale"])
        z += t["slender_amp"] * _sig((p["h"] / p["t"] - t["slender_r0"]) / t["slender_scale"])
        z += t["wall_count"] * (p["n_walls"] - 1)
    elif f == "hole":
        if p["axis"] == "horizontal":
            z += t["hole_droop_amp"] * _sig((p["d"] - t["hole_droop_d0"]) / t["hole_droop_scale"])
        z += t["hole_close_amp"] * _sig((t["hole_close_d0"] - p["d"]) / t["hole_close_scale"])
    elif f == "channel":
        d, k = p["d"], p["open_ends"]
        if k == 0:
            z += t["ch_closed"]
        elif k == 1:
            z += t["ch_blind_amp"] * _sig((t["ch_blind_d0"] - d) / t["ch_blind_scale"])
        else:
            z += t["ch_open_amp"] * _sig((t["ch_open_d0"] - d) / t["ch_open_scale"])
        z += t["ch_droop_amp"] * _sig((d - t["ch_droop_d0"]) / t["ch_droop_scale"])
    elif f == "fillet":
        z += t["arm_amp"] * _sig((p["la"] - t["arm_fillet_relief"] * p["r_f"] - t["arm_l0"])
                                 / t["arm_scale"])
        z += t["sharp_amp"] * _sig((t["sharp_r0"] - p["r_f"]) / t["sharp_scale"])
    else:
        raise ValueError(f)
    return float(z)


def hidden_outcomes(parts, rng, noise_sd=NOISE_SD, fail_threshold=FAIL_THRESHOLD):
    """Hidden build outcomes from the part parameters.

    Returns arrays (z_true, noise, y, y_fail): y = exp(-(z_true + noise)) in
    (0, ~1.2], higher is better; y_fail = 1[z_true + noise > fail_threshold].
    """
    z = np.array([latent_risk(p) for p in parts])
    e = rng.normal(0.0, noise_sd, size=len(parts))
    zo = z + e
    return z, e, np.exp(-zo), (zo > fail_threshold).astype(int)


# ------------------------------------------------------------ CAD

def build_part(p):
    """CadQuery solid of the part with parameters p (on z = 0, mm)."""
    import cadquery as cq

    lx, ly, lz, r_v = p["lx"], p["ly"], p["lz"], p["r_v"]
    wp = cq.Workplane("XY").box(lx, ly, lz, centered=False)
    if r_v > 0:
        wp = wp.edges("|Z").fillet(r_v)
    x0, x1 = r_v + 1.0, lx - r_v - 1.0   # feature x-range on the flat part of a side
    f = p["feature_type"]
    if f == "ledge":
        drop = p["w"] * math.tan(math.radians(p["alpha"]))
        pts = [(ly, lz - p["tip"] - drop), (ly + p["w"], lz - p["tip"]),
               (ly + p["w"], lz), (ly, lz)]
        ledge = cq.Workplane("YZ", origin=(x0, 0, 0)).polyline(pts).close().extrude(x1 - x0)
        wp = wp.union(ledge)
    elif f == "thin_wall":
        n, t = p["n_walls"], p["t"]
        for i in range(n):
            xc = lx * (i + 1) / (n + 1)
            wall = (cq.Workplane("XY").box(t, ly - 2.0, p["h"], centered=False)
                    .translate((xc - t / 2, 1.0, lz)))
            wp = wp.union(wall)
    elif f == "hole":
        n, r = p["n_holes"], p["d"] / 2
        for i in range(n):
            xc = lx * (i + 1) / (n + 1)
            if p["axis"] == "horizontal":
                cyl = cq.Solid.makeCylinder(r, ly + 2, cq.Vector(xc, -1, lz / 2), cq.Vector(0, 1, 0))
            else:
                cyl = cq.Solid.makeCylinder(r, lz + 2, cq.Vector(xc, ly / 2, -1), cq.Vector(0, 0, 1))
            wp = wp.cut(cyl)
    elif f == "channel":
        e = 2.0  # wall thickness at a sealed end
        k = p["open_ends"]
        xa = -1.0 if k >= 1 else e
        xb = lx + 1.0 if k == 2 else lx - e
        cyl = cq.Solid.makeCylinder(p["d"] / 2, xb - xa, cq.Vector(xa, ly / 2, lz / 2),
                                    cq.Vector(1, 0, 0))
        wp = wp.cut(cyl)
    elif f == "fillet":
        arm = (cq.Workplane("XY").box(x1 - x0, p["la"], p["ta"], centered=False)
               .translate((x0, ly, lz - p["ta"])))
        wp = wp.union(arm)
        if p["r_f"] > 0:
            wp = (wp.edges(cq.selectors.NearestToPointSelector(((x0 + x1) / 2, ly, lz - p["ta"])))
                  .fillet(p["r_f"]))
    else:
        raise ValueError(f)
    solid = wp.val()
    if not solid.isValid():
        raise ValueError(f"invalid solid for {p.get('part_id')}")
    return solid


# ------------------------------------------------------------ B-rep graph

def surface_type(face):
    """Index into SURFACE_TYPES of a CadQuery face's geometry."""
    g = face.geomType().lower()
    return SURFACE_TYPES.index(g) if g in SURFACE_TYPES[:-1] else len(SURFACE_TYPES) - 1


def _triangulate(shape, tol=TESS_TOL, ang=TESS_ANG):
    from OCP.BRepMesh import BRepMesh_IncrementalMesh

    BRepMesh_IncrementalMesh(shape.wrapped, tol, False, ang, True)


def _face_mesh(face_shape):
    """(vertices (n,3), triangles (m,3)) of a meshed face, triangles ordered so
    their normals point out of the solid."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(TopoDS.Face_s(face_shape), loc)
    if tri is None:
        raise ValueError("face has no triangulation")
    trsf = loc.Transformation()
    V = np.empty((tri.NbNodes(), 3))
    for i in range(tri.NbNodes()):
        q = tri.Node(i + 1).Transformed(trsf)
        V[i] = (q.X(), q.Y(), q.Z())
    T = np.array([tri.Triangle(i + 1).Get() for i in range(tri.NbTriangles())], dtype=int) - 1
    if face_shape.Orientation() == TopAbs_REVERSED:
        T = T[:, ::-1]
    return V, T


def _tri_terms(V, T):
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    cr = np.cross(b - a, c - a)
    nrm = np.linalg.norm(cr, axis=1)
    area = nrm / 2
    n = cr / np.where(nrm > 0, nrm, 1.0)[:, None]
    return area, n, (a + b + c) / 3


def edge_convexity(edge_in_f1, f1, f2, smooth_tol_deg=SMOOTH_TOL_DEG):
    """(kind, dihedral_deg) of a B-rep edge shared by faces f1 and f2.

    `edge_in_f1` is the edge as explored from the oriented face f1, so its
    orientation is that of the coedge on f1 and the material of f1 lies to the
    left of the tangent t seen from outside. With outward normals n1, n2 at the
    edge midpoint, the edge is convex if (n1 x n2) . t > 0. theta = angle(n1, n2);
    the interior dihedral angle is 180 - theta (convex), 180 + theta (concave),
    180 (smooth, theta < smooth_tol_deg). kind: 0 convex, 1 concave, 2 smooth.
    """
    import cadquery as cq
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_REVERSED

    crv = BRepAdaptor_Curve(edge_in_f1)
    t_mid = 0.5 * (crv.FirstParameter() + crv.LastParameter())
    p, v = gp_Pnt(), gp_Vec()
    crv.D1(t_mid, p, v)
    tan = np.array([v.X(), v.Y(), v.Z()])
    if edge_in_f1.Orientation() == TopAbs_REVERSED:
        tan = -tan
    tan /= np.linalg.norm(tan)
    P = cq.Vector(p.X(), p.Y(), p.Z())
    n1 = np.array(cq.Face(f1).normalAt(P).toTuple())
    n2 = np.array(cq.Face(f2).normalAt(P).toTuple())
    theta = math.degrees(math.acos(float(np.clip(n1 @ n2, -1.0, 1.0))))
    if theta < smooth_tol_deg:
        return 2, 180.0
    if np.cross(n1, n2) @ tan > 0:
        return 0, 180.0 - theta
    return 1, 180.0 + theta


def face_adjacency_graph(solid, alpha_crit_deg=ALPHA_CRIT, eps=EPS_PLATE):
    """Face adjacency graph of a CadQuery solid, b = +z.

    Returns a dict of numpy arrays: x (F, len(NODE_FEATURES)), pos (F, 3) face
    centroids, edge_index (2, 2E), edge_attr (2E, len(EDGE_FEATURES)), and the
    closed triangle mesh (vertices, faces) used for the metrics.
    """
    import cadquery as cq
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS

    _triangulate(solid)
    fmap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(solid.wrapped, TopAbs_FACE, fmap)
    F = fmap.Size()
    faces = [fmap.FindKey(i + 1) for i in range(F)]

    meshes = [_face_mesh(f) for f in faces]
    z_plate = min(V[:, 2].min() for V, _ in meshes)
    cos_c = math.cos(math.radians(alpha_crit_deg))
    x = np.zeros((F, len(NODE_FEATURES)))
    pos = np.zeros((F, 3))
    for i, (f, (V, T)) in enumerate(zip(faces, meshes)):
        cf = cq.Face(f)
        area, n, cen = _tri_terms(V, T)
        oh = (n[:, 2] < -cos_c) & (cen[:, 2] > z_plate + eps)
        A = area.sum()
        a_oh = area[oh].sum()
        c = cf.Center()
        x[i, surface_type(cf)] = 1.0
        x[i, 6] = cf.Area()
        x[i, 7] = float(area @ n[:, 2] / A)
        x[i, 8] = float(a_oh > 0)
        x[i, 9] = float(a_oh / A)
        x[i, 10] = c.z - z_plate
        pos[i] = c.toTuple()

    # edges: explore each face's coedges; an edge met from two distinct faces is a graph edge
    seen = {}
    src, dst, attr = [], [], []
    for i, f in enumerate(faces):
        ex = TopExp_Explorer(f, TopAbs_EDGE)
        while ex.More():
            e = TopoDS.Edge_s(ex.Current())
            ex.Next()
            if BRep_Tool.Degenerated_s(e):
                continue
            key = hash(e)
            bucket = seen.setdefault(key, [])
            match = next((b for b in bucket if b[0].IsSame(e)), None)
            if match is None:
                bucket.append([e, i])
                continue
            j = match[1]
            if j == i:  # seam edge: the face meets itself
                continue
            kind, dihedral = edge_convexity(match[0], faces[j], faces[i])
            length = cq.Edge(e).Length()
            onehot = [0.0, 0.0, 0.0]
            onehot[kind] = 1.0
            row = onehot + [dihedral, length]
            src += [j, i]
            dst += [i, j]
            attr += [row, row]
    V = np.vstack([m[0] for m in meshes])
    offs = np.cumsum([0] + [len(m[0]) for m in meshes[:-1]])
    T = np.vstack([m[1] + o for m, o in zip(meshes, offs)])
    return dict(x=x, pos=pos,
                edge_index=np.array([src, dst], dtype=np.int64).reshape(2, -1),
                edge_attr=np.array(attr, dtype=float).reshape(-1, len(EDGE_FEATURES)),
                vertices=V, faces=T)


def closed_mesh(vertices, faces):
    """trimesh of the stitched face triangulations; raises if not watertight."""
    import trimesh

    m = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    if not m.is_watertight:
        raise ValueError("tessellated part is not watertight")
    return m


def geometry_metrics(mesh, pitch=0.1, t_min=T_MIN):
    """Exercise 1 metrics (g_oh, g_thin, g_cav, cav_gate) of a closed mesh.

    g_oh on the mesh (eq. 3.2, b = +z, 45 deg); g_thin (eq. 3.4) and g_cav with
    its gate (eq. 3.5, fully enclosed voids) on one voxelisation at `pitch` mm.
    """
    import metrics

    g_oh = metrics.overhang_fraction(mesh, alpha_crit_deg=ALPHA_CRIT, eps=EPS_PLATE)
    solid, _ = metrics.voxelize(mesh, pitch)
    g_thin = metrics.thin_fraction_from_voxels(solid, pitch, t_min)
    g_cav, gate = metrics.cavity_fraction_from_voxels(solid, pitch)
    return np.array([g_oh, g_thin, g_cav, float(gate)])


def process_part(p, pitch=0.1, step_dir=None):
    """Build one part, its graph arrays and its metrics. Runs in a worker."""
    solid = build_part(p)
    g = face_adjacency_graph(solid)
    mesh = closed_mesh(g.pop("vertices"), g.pop("faces"))
    g["metrics"] = geometry_metrics(mesh, pitch)
    g["volume"] = float(solid.Volume())
    if step_dir is not None:
        solid.exportStep(str(Path(step_dir) / f"{p['part_id']}.step"))
    return g


def _process_star(args):
    return process_part(*args)


# ------------------------------------------------------------ dataset

PARAM_COLUMNS = ("part_id", "family_id", "variant", "feature_type", "lx", "ly", "lz", "r_v",
                 "alpha", "w", "tip", "t", "h", "n_walls", "d", "axis", "n_holes",
                 "open_ends", "la", "ta", "r_f")


def to_data(g, p, y, y_fail, seed):
    """PyG Data of one part. Graph-level tensors have a leading dim of 1."""
    import torch
    from pyg_compat import torch_geometric

    f32 = torch.float32
    return torch_geometric.data.Data(
        x=torch.tensor(g["x"], dtype=f32),
        pos=torch.tensor(g["pos"], dtype=f32),
        edge_index=torch.tensor(g["edge_index"], dtype=torch.long),
        edge_attr=torch.tensor(g["edge_attr"], dtype=f32),
        y=torch.tensor([[y]], dtype=f32),
        y_fail=torch.tensor([y_fail], dtype=torch.long),
        metrics=torch.tensor(g["metrics"][None, :], dtype=f32),
        family_id=torch.tensor([p["family_id"]], dtype=torch.long),
        feature_type=torch.tensor([FEATURE_TYPES.index(p["feature_type"])], dtype=torch.long),
        seed=torch.tensor([seed], dtype=torch.long),
        part_id=p["part_id"],
    )


def generate(seed=DEFAULT_SEED, n_families=50, n_variants=6, pitch=0.1, workers=1,
             step_dir=None):
    """Sample, build and label all parts.

    Returns (data_list, rows, graphs): PyG Data objects, one dict per part
    (parameters, metrics, graph sizes, hidden truth), and the raw graph arrays.
    """
    rng = np.random.default_rng(seed)
    parts = sample_parts(n_families=n_families, n_variants=n_variants, rng=rng)
    z, e, y, y_fail = hidden_outcomes(parts, rng)
    if step_dir is not None:
        Path(step_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(p, pitch, step_dir) for p in parts]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            graphs = list(ex.map(_process_star, jobs, chunksize=2))
    else:
        graphs = [_process_star(j) for j in jobs]
    data_list, rows = [], []
    for k, (p, g) in enumerate(zip(parts, graphs)):
        data_list.append(to_data(g, p, y[k], y_fail[k], seed))
        row = {c: p.get(c, "") for c in PARAM_COLUMNS}
        row.update(dict(zip(METRIC_NAMES, g["metrics"].tolist())))
        row.update(n_faces=len(g["x"]), n_edges=g["edge_index"].shape[1] // 2,
                   volume=g["volume"], z_true=z[k], noise=e[k], y=y[k], y_fail=int(y_fail[k]),
                   seed=seed)
        rows.append(row)
    return data_list, rows, graphs


def _dataset_class():
    from pyg_compat import torch_geometric

    class PartGraphDataset(torch_geometric.data.InMemoryDataset):
        """Face adjacency graphs of the parametric LPBF test parts.

        PartGraphDataset(root, seed, n_families, n_variants) loads
        root/processed/part_graphs_seed{seed}_n{N}.pt, generating it (single
        process) if missing. Use the CLI to generate with several workers.
        """

        def __init__(self, root, seed=DEFAULT_SEED, n_families=50, n_variants=6,
                     pitch=0.1, transform=None, pre_transform=None):
            self.seed, self.n_families, self.n_variants = seed, n_families, n_variants
            self.pitch = pitch
            super().__init__(str(root), transform, pre_transform)
            self.load(self.processed_paths[0])

        @property
        def raw_file_names(self):
            return []

        @property
        def processed_file_names(self):
            return [dataset_filename(self.seed, self.n_families * self.n_variants)]

        def download(self):
            pass

        def process(self):
            data_list, _, _ = generate(self.seed, self.n_families, self.n_variants, self.pitch)
            self.save(data_list, self.processed_paths[0])

    return PartGraphDataset


def dataset_filename(seed, n):
    return f"part_graphs_seed{seed}_n{n}.pt"


def __getattr__(name):  # lazy, so importing this module does not import PyG
    if name == "PartGraphDataset":
        return _dataset_class()
    raise AttributeError(name)


# ------------------------------------------------------------ plotting

SERIES = ("#257de0", "#f47230", "#00b894")   # convex, concave, smooth
OVERHANG_COLOR = "#6a4ce2"
MARKERS = {"plane": "o", "cylinder": "s", "cone": "v", "sphere": "P", "torus": "D",
           "freeform": "X"}


def pick_examples(rows):
    """Indices of three illustrative parts: the lowest-angle ledge, a sealed
    channel and a filleted bracket."""
    led = [i for i, r in enumerate(rows) if r["feature_type"] == "ledge"]
    ch = [i for i, r in enumerate(rows) if r["feature_type"] == "channel" and r["open_ends"] == 0]
    fi = [i for i, r in enumerate(rows) if r["feature_type"] == "fillet" and r["r_f"] > 1.0]
    return [min(led, key=lambda i: rows[i]["alpha"]), ch[0], fi[0]]


def plot_examples(parts, graphs, path):
    """Three face adjacency graphs drawn over their translucent parts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    fig = plt.figure(figsize=(15, 5.6))
    present = set()
    for k, (p, g) in enumerate(zip(parts, graphs)):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        V, T = g["vertices"], g["faces"]
        ax.add_collection3d(Poly3DCollection(V[T], facecolor="#c8c8c8", edgecolor="none",
                                             alpha=0.22))
        m = closed_mesh(V, T)
        sharp = m.face_adjacency_edges[m.face_adjacency_angles > np.radians(20)]
        ax.add_collection3d(Line3DCollection(m.vertices[sharp], colors="#8a8a8a",
                                             linewidths=0.6))
        present |= {SURFACE_TYPES[s] for s in np.flatnonzero(g["x"][:, :6].any(0))}
        pos, ei, ea = g["pos"], g["edge_index"], g["edge_attr"]
        one_way = ei[0] < ei[1]
        for kind in range(3):
            sel = one_way & (ea[:, kind] == 1)
            if not sel.any():
                continue
            segs = np.stack([pos[ei[0, sel]], pos[ei[1, sel]]], axis=1)
            ax.add_collection3d(Line3DCollection(segs, colors=SERIES[kind], linewidths=1.6))
        x = g["x"]
        for s, name in enumerate(SURFACE_TYPES):
            for flag in (0, 1):
                sel = (x[:, s] == 1) & (x[:, 8] == flag)
                if sel.any():
                    ax.scatter(*pos[sel].T, marker=MARKERS[name], s=46 if flag else 30,
                               c=OVERHANG_COLOR if flag else "white",
                               edgecolors="#191919", linewidths=0.8, depthshade=False)
        lo, hi = V.min(0), V.max(0)
        mid, r = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(mid[0] - r, mid[0] + r)
        ax.set_ylim(mid[1] - r, mid[1] + r)
        ax.set_zlim(0, 2 * r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=22, azim=-58)
        ax.set_xlabel("x (mm)", color="#666666")
        ax.set_ylabel("y (mm)", color="#666666")
        ax.set_zlabel("z (mm)", color="#666666")
        ax.tick_params(colors="#666666", labelsize=7)
        ax.set_title(_example_title(p, g), fontsize=10, color="#191919")
    handles = [Line2D([], [], color=SERIES[0], lw=2, label="convex edge"),
               Line2D([], [], color=SERIES[1], lw=2, label="concave edge"),
               Line2D([], [], color=SERIES[2], lw=2, label="smooth edge"),
               Line2D([], [], color="#8a8a8a", lw=0.8, label="part outline")]
    handles += [Line2D([], [], ls="", marker=MARKERS[n], mfc="white", mec="#191919",
                       label=f"{n} face") for n in SURFACE_TYPES if n in present]
    handles.append(Line2D([], [], ls="", marker="o", mfc=OVERHANG_COLOR, mec="#191919",
                          label="overhang face (b = +z, 45°)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=9)
    fig.suptitle("Face adjacency graphs: nodes at face centroids, edges = shared B-rep edges",
                 fontsize=12, color="#191919")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _example_title(p, g):
    n, m = len(g["x"]), g["edge_index"].shape[1] // 2
    f = p["feature_type"]
    if f == "ledge":
        s = f"ledge, alpha = {p['alpha']:.0f}°"
    elif f == "channel":
        s = f"channel d = {p['d']:.1f} mm, {p['open_ends']} open ends"
    elif f == "fillet":
        s = f"bracket arm {p['la']:.1f} mm, fillet r = {p['r_f']:.1f} mm"
    else:
        s = f
    return f"{p['part_id']}: {s}\n{n} faces, {m} edges"


def read_params_csv(path):
    """Rows of part_graphs_params.csv with numbers parsed back to int/float."""
    import csv

    def parse(v):
        for typ in (int, float):
            try:
                return typ(v)
            except ValueError:
                pass
        return v

    with Path(path).open(newline="") as fh:
        return [{k: parse(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def plot_from_rows(rows, outdir):
    """Rebuild the three example parts from their parameters and plot them."""
    idx = pick_examples(rows)
    graphs = [face_adjacency_graph(build_part({k: v for k, v in rows[i].items() if v != ""}))
              for i in idx]
    path = Path(outdir) / "fig" / "part_graphs_examples.png"
    plot_examples([rows[i] for i in idx], graphs, path)
    return path


# ------------------------------------------------------------ CLI

def main(argv=None):
    import csv

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--families", type=int, default=50)
    ap.add_argument("--variants", type=int, default=6)
    ap.add_argument("--pitch", type=float, default=0.1, help="voxel size for g_thin, g_cav, mm")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--outdir", type=Path, default=Path("out"))
    ap.add_argument("--no-step", action="store_true", help="do not export STEP files")
    ap.add_argument("--plot-only", action="store_true",
                    help="only redraw the figure from out/tables/part_graphs_params.csv")
    args = ap.parse_args(argv)
    if args.plot_only:
        rows = read_params_csv(args.outdir / "tables" / "part_graphs_params.csv")
        print(f"wrote {plot_from_rows(rows, args.outdir)}")
        return

    root = args.outdir / "data" / "part_graphs"
    step_dir = None if args.no_step else root / "step"
    if step_dir is not None and step_dir.exists():
        shutil.rmtree(step_dir)
    t0 = time.time()
    data_list, rows, graphs = generate(args.seed, args.families, args.variants, args.pitch,
                                       args.workers, step_dir)
    print(f"built {len(rows)} parts in {time.time() - t0:.0f} s")

    cls = _dataset_class()
    out_pt = root / "processed" / dataset_filename(args.seed, len(rows))
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    cls.save(data_list, str(out_pt))

    meta = dict(seed=args.seed, n_parts=len(rows), n_families=args.families,
                n_variants=args.variants, pitch_mm=args.pitch, t_min_mm=T_MIN,
                alpha_crit_deg=ALPHA_CRIT, build_direction=[0, 0, 1],
                node_features=NODE_FEATURES, edge_features=EDGE_FEATURES,
                surface_types=SURFACE_TYPES, feature_types=FEATURE_TYPES,
                metrics=METRIC_NAMES, truth=TRUTH, noise_sd=NOISE_SD,
                fail_threshold=FAIL_THRESHOLD,
                outcome="y = exp(-(z_true + noise)), y_fail = 1[z_true + noise > fail_threshold]",
                dataset=str(out_pt.as_posix()))
    (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    tab = args.outdir / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    with (tab / "part_graphs_params.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for ft in FEATURE_TYPES:
        rs = [r for r in rows if r["feature_type"] == ft]
        summary.append(dict(
            feature_type=ft, n_parts=len(rs),
            mean_faces=np.mean([r["n_faces"] for r in rs]),
            mean_edges=np.mean([r["n_edges"] for r in rs]),
            mean_g_oh=np.mean([r["g_oh"] for r in rs]),
            mean_g_thin=np.mean([r["g_thin"] for r in rs]),
            frac_cav_gate=np.mean([r["cav_gate"] for r in rs]),
            mean_y=np.mean([r["y"] for r in rs]),
            frac_fail=np.mean([r["y_fail"] for r in rs])))
    with (tab / "part_graphs_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in s.items()))

    fig_path = plot_from_rows(rows, args.outdir)
    print(f"wrote {out_pt}, {root / 'meta.json'}, {tab / 'part_graphs_params.csv'}, {fig_path}")


if __name__ == "__main__":
    main()
