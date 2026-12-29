"""A base under a model, so that it stands by itself.

    add_base(solid, kind="round") -> (solid, report)

`solid` stands on z = 0 (print_ready.stand_on_bed). The base is as wide as the feet and the
balance need: it covers the whole footprint plus a rim, and its edge lies far enough from the
centre of mass that the part survives being tipped by TIP_DEG. The model sinks into it a little,
only as deep as needed for the two to become one piece. Millimetres.
"""
from __future__ import annotations

import numpy as np

from .print_ready import _footing, fill_voids, pull_apart, stl_defects, to_trimesh

KINDS = ("round", "oval", "square", "outline")
TIP_DEG = 20.0         # the finished part may be tipped this far
FEET_MM = 1.0          # what lies this low counts as standing on the base
MAX_SINK_MM = 1.0      # ... and this is how far the model may sink into it
MAX_SINK_FRAC = 0.03


def _feet(solid, sink):
    """Outline points of everything below `sink`."""
    pts = [np.asarray(p) for z in np.linspace(0.02, 1, 5) * sink for p in solid.slice(float(z)).to_polygons()]
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def _all_down(solid, sink, most):
    """Does every foot (each separate outline a little higher up) reach into the base?"""
    here = solid.slice(sink)
    return all((f ^ here).area() >= min(2.0, 0.3 * f.area()) for f in solid.slice(most).decompose())


def _circle(P):
    """Smallest circle around points: (centre, radius). Bouncing ball method on the hull."""
    c = (P.min(0) + P.max(0)) / 2
    for k in range(1, 2000):
        d = P - c
        i = np.argmax((d ** 2).sum(1))
        c = c + d[i] / (k + 1)
    return c, float(np.linalg.norm(P - c, axis=1).max())


def _ring(kind, feet, com, rim, reach, edge):
    """Outline of the base, pulled in by `edge`, as points in order."""
    import shapely.geometry as G
    # everything the base must cover: the feet with a rim, and a disc under the centre of mass
    need = G.MultiPoint(feet).convex_hull.buffer(rim).union(G.Point(*com).buffer(reach)).convex_hull
    P = np.asarray(need.exterior.coords)
    a = np.linspace(0, 2 * np.pi, 181)[:-1]
    if kind == "outline":
        return np.asarray(need.buffer(-edge, quad_segs=24).exterior.coords)[:-1]
    if kind == "round":
        c, r = _circle(P)
        return c + (r - edge) * np.c_[np.cos(a), np.sin(a)]
    if kind == "oval":                                 # circle in stretched space, along the feet's long side
        box = np.asarray(need.minimum_rotated_rectangle.exterior.coords)
        u, v = box[1] - box[0], box[2] - box[1]
        A = np.array([u, v])
        c, r = _circle(P @ np.linalg.inv(A))
        lu, lv = r * np.linalg.norm(u), r * np.linalg.norm(v)
        return c @ A + (lu - edge) * np.cos(a)[:, None] * u / np.linalg.norm(u) + (lv - edge) * np.sin(a)[:, None] * v / np.linalg.norm(v)
    lo, hi = P.min(0) + edge, P.max(0) - edge          # square, sides along x and y
    c, h = (lo + hi) / 2, float(max(hi - lo)) / 2
    corner = min(2.0, 0.2 * h)
    return np.asarray(G.box(*(c - h + corner), *(c + h - corner)).buffer(corner, quad_segs=12).exterior.coords)[:-1]


def add_base(solid, kind="round", height_mm=None, rim_mm=None):
    """-> (solid standing on z = 0 with a base, report). `report['ok']` is False, and the
    solid comes back untouched, when no sealed single piece came out."""
    import manifold3d as M
    if kind not in KINDS:
        raise ValueError(f"base must be one of {', '.join(KINDS)}")
    m = to_trimesh(solid)
    size, tall = m.extents, float(m.bounds[1][2])
    h = float(height_mm) if height_mm else float(np.clip(0.05 * tall, 2.0, 6.0))
    rim = float(rim_mm) if rim_mm else float(np.clip(0.04 * float(max(size)), 1.5, 6.0))
    com = np.asarray(m.center_mass)
    reach = (com[2] + h) * np.tan(np.radians(TIP_DEG))
    edge = min(1.0, 0.3 * h)                           # bevel around the top
    before = len(solid.decompose())
    rep = dict(ok=False, kind=kind, height_mm=round(h, 2), rim_mm=round(rim, 2), pieces_before=before)
    out = None
    most = min(MAX_SINK_MM, MAX_SINK_FRAC * tall)
    for sink in (0.2, 0.4, 0.7, 1.0):
        sink = min(sink, most)
        feet = _feet(solid, max(sink, min(FEET_MM, most)))
        if len(feet) < 3:
            continue
        low, top = (_ring(kind, feet, com[:2], rim + edge, reach, e) for e in (0.0, edge))
        z = (sink - h, sink - edge, sink)
        base = M.Manifold.hull_points(np.vstack([np.c_[low, np.full(len(low), z[0])], np.c_[low, np.full(len(low), z[1])], np.c_[top, np.full(len(top), z[2])]]))
        out = fill_voids(pull_apart(solid + base))[0].translate([0, 0, h - sink])
        area = float(solid.slice(sink).area())
        rep.update(sink_mm=round(sink, 2), joined_mm2=round(area, 1), width_mm=[round(float(x), 1) for x in np.ptp(low, axis=0)])
        if len(out.decompose()) == 1 and area >= min(40.0, 0.01 * tall * tall) and _all_down(solid, sink, most):
            break
        if sink >= most:
            break
    if out is None:
        rep["note"] = "nothing of the model is low enough to stand on a base"
        return solid, rep
    t = to_trimesh(out)
    foot, tilt = _footing(out, 0.05, np.asarray(t.center_mass))
    d = stl_defects(t.vertices, t.faces)
    rep.update(ok=bool(d["sealed"] and tilt > 0), pieces=len(out.decompose()), tilt_margin_deg=round(tilt, 1),
               foot_area_mm2=round(foot, 1), height_total_mm=round(float(t.bounds[1][2]), 2), lift_mm=round(h - rep["sink_mm"], 3), defects=d)
    return (out if rep["ok"] else solid), rep


def selftest(verbose=True) -> bool:
    """Known answers and controls that must fail. ASCII output."""
    import manifold3d as M
    import trimesh
    from .print_ready import hanging_pieces, to_manifold
    res = []

    def check(name, ok, info=""):
        res.append(bool(ok))
        if verbose:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {info}")

    # a pencil: 8 mm wide, 80 mm tall. Tips over at atan(4 / 40) = 5.7 degrees
    pen = to_manifold(trimesh.creation.cylinder(4, 80, sections=96, transform=trimesh.transformations.translation_matrix([5, -3, 40])))
    alone = _footing(pen, 0.05, np.array([5, -3, 40.0]))[1]
    for kind in KINDS:
        s, r = add_base(pen, kind)
        check(f"{kind}: stands, one piece, sealed", r["ok"] and r["pieces"] == 1 and r["tilt_margin_deg"] >= TIP_DEG - 0.1 and s.bounding_box()[2] == 0, (r["tilt_margin_deg"], r["width_mm"]))
        check(f"{kind}: the pencil above it is unchanged", abs(s.slice(40).area() / pen.slice(40).area() - 1) < 1e-3 and abs(s.bounding_box()[5] - 80 - r["lift_mm"]) < 1e-3, r["lift_mm"])
    check("control: without a base it tips at 5.7 degrees", abs(alone - 5.7) < 0.2, round(alone, 1))
    # a table on two bars of different length: both must reach the base
    fuse = lambda *x: M.Manifold.batch_boolean([to_manifold(y) for y in x], M.OpType.Add)
    a, b, c = (trimesh.creation.box(e) for e in ((30, 6, 20), (30, 6, 19.5), (30, 30, 5)))
    a.apply_translation((0, -12, 10)); b.apply_translation((0, 12, 10.25)); c.apply_translation((0, 0, 21.5))
    s, r = add_base(fuse(a, b, c), "square")
    check("feet of unequal length both stand on it", r["ok"] and r["pieces"] == 1 and s.slice(r["height_mm"] + 0.1).num_contour() == 2 and r["joined_mm2"] > 350, (r["sink_mm"], r["joined_mm2"]))
    b.apply_translation((0, 0, 3))
    s, r = add_base(fuse(a, b, c), "square")
    check("control: a foot 3 mm in the air does not", s.slice(r["height_mm"] + 0.1).num_contour() == 1, r["sink_mm"])
    # two separate blocks become one part; far above the bed nothing can be joined
    p, q = trimesh.creation.box((8, 8, 8)), trimesh.creation.box((8, 8, 8))
    p.apply_translation((0, 0, 4)); q.apply_translation((14, 0, 4))
    s, r = add_base(to_manifold(trimesh.util.concatenate([p, q])), "oval")
    check("two loose blocks become one part", r["pieces_before"] == 2 and r["pieces"] == 1, r["width_mm"])
    q.apply_translation((0, 0, 9))
    s, r = add_base(to_manifold(trimesh.util.concatenate([p, q])), "oval")
    check("control: a block in the air stays loose and is counted", r["pieces"] == 2 and hanging_pieces(s) == 1, r["pieces"])
    print(f"  plinth selftest: {sum(res)}/{len(res)} {'ALL PASS' if all(res) else 'FAILED'}")
    return all(res)


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest() else 1)
