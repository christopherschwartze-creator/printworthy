"""Hollow a solid for resin printing, with holes to drain it.

    hollow(solid, wall_mm=2.0, hole_mm=3.5) -> (solid, report)

`solid` stands on z = 0. The inside is taken out so that every point of the cavity is at least
`wall_mm` from the outside, measured in all directions (thin arms stay solid). Every cavity gets
two holes near its bottom, out of sight and next to the build plate, where they stop the suction
that tears resin prints off: one lets resin out, one lets air in. A cavity too small for a hole
stays solid, because resin sealed inside a print leaks or bursts it months later. Millimetres.
"""
from __future__ import annotations

import numpy as np

from .print_ready import GRID_CELLS, _spread, fill_voids, stl_defects, to_trimesh

HOLES = 2
SMALLEST_MM3 = 150.0   # a cavity below this saves nothing worth a hole
APART = 4.0            # the two holes are at least this many hole widths apart, where there is room


def _inside(solid, wall):
    """The part of the solid farther than `wall` from its surface, as a solid. None if there is none."""
    import manifold3d as M
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    m = to_trimesh(solid)
    lo, size = m.bounds[0], m.extents
    h = max(wall / 5, float((np.prod(size) / GRID_CELLS) ** (1 / 3)), 0.15)
    n = np.ceil(size / h).astype(int) + 3
    at = lo - h
    # which cells lie inside: count the solid's outline layer by layer, exact in height
    full = np.zeros(n, bool)
    from matplotlib.path import Path
    gx, gy = at[0] + h * np.arange(n[0]), at[1] + h * np.arange(n[1])
    grid = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    for k in range(n[2]):
        z = at[2] + h * k
        if not lo[2] < z < m.bounds[1][2]:
            continue
        odd = np.zeros(len(grid), bool)
        for p in solid.slice(float(z)).to_polygons():
            p = np.asarray(p)
            a, b = p.min(0), p.max(0)
            box = np.flatnonzero(((grid >= a) & (grid <= b)).all(1))
            odd[box] ^= Path(p).contains_points(grid[box])
        full[:, :, k] = odd.reshape(n[0], n[1])
    if not full.any():
        return None, h
    d = (distance_transform_edt(full) * h).astype(np.float32)
    # the grid only knows the distance to half a cell; near the wall measure it properly
    near = np.argwhere(np.abs(d - wall) < 1.8 * h)
    if len(near) == 0:
        return None, h
    tree = cKDTree(_spread(np.asarray(m.triangles), 0.3 * wall)[0])
    for a in range(0, len(near), 400_000):
        q = near[a:a + 400_000]
        d[q[:, 0], q[:, 1], q[:, 2]] = tree.query(at + q * h, workers=2)[0]
    d -= wall + 0.02 + 0.1 * h                         # flat facets cut across a round wall: a little in hand
    if d.max() <= 0:
        return None, h
    d[np.abs(d) < 1e-5] = 1e-5
    V, F, _, _ = marching_cubes(d, 0.0)
    V = V * h + at
    s = M.Manifold(M.Mesh(V.astype(np.float32), F.astype(np.uint32)))
    if s.status() == M.Error.NoError and s.volume() < 0:
        s = M.Manifold(M.Mesh(V.astype(np.float32), F[:, ::-1].astype(np.uint32)))
    if s.status() != M.Error.NoError or s.is_empty():
        return None, h
    return s.simplify(0.05 * wall), h


def _way_out(m, caster, P, D):
    """From points inside the wall along D: distance to the outside, and to the next surface after that."""
    out, then = np.full(len(P), np.inf), np.full(len(P), np.inf)
    loc, ray, tri = caster.intersects_location(P, D, multiple_hits=True)
    t = np.einsum("nx,nx->n", loc - P[ray], D[ray])
    for i in np.argsort(t):
        r = ray[i]
        if t[i] < 1e-6:
            continue
        if not np.isfinite(out[r]):
            out[r] = t[i]
        elif not np.isfinite(then[r]) and t[i] > out[r] + 1e-6:
            then[r] = t[i]
    return out, then


def _drill(m, caster, room, wall, hole, others):
    """Where to drill into one cavity: list of (point on the cavity, direction, length through the wall)."""
    P, _ = _spread(np.asarray(room.triangles), 0.6 * hole)
    lo, hi = float(room.bounds[0][2]), float(room.bounds[1][2])
    P = P[P[:, 2] <= lo + max(hole, 0.35 * (hi - lo))]
    if len(P) > 1500:
        P = P[np.random.default_rng(0).choice(len(P), 1500, replace=False)]
    a = np.arange(8) * np.pi / 4
    ways = np.vstack([[0, 0, -1.0], np.c_[np.cos(a), np.sin(a), np.full(8, -1.0)] / 2 ** 0.5, np.c_[np.cos(a), np.sin(a), np.zeros(8)]])
    ask = np.repeat(P, len(ways), 0)
    D = np.tile(ways, (len(P), 1))
    out, then = _way_out(m, caster, ask, D)
    ok = np.isfinite(out) & (then - out > hole)        # must not end in another part of the model
    # the lowest spot drains best; a long way through the wall, or a hole in plain sight, costs
    cost = 2.0 * (ask[:, 2] - lo) + 1.0 * np.maximum(out - wall, 0) + 3.0 * (1 + D[:, 2])
    order = np.flatnonzero(ok)[np.argsort(cost[ok])]
    got = []
    for need in (APART, 2.0):
        for i in order:
            if len(got) >= HOLES:
                break
            if cost[i] < 40 and all(np.linalg.norm(ask[i] - g[0]) >= need * hole for g in got):
                got.append((ask[i], D[i], float(out[i]), float(then[i] - out[i])))
    return got


def _rod(p, d, length, back, r):
    import manifold3d as M
    import trimesh
    T = trimesh.geometry.align_vectors([0, 0, 1.0], d)
    T[:3, 3] = p - d * back
    return M.Manifold.cylinder(length + back, r, r, 40).transform(T[:3])


def leftover(solid, up=(0, 0, 1.0), cells=70):
    """Resin (mm3) that stays inside when the part is held with `up` upward and drained: what
    cannot run out over the lowest rim of any opening. Works on a coarse grid; for judging."""
    import heapq
    import trimesh
    m = to_trimesh(solid)
    m.apply_transform(trimesh.geometry.align_vectors(np.asarray(up, float), [0, 0, 1.0]))
    s = solid.transform(trimesh.geometry.align_vectors(np.asarray(up, float), [0, 0, 1.0])[:3])
    h = float(max(m.extents)) / cells
    at = m.bounds[0] - 1.5 * h
    n = np.ceil(m.extents / h).astype(int) + 4
    from matplotlib.path import Path
    g = np.stack(np.meshgrid(at[0] + h * np.arange(n[0]), at[1] + h * np.arange(n[1]), indexing="ij"), -1).reshape(-1, 2)
    air = np.ones(n, bool)
    for k in range(n[2]):
        odd = np.zeros(len(g), bool)
        for p in s.slice(float(at[2] + h * k)).to_polygons():
            odd ^= Path(np.asarray(p)).contains_points(g)
        air[:, :, k] = ~odd.reshape(n[0], n[1])
    # spill level of every cell: the lowest "highest point" on any way to the outside
    level = np.full(n, np.inf)
    level[air & (np.indices(n)[2] == 0)] = 0
    heap = [(0, *c) for c in np.argwhere(np.isfinite(level))]
    side = np.zeros(n, bool)
    side[[0, -1]] = side[:, [0, -1]] = True
    for c in np.argwhere(side & air):
        level[tuple(c)] = c[2]
        heap.append((int(c[2]), *c))
    heapq.heapify(heap)
    while heap:
        l, x, y, z = heapq.heappop(heap)
        if l > level[x, y, z]:
            continue
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            q = (x + dx, y + dy, z + dz)
            if all(0 <= q[i] < n[i] for i in range(3)) and air[q]:
                w = max(l, q[2])
                if w < level[q]:
                    level[q] = w
                    heapq.heappush(heap, (w, *q))
    return float((air & (level > np.indices(n)[2])).sum()) * h ** 3


def hollow(solid, wall_mm=2.0, hole_mm=3.5):
    """-> (hollow solid, report). `report['ok']` is False and the solid comes back untouched
    when there is nothing to take out or no way to drain it."""
    import manifold3d as M
    from trimesh.ray.ray_triangle import RayMeshIntersector
    wall, hole = float(wall_mm), float(hole_mm)
    if not (0.8 <= wall <= 10 and 1.5 <= hole <= 10):
        raise ValueError("wall must be 0.8 to 10 mm and holes 1.5 to 10 mm")
    m = to_trimesh(solid)
    v0 = float(solid.volume())
    rep = dict(ok=False, wall_mm=wall, hole_mm=hole, solid_ml=round(v0 / 1000, 2), cavities=0, left_solid=0, holes=[])
    room, h = _inside(solid, wall)
    rooms = [] if room is None else room.decompose()
    try:
        from trimesh.ray.ray_pyembree import RayMeshIntersector as Fast
        caster = Fast(m)
    except Exception:
        caster = RayMeshIntersector(m)
    out, rods = solid, []
    for c in sorted(rooms, key=lambda c: -c.volume()):
        if c.volume() < max(SMALLEST_MM3, 4 * hole ** 3):
            rep["left_solid"] += 1
            continue
        spots = _drill(m, caster, to_trimesh(c), wall, hole, rods)
        if not spots:
            rep["left_solid"] += 1
            continue
        out = out - c
        rep["cavities"] += 1
        for p, d, way, gap in spots:
            rods.append(_rod(p, d, way + min(hole, 0.45 * gap), min(hole, 1.0 * wall), hole / 2))
            rep["holes"].append(dict(at=[round(float(x), 2) for x in p + d * way], direction=[round(float(x), 2) for x in d], through_mm=round(way, 2), cavity=rep["cavities"]))
    if not rods:
        rep["note"] = "too slim to hollow: no room inside that is worth a drain hole" if rooms or room is None else "nothing to take out"
        return solid, rep
    for r in rods:
        out = out - r
    parts = out.decompose()                            # a drill may free a sliver
    keep = [p for p in parts if p.volume() > 0.5]
    if len(keep) < len(parts):
        out = M.Manifold.compose(keep)
    t = to_trimesh(out)
    d = stl_defects(t.vertices, t.faces)
    sealed_in = fill_voids(out)[1]
    v1 = float(out.volume())
    rep.update(ok=bool(d["sealed"] and sealed_in == 0 and len(keep) == len(solid.decompose())), print_ml=round(v1 / 1000, 2),
               saved_pct=round(100 * (1 - v1 / v0), 1), sealed_hollows=int(sealed_in), one_hole_only=bool(any(
                   sum(x["cavity"] == k + 1 for x in rep["holes"]) < 2 for k in range(rep["cavities"]))), defects=d)
    if not rep["ok"]:
        rep["note"] = "hollowing did not give a sound part, so it stays solid"
    return (out if rep["ok"] else solid), rep


def selftest(verbose=True) -> bool:
    """Known answers and controls that must fail. ASCII output."""
    import manifold3d as M
    import trimesh
    from scipy.spatial import cKDTree
    from .print_ready import to_manifold
    res = []

    def check(name, ok, info=""):
        res.append(bool(ok))
        if verbose:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {info}")

    def thinnest(a, b):
        """Smallest distance from the inner to the outer surface."""
        A, B = (_spread(np.asarray(to_trimesh(x).triangles), 0.25)[0] for x in (a, b))
        return float(cKDTree(B).query(A)[0].min())

    ball = M.Manifold.sphere(15, 128).translate([0, 0, 15])
    for wall in (1.5, 3.0):
        inner, _ = _inside(ball, wall)
        want = (15 - wall) ** 3 / 15 ** 3
        check(f"ball, wall {wall}: cavity has the known size", abs(inner.volume() / ball.volume() / want - 1) < 0.05, round(inner.volume() / ball.volume() / want, 3))
        check(f"ball, wall {wall}: nowhere thinner", thinnest(inner, ball) > wall - 0.02, round(thinnest(inner, ball), 3))
    s, r = hollow(ball, 2.0, 3.5)
    check("ball: one cavity, two holes, nothing sealed in", r["ok"] and r["cavities"] == 1 and len(r["holes"]) == 2 and r["sealed_hollows"] == 0, r["holes"])
    check("the resin saved is the known amount", abs(r["saved_pct"] - 100 * (13 / 15) ** 3) < 4, (r["saved_pct"], round(100 * (13 / 15) ** 3, 1)))
    full = 4 / 3 * np.pi * 13 ** 3
    left = leftover(s) / full
    shut = ball - _inside(ball, 2.0)[0]
    check("it drains when held upright", left < 0.03, f"{100 * left:.1f} % stays inside")
    check("control: without holes everything stays inside", leftover(shut) / full > 0.9 and fill_voids(shut)[1] == 1, f"{100 * leftover(shut) / full:.0f} %")
    up = leftover(s, (0, 0, -1.0)) / full
    check("control: held upside down it does not drain", up > 0.8, f"{100 * up:.0f} %")
    # a thin rod stays solid, and only the thick part of a dumbbell is hollowed
    rod = M.Manifold.cylinder(40, 1.8, 1.8, 48)
    check("a 3.6 mm rod stays solid at 2 mm wall", not hollow(rod)[1]["ok"], hollow(rod)[1]["note"])
    bell = ball + rod.translate([0, 0, 28]) + ball.translate([0, 0, 62])
    s, r = hollow(bell)
    check("two balls on a rod: two cavities, each with its own two holes", r["ok"] and r["cavities"] == 2 and len(r["holes"]) == 4, [x["at"] for x in r["holes"]])
    left = leftover(s) / (2 * full)
    check("both drain", left < 0.05, f"{100 * left:.1f} % stays inside")
    check("the rod between them is untouched", abs(s.slice(48).area() / bell.slice(48).area() - 1) < 1e-3)
    cube = M.Manifold.cube([7, 7, 7], True).translate([0, 0, 3.5])
    s, r = hollow(cube)
    check("a small cube is not worth it and stays whole", not r["ok"] and abs(s.volume() - 343) < 1e-3 and r["left_solid"] == 1, r["note"])
    print(f"  hollow selftest: {sum(res)}/{len(res)} {'ALL PASS' if all(res) else 'FAILED'}")
    return all(res)


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest() else 1)
