"""How small can this be printed and still look right?

    smallest_size(solid_mesh, nozzle_mm) -> dict

A wall thinner than one printed line cannot be made as drawn: a slicer leaves it out, and
printworthy builds it up, which makes fine parts look swollen. Scaling a model scales its walls,
so one measurement of all walls gives the answer for every size. `good_mm` is the longest side
from which on no more than GOOD_PCT of the surface sits on such walls. The table says how much
does at common sizes. Fine shapes on thick parts (toes, curls, points) are the other limit:
in the layers of the print, no more than OUTLINE_PCT of the outline may lie where no printed line
can come close. Millimetres.
"""
from __future__ import annotations

import numpy as np

GOOD_PCT = 1.0         # of the surface may sit on walls that are too thin
OUTLINE_PCT = 1.5      # of the outline of the layers may get lost
LINE = 1.05            # width of a printed line, in nozzles
SIZES = (30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300)


def _walls(mesh, nozzle):
    """(thickness, area) of the faces of `mesh`; faces without a wall behind them have inf.
    A face that is much larger than a line is cut up first: one reading would stand for all of it."""
    import trimesh
    from .print_ready import wall_thickness
    m = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), process=False)
    long = max(2.0 * nozzle, float(np.sqrt(m.area / 60_000)))
    if (np.asarray(m.edges_unique_length) > long).any():
        V, F = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, long, max_iter=14)
        m = trimesh.Trimesh(V, F, process=False)
        m.merge_vertices()
    return m, wall_thickness(m, nozzle), np.asarray(m.area_faces)


def _too_thin(m, t, area, need, speck):
    """Which faces sit on walls under `need`, leaving out specks: creases, not walls."""
    import trimesh
    thin = np.isfinite(t) & (t < need)
    if not thin.any():
        return thin
    adj = np.asarray(m.face_adjacency)
    lab = trimesh.graph.connected_component_labels(adj[thin[adj].all(1)], node_count=len(t))
    return thin & (np.bincount(lab, weights=np.where(thin, area, 0.0))[lab] >= speck)


def _layers(mesh, n=40):
    """Cross-sections of the mesh at n heights, as 2D shapes."""
    import trimesh
    from shapely.ops import unary_union
    lo, hi = np.asarray(mesh.bounds)[:, 2]
    out = []
    for z in lo + (hi - lo) * (np.arange(n) + 0.5) / n:
        s = mesh.section([0, 0, 1.0], [0, 0, z])
        if s is not None:
            flat = np.eye(4)
            flat[2, 3] = -z
            out.append(unary_union([p.buffer(0) for p in s.to_2D(to_2D=flat)[0].polygons_full]))
    return [g for g in out if not g.is_empty]


def _lost(layers, line):
    """% of the outline of the layers farther than a third of a line from anything a round pen of
    that width can draw inside them."""
    gone = total = 0.0
    for g in layers:
        pen, edge = g.buffer(-line / 2, quad_segs=6).buffer(line / 2, quad_segs=6), g.boundary
        total += edge.length
        gone += edge.length if pen.is_empty else edge.difference(pen.buffer(line / 3, quad_segs=4)).length
    return 100 * gone / max(total, 1e-12)


def smallest_size(mesh, nozzle_mm=0.4, good_pct=GOOD_PCT, bed_mm=None, resin=False):
    """`mesh` is a sealed solid in mm, before thin walls are built up. -> dict with
    size_mm (now), thin_pct (now), good_mm, table {size: thin %}, where (middle of the thinnest
    part, share of the box), thinnest_mm, fits (does good_mm fit the printer), nozzle_needed.
    `resin`: nozzle_mm is then the thinnest wall that survives, not a nozzle."""
    from .print_ready import WALL_TRIGGER
    nozzle = float(nozzle_mm)
    m, t, area = _walls(mesh, nozzle)
    limit, size, total = "thin walls", float(np.max(m.extents)), max(float(area.sum()), 1e-12)
    need = WALL_TRIGGER * nozzle

    def pct(s):                                        # at size s a wall of t is t * s / size thick
        k = size / s
        return 100 * float(area[_too_thin(m, t, area, need * k, min((nozzle * k) ** 2, 0.002 * total))].sum()) / total

    steps = np.geomspace(1e5, 1.0, 60).tolist()                 # from large to small: the first size that fails counts
    bad = next((k for k, s in enumerate(steps) if pct(s) > good_pct), None)
    if bad == 0:
        good = None                                    # parts without any thickness
    elif bad is None:
        good = 1.0
    else:
        lo, hi = steps[bad], steps[bad - 1]
        while hi / lo > 1.005:
            mid = (lo * hi) ** 0.5
            lo, hi = (lo, mid) if pct(mid) <= good_pct else (mid, hi)
        good = hi
    layers, line = _layers(m), LINE * nozzle * size
    if good is not None and layers:                    # fine shapes on thick parts
        steps = good * np.geomspace(1, 40, 20)
        ok = next((k for k, s in enumerate(steps) if _lost(layers, line / s) <= OUTLINE_PCT), len(steps) - 1)
        if ok:
            lo, hi = steps[ok - 1], steps[ok]
            while hi / lo > 1.02:
                mid = (lo * hi) ** 0.5
                lo, hi = (lo, mid) if _lost(layers, line / mid) <= OUTLINE_PCT else (mid, hi)
            good, limit = float(hi), "fine shapes"
    now = _too_thin(m, t, area, need, min(nozzle ** 2, 0.002 * total))
    rep = dict(size_mm=round(size, 1), nozzle_mm=nozzle, good_pct=good_pct, thin_pct=round(pct(size), 2),
               good_mm=None if good is None else round(good, 1), limit=limit,
               outline_lost_pct=round(_lost(layers, line / size), 2) if layers else None, table={s: round(pct(s), 1) for s in SIZES})
    if now.any():
        i = np.flatnonzero(now)[np.argsort(t[now])[:max(1, int(0.1 * now.sum()))]]
        rep["where"] = [round(float(x), 2) for x in (np.asarray(m.triangles_center)[i].mean(0) - m.bounds[0]) / np.maximum(m.extents, 1e-9)]
        rep["thinnest_mm"] = round(float(np.median(t[i])), 3)
    if good is not None:
        ext = np.sort(m.extents) / size * good
        rep["fits"] = bool(bed_mm is None or (ext <= np.sort(np.asarray(bed_mm, float)) - 2).all())
        # everything scales with the nozzle: half the nozzle, half the size
        rep["nozzle_needed"] = next((n for n in (0.8, 0.6, 0.4, 0.25, 0.2) if good * n / nozzle <= size), None)
    rep["line"] = _line(rep, resin)
    return rep


def _line(r, resin=False):
    """One plain sentence for the report."""
    if r["good_mm"] is None:
        return "Some parts of this model have no thickness at all, so no size prints them as drawn; they are given a wall."
    by = "for resin" if resin else f"for a {r['nozzle_mm']:g} mm nozzle"
    if r["good_mm"] <= r["size_mm"]:
        return (f"Prints well at {r['size_mm']:g} mm. It can go down to about {r['good_mm']:.0f} mm (longest side) before "
                f"{'thin parts become a problem' if r['limit'] == 'thin walls' else 'small shapes get lost'} {by}." if r["good_mm"] >= 15 else
                f"Prints well at {r['size_mm']:g} mm, and nothing on it is too thin {by} at much smaller sizes either.")
    if r["limit"] == "fine shapes" and r["thin_pct"] <= r["good_pct"]:
        s = f"At {r['size_mm']:g} mm, {r['outline_lost_pct']:.0f}% of the outline is finer than a printed line {by} and comes out rounded. "
    else:
        s = f"At {r['size_mm']:g} mm, {r['thin_pct']:.0f}% of the surface is on walls too thin {by}, and they get thickened. "
    s += f"From {r['good_mm']:.0f} mm (longest side) it prints as drawn"
    if r.get("fits") is False:
        s += ", which is larger than this printer"
    if not resin and r.get("nozzle_needed") and r["nozzle_needed"] < r["nozzle_mm"]:
        s += f"; or keep the size and use a {r['nozzle_needed']:g} mm nozzle"
    return s + "."


def selftest(verbose=True) -> bool:
    """Known answers and controls that must fail. ASCII output."""
    import trimesh
    from .print_ready import WALL_TRIGGER
    res = []

    def check(name, ok, info=""):
        res.append(bool(ok))
        if verbose:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {info}")

    # a 60 x 40 x 0.2 mm plate needs 0.42 mm walls: 60 * 0.42 / 0.2 = 126 mm
    plate = trimesh.creation.box((60, 40, 0.2))
    r = smallest_size(plate, 0.4)
    want = 60 * WALL_TRIGGER * 0.4 / 0.2
    check("0.2 mm plate of 60 mm", abs(r["good_mm"] / want - 1) < 0.02 and r["thin_pct"] > 95, (r["good_mm"], round(want, 1), r["thin_pct"]))
    check("a 0.2 mm nozzle halves it", abs(smallest_size(plate, 0.2)["good_mm"] / want - 0.5) < 0.02 and r["nozzle_needed"] is None, r["nozzle_needed"])
    big = plate.copy(); big.apply_scale(3)
    check("the answer does not depend on the size it comes in", abs(smallest_size(big, 0.4)["good_mm"] / want - 1) < 0.02, smallest_size(big, 0.4)["good_mm"])
    # a block with a fin of 0.3 mm: the fin decides, at 40 * 0.42 / 0.3 = 56 mm
    block, fin = trimesh.creation.box((40, 20, 20)), trimesh.creation.box((0.3, 20, 12))
    fin.apply_translation((0, 0, 15.9))
    both = trimesh.boolean.union([block, fin])
    r = smallest_size(both, 0.4)
    check("a fin on a block decides, and is found", abs(r["good_mm"] / 56 - 1) < 0.03 and r["where"][2] > 0.65, (r["good_mm"], r["where"], r["thinnest_mm"]))
    check("the table drops to zero past that size", r["table"][50] > 5 and r["table"][60] < 0.5, r["table"])
    b = smallest_size(block, 0.4)
    check("control: without the fin any size will do", b["good_mm"] < 2 and b["thin_pct"] == 0, b["good_mm"])
    check("a printer that is too small is mentioned", "larger than this printer" in smallest_size(plate, 0.4, bed_mm=(100, 100, 100))["line"]
          and "larger" not in smallest_size(plate, 0.4, bed_mm=(200, 200, 200))["line"], smallest_size(plate, 0.4, bed_mm=(100, 100, 100))["line"])
    # a disc of 40 mm with 120 pointed teeth. A pen of radius q touches both flanks of a tooth; the
    # flanks beyond that, less what lies within the tolerance, get lost
    from shapely.geometry import Polygon
    a = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    wheel = lambda h: trimesh.creation.extrude_polygon(Polygon(np.c_[np.cos(a), np.sin(a)] * (19 + h * (np.arange(240) % 2))[:, None]), 10)
    r, plain = smallest_size(wheel(1.0), 0.4), smallest_size(wheel(0.0), 0.4)
    q, base, high = 0.5 * LINE * 0.4, 19 * np.sin(np.pi / 120), 20 - 19 * np.cos(np.pi / 120)
    want = 100 * (q * high / base - ((q + LINE * 0.4 / 3) ** 2 - q * q) ** 0.5) / np.hypot(base, high)
    check("pointed teeth: the lost outline as calculated by hand", abs(r["outline_lost_pct"] - want) < 0.5, (r["outline_lost_pct"], round(want, 1)))
    check("control: the disc without teeth can be tiny", plain["good_mm"] < 5 and plain["outline_lost_pct"] < 0.1, (plain["good_mm"], plain["outline_lost_pct"]))
    print(f"  size selftest: {sum(res)}/{len(res)} {'ALL PASS' if all(res) else 'FAILED'}")
    return all(res)


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest() else 1)
