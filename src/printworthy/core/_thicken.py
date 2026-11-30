"""Targeted thin-wall thickening (opt-in; changes the shape where -- and only
where -- walls are thinner than the printer can make).

Wall thickness is measured exactly as the verdict measures it
(`_print_premortem._thin_wall_channel`: one inward Shape-Diameter ray per face,
with the opposing-wall alignment guard). Each vertex on a too-thin wall is
pushed OUTWARD along its normal by half the shortfall, so both faces of a thin
sheet (or the full circumference of a thin pin) move apart until the wall
reaches the target. The push is feathered over a few rings of neighbours so no
crease forms at the edge of the thickened region. Topology is never touched (no
face added or removed), so a watertight input stays watertight.

What it does NOT do (stated in every report): it does not check for new
self-intersections where a thickened feature grows into a neighbouring part,
and it cannot thicken a region whose thickness it cannot measure (no inward
hit: open sheets, which the fixer seals first).

Pure, never raises: returns (mesh_or_input, report).
"""
from __future__ import annotations

import numpy as np

TARGET_FACTOR = 2.0       # target wall = 2 x nozzle (the risk channel's safe edge)
MAX_ITERS = 4
FEATHER_RINGS = 3
# Known limit (measured 2026-11-30): models that are paper-thin EVERYWHERE
# (Meshy axe 99.5% / stapler 97.9% of surface under 0.8 mm, median wall
# 0.05-0.09 mm, several sheets close together) come out thinner -- adjacent
# sheets are pushed into each other -- and are rolled back by the never-worse
# gate below. A voxel fill-ratio test did NOT separate them from a thin solid
# plate (1.03-1.98 vs 1.00), so there is no up-front refusal heuristic.


def _vertex_thickness(mesh, nozzle):
    from ._print_premortem import _thin_wall_channel
    _, tf = _thin_wall_channel(mesh, nozzle=nozzle)
    nv = len(mesh.vertices)
    tv = np.full(nv, np.inf)
    F = np.asarray(mesh.faces)
    for k in range(3):                      # a vertex is as thin as its thinnest face
        np.minimum.at(tv, F[:, k], tf)
    return tv, tf


def _area_quantile_wall(mesh, tf, frac=0.002):
    fin = np.isfinite(tf)
    if not fin.any():
        return None
    a = np.asarray(mesh.area_faces)[fin]
    v = tf[fin]
    o = np.argsort(v)
    k = min(int(np.searchsorted(np.cumsum(a[o]), frac * float(mesh.area))), len(v) - 1)
    return float(v[o][k])


def _face_push(mesh, tf, target, cap):
    """Per-vertex displacement VECTOR from the thin FACES: each face short of
    the target pushes its three vertices along its own normal by half its
    shortfall (the opposite wall covers the other half); a vertex averages the
    pushes of its thin faces. Faces that are not thin contribute nothing --
    pushing along vertex normals instead would let thick side faces steer a
    thin plate's rim sideways."""
    F = np.asarray(mesh.faces)
    fn = np.asarray(mesh.face_normals, dtype=np.float64)
    sf = np.where(np.isfinite(tf), np.clip(target - tf, 0.0, None), 0.0)
    sf = np.minimum(0.5 * sf, cap)
    nv = len(mesh.vertices)
    acc = np.zeros((nv, 3))
    cnt = np.zeros(nv)
    w = (sf > 1e-6).astype(float)
    for k in range(3):
        np.add.at(acc, F[:, k], sf[:, None] * fn)
        np.add.at(cnt, F[:, k], w)
    return acc / np.maximum(cnt, 1.0)[:, None]


def _feather(vec, mesh, rings):
    """Spread the push to neighbours at half strength per ring (strongest
    neighbour wins) so the thickened region blends into the surface."""
    if rings <= 0:
        return vec
    mag = np.linalg.norm(vec, axis=1)
    if not (mag > 0).any():
        return vec
    nb = mesh.vertex_neighbors
    out = vec.copy()
    cur, cmag = vec.copy(), mag.copy()
    for _ in range(rings):
        nxt = np.zeros_like(cur)
        nmag = np.zeros(len(cur))
        for i in np.flatnonzero(cmag > 0):
            h = 0.5 * cmag[i]
            for j in nb[i]:
                if h > nmag[j]:
                    nmag[j] = h
                    nxt[j] = 0.5 * cur[i]
        grow = nmag > np.linalg.norm(out, axis=1)
        out[grow] = nxt[grow]
        cur, cmag = nxt, nmag
    return out


def thicken_thin_walls(mesh, nozzle_mm=0.4, *, target_mm=None, max_iters=MAX_ITERS,
                       feather_rings=FEATHER_RINGS):
    """Thicken walls below `target_mm` (default 2 x nozzle). `mesh` must be in mm.

    Returns (thickened_mesh, report). On any failure returns (mesh, report with
    ok=False) -- the input is never modified in place."""
    rep = {"ok": False, "changed": False}
    try:
        import trimesh
        from ._mesh_util import weld_positions
        target = float(target_mm) if target_mm else TARGET_FACTOR * float(nozzle_mm)
        m = weld_positions(mesh)
        v0 = np.asarray(m.vertices, dtype=np.float64).copy()
        _, tf0 = _vertex_thickness(m, nozzle_mm)
        before = _area_quantile_wall(m, tf0)
        rep.update(target_mm=round(target, 3), nozzle_mm=float(nozzle_mm),
                   min_wall_before_mm=(round(before, 3) if before is not None else None),
                   watertight_before=bool(m.is_watertight),
                   volume_before_mm3=(round(float(m.volume), 2) if m.is_watertight else None))
        af = np.asarray(m.area_faces)
        thin_frac = float(af[np.isfinite(tf0) & (tf0 < target)].sum() / max(af.sum(), 1e-12))
        rep["thin_area_pct"] = round(100.0 * thin_frac, 1)
        # ONE pass from the ORIGINAL thickness. Iterating re-measures a surface
        # that may already cross itself and then pushes harder (runaway seen on
        # real AI meshes: x11 volume). Each side covers half the gap.
        iters = 0
        if (np.isfinite(tf0) & (tf0 < target - 1e-4)).any():
            vec = _face_push(m, tf0, target, cap=0.5 * target)
            vec = _feather(vec, m, feather_rings)
            m = trimesh.Trimesh(np.asarray(m.vertices) + vec, np.asarray(m.faces),
                                process=False)
            iters = 1
        _, tf1 = _vertex_thickness(m, nozzle_mm)
        after = _area_quantile_wall(m, tf1)
        disp = np.linalg.norm(np.asarray(m.vertices) - v0, axis=1)
        moved = disp > 1e-6
        rep.update(
            ok=True, changed=bool(moved.any()), iterations=iters,
            min_wall_after_mm=(round(after, 3) if after is not None else None),
            vertices_moved=int(moved.sum()),
            vertices_moved_pct=round(100.0 * float(moved.mean()), 2),
            max_offset_mm=round(float(disp.max()), 4),
            mean_offset_moved_mm=(round(float(disp[moved].mean()), 4) if moved.any() else 0.0),
            watertight_after=bool(m.is_watertight),
            volume_after_mm3=(round(float(m.volume), 2) if m.is_watertight else None),
            reaches_nozzle=bool(after is not None and after >= float(nozzle_mm)),
            not_checked="new self-intersections where a thickened feature grows into a neighbour",
        )
        if rep["volume_before_mm3"] and rep["volume_after_mm3"]:
            rep["volume_added_pct"] = round(
                100.0 * (rep["volume_after_mm3"] / rep["volume_before_mm3"] - 1.0), 2)
        # never-worse: thinner than before (surfaces pushed into each other) or
        # lost watertightness -> ship the input unchanged
        if ((before is not None and after is not None and after < before)
                or (rep["watertight_before"] and not rep["watertight_after"])):
            rep.update(changed=False, rolled_back=True,
                       rollback_reason=("thinner after thickening (surfaces pushed into "
                                        "each other)" if (before is not None and after is not None
                                                          and after < before)
                                        else "lost watertightness"))
            return mesh, rep
        return m, rep
    except Exception as e:
        rep["error"] = f"{type(e).__name__}: {e}"
        return mesh, rep


def selftest(verbose: bool = True) -> bool:
    """Controls:
      [1] a 0.3 mm plate (the failure): must end >= nozzle, stay watertight.
      [2] a 0.25 mm pin (thin cylinder): must end >= nozzle.
      [3] a solid 20 mm cube (negative control): must not move at all.
      [4] a thick block with one thin fin: the block's far faces must not move.
    """
    import trimesh
    from trimesh.remesh import subdivide
    from ._mesh_util import weld_positions

    def say(*a):
        if verbose:
            print(*a)

    def fine(m, times):
        """uniform 1->4 subdivision: keeps a watertight mesh watertight
        (subdivide_to_size leaves T-junctions)"""
        v, f = np.asarray(m.vertices), np.asarray(m.faces)
        for _ in range(times):
            v, f = subdivide(v, f)
        return weld_positions(trimesh.Trimesh(v, f, process=False))

    ok = True
    m, r = thicken_thin_walls(fine(trimesh.creation.box(extents=(20.0, 20.0, 0.3)), 4), 0.4)
    say(f"[1] 0.3 mm plate: wall {r.get('min_wall_before_mm')} -> {r.get('min_wall_after_mm')} mm, "
        f"watertight {r.get('watertight_before')}->{r.get('watertight_after')}, "
        f"moved {r.get('vertices_moved_pct')}%")
    ok &= bool(r.get("ok") and r.get("reaches_nozzle") and r.get("watertight_after"))

    pin = fine(trimesh.creation.cylinder(radius=0.125, height=10.0, sections=24), 2)
    m, r = thicken_thin_walls(pin, 0.4)
    say(f"[2] 0.25 mm pin: wall {r.get('min_wall_before_mm')} -> {r.get('min_wall_after_mm')} mm, "
        f"watertight {r.get('watertight_before')}->{r.get('watertight_after')}")
    ok &= bool(r.get("ok") and r.get("reaches_nozzle") and r.get("watertight_after"))

    cube = fine(trimesh.creation.box(extents=(20.0, 20.0, 20.0)), 3)
    m, r = thicken_thin_walls(cube, 0.4)
    say(f"[3] solid cube (negative control): changed={r.get('changed')}, "
        f"max offset {r.get('max_offset_mm')} mm")
    ok &= bool(r.get("ok") and not r.get("changed"))

    block = trimesh.creation.box(extents=(20.0, 20.0, 10.0))
    fin = trimesh.creation.box(extents=(0.3, 12.0, 8.0))
    fin.apply_translation((0.0, 0.0, 9.0))
    body = fine(trimesh.boolean.union([block, fin], engine="manifold"), 3)
    m, r = thicken_thin_walls(body, 0.4)
    far = np.asarray(body.vertices)[:, 2] < -4.0           # block's bottom region
    disp = np.linalg.norm(np.asarray(m.vertices)[far] - np.asarray(body.vertices)[far], axis=1) \
        if len(m.vertices) == len(body.vertices) else np.array([np.inf])
    say(f"[4] block + 0.3 mm fin: wall {r.get('min_wall_before_mm')} -> {r.get('min_wall_after_mm')} mm, "
        f"far-side max move {float(disp.max()):.4f} mm, watertight {r.get('watertight_after')}")
    ok &= bool(r.get("ok") and r.get("reaches_nozzle") and float(disp.max()) < 1e-6
               and r.get("watertight_after"))

    say("THICKEN_SELFTEST", "PASS" if ok else "FAIL")
    return ok
