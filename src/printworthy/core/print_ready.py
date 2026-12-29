"""Turn a repaired mesh into a part a slicer accepts and a printer can make.

The repair stage (`_fix_accurate`) closes holes faithfully. That is not yet a
printable part. Measured on 12 AI models (2026-12-21, graded by PrusaSlicer and
an independent script, tests/print_grade.py), its output scored 0 of 12:

  * hole patches were wound by the LOCAL surface direction and never checked
    against the whole, so 21 of 68 "watertight" files had flipped faces;
  * the build direction minimised overhang only and ignored the bed: all 12
    models stood on under 10 mm2, two had an empty first layer;
  * walls below one extrusion vanished from the g-code (a guitar lost 44 %).

Two more faults showed up on 63 further models: open sheets (a cape, a fin) have
no inside, so sealing the rest dropped them without a word; and 9 models kept
small pieces floating in the air.

This module does the remaining work, in two calls:

  solidify_for_print(mesh)  -> one clean solid: consistent faces, overlapping
                               pieces fused, lost sheets put back as walls, thin
                               walls built up, loose pieces joined
  stand_on_bed(solid)       -> a stable build direction and a flat foot

`stl_defects` is the acceptance test used throughout: it looks at the mesh the
way a slicer does (32-bit coordinates, vertices matched by position) and needs
EVERY edge to have exactly two faces that run opposite ways. trimesh's
`is_watertight` is weaker: it does not notice flipped faces.

Everything here is geometry in millimetres. Shape changes are reported, never
silent. Dependencies: numpy, scipy, trimesh, scikit-image, manifold3d, shapely.
"""
from __future__ import annotations

import numpy as np

WALL_TRIGGER = 1.05    # x nozzle: walls below this get built up ...
WALL_TARGET = 1.5      # x nozzle: ... to this (a margin over one extrusion)
DUST_MM3 = 0.5         # detached crumbs smaller than this are dropped
JOIN_GAP_MM = 2.0      # a loose piece this close to the rest gets a small bridge
CRUMB_FRAC = 0.01      # farther away: dropped if under this share of the volume
PINHOLE_SPAN = 0.15    # a hole rim up to this share of the diagonal is capped flat
OPEN_FRAC = 0.02       # an opening over this share of a piece's surface is there on purpose
OPEN_WALL_MM = 1.2     # wall given to an open surface (at least three nozzle widths)
LOST_MM = 0.4          # source surface farther than this from the solid is "lost"
SPLIT_MM = 0.01        # how far touching surfaces are pulled apart
MAX_FOOT_CUT_MM = 1.0  # most that may be shaved off the bottom to make a foot
MAX_FOOT_CUT_FRAC = 0.05   # ... and never more than this share of the height
MIN_FOOT_MM2 = 15.0    # below this a print rarely stays on the bed
GRID_CELLS = 30_000_000
SAFE_TILT_DEG = 12.0   # the part should survive being tipped this far
NATIVE_UP_BONUS = 0.06


# ------------------------------------------------------------------ the test

def stl_defects(vertices, faces) -> dict:
    """Edge defects of the mesh AS A SLICER READS IT FROM AN STL. All zero = sealed."""
    V, inv = np.unique(np.asarray(vertices, np.float32) + 0.0, axis=0, return_inverse=True)
    F = inv.ravel()[np.asarray(faces, np.int64)]
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F = F[ok]
    if len(F) == 0:
        return dict(open=0, touching=0, flipped=0, collapsed=int((~ok).sum()), sealed=False)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    turn = np.where(E[:, 0] < E[:, 1], 1, -1)
    key = E.min(1).astype(np.int64) * len(V) + E.max(1)
    _, idx, cnt = np.unique(key, return_inverse=True, return_counts=True)
    net = np.bincount(idx.ravel(), weights=turn)
    d = dict(open=int((cnt == 1).sum()), touching=int((cnt > 2).sum()),
             flipped=int(((cnt == 2) & (net != 0)).sum()), collapsed=int((~ok).sum()))
    d["sealed"] = not (d["open"] or d["touching"] or d["flipped"] or d["collapsed"])
    return d


# ------------------------------------------------------- trimesh <-> manifold

def to_manifold(mesh):
    """trimesh -> manifold3d solid, or None when the surface is not closed."""
    import manifold3d as M
    import trimesh
    m = trimesh.Trimesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces), process=False)
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    trimesh.repair.fix_normals(m, multibody=True)
    s = M.Manifold(M.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))
    return s if s.status() == M.Error.NoError and s.num_tri() > 0 else None


def _arrays(solid):
    g = solid.to_mesh()
    return np.asarray(g.vert_properties, np.float64)[:, :3], np.asarray(g.tri_verts, np.int64)


def to_trimesh(solid):
    import trimesh
    V, F = _arrays(solid)
    return trimesh.Trimesh(V, F, process=False)


def _rim_loops(F):
    """The unmatched edges of oriented triangles, as closed loops of vertices.
    The rim of any set of triangles is a sum of closed loops, also where three or
    four faces meet, so this always works out."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = int(F.max()) + 1
    key, idx = np.unique(E.min(1).astype(np.int64) * n + E.max(1), return_inverse=True)
    net = np.bincount(idx.ravel(), weights=np.where(E[:, 0] < E[:, 1], 1, -1)).astype(int)
    out = {}
    for k in np.flatnonzero(net):
        a, b = int(key[k] // n), int(key[k] % n)
        if net[k] < 0:
            a, b = b, a
        out.setdefault(a, []).extend([b] * abs(net[k]))
    loops = []
    for start in list(out):
        while out.get(start):
            path, seen = [start], {start: 0}
            while out.get(path[-1]):
                v = out[path[-1]].pop()
                if v in seen:                          # closed a simple loop: cut it off
                    i = seen[v]
                    loops.append(path[i:])
                    for u in path[i + 1:]:
                        del seen[u]
                    path = path[:i + 1]
                else:
                    seen[v] = len(path)
                    path.append(v)
    return loops


def _tidy(mesh):
    """Welded copy at STL precision, without collapsed and doubled faces."""
    import trimesh
    m = trimesh.Trimesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces), process=False)
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    return m


def _pieces(m):
    """Pieces joined through two-face edges, wound consistently:
    (face numbers, V, F, rim loops, area)."""
    import trimesh
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    order = np.argsort(lab, kind="stable")
    for ids in np.split(order, np.flatnonzero(np.diff(lab[order])) + 1):
        c = trimesh.Trimesh(m.vertices, m.faces[ids], process=False)
        c.remove_unreferenced_vertices()
        area = float(c.area)
        trimesh.repair.fix_normals(c)
        F = np.asarray(c.faces, np.int64)
        yield ids, np.asarray(c.vertices, np.float64), F, _rim_loops(F), area


def _is_wide(V, lp, span, area):
    rim = float(np.linalg.norm(V[lp] - V[np.roll(lp, -1)], axis=1).sum())
    return rim > span or rim * rim / (4 * np.pi) > 0.02 * area


def _fans(V, loops):
    """Flat caps for small holes: a triangle, or a fan around the middle."""
    caps = []
    for lp in loops:
        if len(lp) == 3:
            caps.append([lp[2], lp[1], lp[0]])
        elif len(lp) > 3:
            V = np.vstack([V, V[lp].mean(0)])
            caps += [[lp[(i + 1) % len(lp)], lp[i], len(V) - 1] for i in range(len(lp))]
    return V, caps


def close_shells(mesh):
    """Turn an almost closed surface into a solid WITHOUT rebuilding it.

    AI meshes that fail every watertight test are mostly closed: a few loose
    flaps hang on edges shared by three faces, and there are some pinholes. Cut
    the surface at those edges, cap small holes flat, keep every piece that is
    then closed. Returns (solid or None, report); `area_share` says how much of
    the surface the solid carries, so the caller can judge."""
    import manifold3d as M
    rep = dict(area_share=0.0, pieces=0, flaps=0, capped=0)
    m = _tidy(mesh)
    if len(m.faces) == 0:
        return None, rep
    span = PINHOLE_SPAN * float(np.linalg.norm(m.extents))
    good, kept = [], 0.0
    for ids, V, F, loops, area in _pieces(m):
        ok = not any(_is_wide(V, lp, span, area) for lp in loops)
        if ok:
            V, caps = _fans(V, loops)
            if caps:
                F = np.vstack([F, caps])
            s = M.Manifold(M.Mesh(V.astype(np.float32), F.astype(np.uint32)))
            ok = s.status() == M.Error.NoError and s.num_tri() > 0
        if ok:
            good.append(s)
            kept += area
            rep["capped"] += len(loops)
        else:
            rep["flaps"] += 1
    rep.update(area_share=round(kept / max(float(m.area), 1e-12), 4), pieces=len(good))
    return (M.Manifold.compose(good) if good else None), rep


def _ringed(V, lp, n, loops):
    """Is another rim inside this one, in the same plane? Then a face with a hole in it is
    missing (the end of a thick pipe), and nothing here is meant to be open."""
    from matplotlib.path import Path
    x = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
    x /= np.linalg.norm(x)
    c, B = V[lp].mean(0), np.stack([x, np.cross(n, x)], 1)
    flat = 0.005 * float(np.ptp(V[lp], axis=0).max())
    if np.abs((V[lp] - c) @ n).max() > flat:
        return False
    rim = Path((V[lp] - c) @ B)
    return any(o is not lp and np.abs((V[o] - c) @ n).max() < flat and rim.contains_points((V[o] - c) @ B).all() for o in loops)


def wall_open(mesh, nozzle=0.4, up=(0.0, 0.0, 1.0)):
    """Give an open surface (a cup or vase drawn as one skin) a real wall.

    Closing the opening would turn a cup into a block. Instead: close it for a
    moment, keep only what lies within one wall of the drawn surface, and the
    opening is back. The outside stays exactly as drawn; the wall goes inside.
    A skin that encloses next to nothing (a leaf, a flag) grows half a wall on
    both sides. If the ONLY opening faces down at the bottom, it is a missing
    base, and it is left for the repair to close; so is a missing face with holes in it
    (`_ringed`) or one that cannot be closed cleanly for a moment. Returns (mesh, report); the
    report is None when nothing was open."""
    import manifold3d as M
    import trimesh
    m = _tidy(mesh)
    if len(m.faces) == 0 or m.is_watertight:
        return mesh, None
    up = np.asarray(up, float) / np.linalg.norm(up)
    t = max(OPEN_WALL_MM, 3 * nozzle)
    span = PINHOLE_SPAN * float(np.linalg.norm(m.extents))
    total = float(m.area)
    low, tall = float((m.vertices @ up).min()), max(float(np.ptp(m.vertices @ up)), 1e-9)
    _, inv, cnt = np.unique(np.sort(m.edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    once = m.vertices[np.unique(m.edges[cnt[inv.ravel()] == 1])]
    if len(once) == 0:
        return mesh, None
    once = {tuple(v) for v in once}
    gone, new = np.zeros(len(m.faces), bool), []
    rep = dict(wall_mm=round(t, 2), pieces=0, openings=0, inside=0, area_pct=0.0)
    for ids, V, F, loops, area in _pieces(m):
        if area < OPEN_FRAC * total:
            continue
        lids, base, small = [], 0, []
        for lp in loops:
            P = V[lp]
            n = np.cross(P - P.mean(0), np.roll(P, -1, 0) - P.mean(0)).sum(0) / 2
            size = float(np.linalg.norm(n))
            free = np.mean([tuple(v) in once for v in P])     # else another piece closes it
            if size > OPEN_FRAC * area and _is_wide(V, lp, span, area) and free > 0.9:
                lids.append((lp, -n / size))
                base += bool(-n @ up / size < -0.7 and P.mean(0) @ up - low < 0.15 * tall)
            else:
                small.append(lp)
        if not lids or base == len(lids) or any(_ringed(V, lp, n, loops) for lp, n in lids):
            continue
        skin = trimesh.Trimesh(V, F, process=False)
        W, caps = _fans(V, [lp for lp in small if not _is_wide(V, lp, span, area)])
        for lp, n in lids:
            x = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
            x /= np.linalg.norm(x)
            flat = np.column_stack([V[lp] @ x, V[lp] @ np.cross(n, x)])[::-1]
            caps += np.asarray(lp)[::-1][M.triangulate([flat])].tolist()
        full = M.Manifold(M.Mesh(W.astype(np.float32), np.vstack([F, caps]).astype(np.uint32)))
        if full.status() == M.Error.NoError and full.volume() < 0:
            full = M.Manifold(M.Mesh(W.astype(np.float32), np.vstack([F, caps])[:, ::-1].astype(np.uint32)))
        inside = full.status() == M.Error.NoError and full.volume() > 2 * t * area
        C, T = W - W.mean(0), np.vstack([F, caps])
        held = abs(np.einsum("ij,ij->i", C[T[:, 0]], np.cross(C[T[:, 1]], C[T[:, 2]])).sum()) / 6
        if not inside and held > 2 * t * area:
            continue                                   # a body whose lid is missing, not a leaf: the repair closes it
        tube = _wall_padding(skin, np.zeros(len(F)), 2 * t if inside else t, reach=0.4, fine=0.125 if inside else 0.25)
        if tube is None:
            continue
        wall = to_trimesh(full ^ tube if inside else tube)
        if len(wall.faces) == 0:
            continue
        gone[ids] = True
        new.append(wall)
        rep["pieces"] += 1
        rep["inside"] += int(inside)
        rep["openings"] += len(lids)
        rep["area_pct"] += 100 * area / total
    if not new:
        return mesh, None
    rep["area_pct"] = round(rep["area_pct"], 1)
    rest = trimesh.Trimesh(m.vertices, m.faces[~gone], process=False)
    return trimesh.util.concatenate(new + ([rest] if len(rest.faces) else [])), rep


def fill_voids(solid):
    """Drop sealed hollows (inward shells): slivers left by booleans, or a real
    hollow, which prints better as infill. -> (solid, how many, mm3 filled)"""
    import manifold3d as M
    parts = solid.decompose()
    void = [-p.volume() for p in parts if p.volume() <= 0]
    if void and len(void) < len(parts):
        solid = M.Manifold.compose([p for p in parts if p.volume() > 0])
    return solid, len(void), float(sum(void))


def _split_shared_edges(V, F):
    """Give every pair of faces its own edge. Where four or more faces meet on the
    SAME two points, moving points cannot separate them. Pair the faces across the
    solid between them and put a midpoint on each pair's edge, a hair into it."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n, nf = len(V), len(F)
    key = E.min(1).astype(np.int64) * n + E.max(1)
    order = np.argsort(key, kind="stable")
    cuts = np.flatnonzero(np.diff(key[order])) + 1
    groups = [g for g in np.split(order, cuts) if len(g) > 2]
    new_v, new_f, gone, busy = [], [], [], set()
    for g in groups:
        faces = [int(h % nf) for h in g]
        if len(g) % 2 or busy & set(faces):            # a neighbour was just split: next round
            continue
        a, b = sorted(int(x) for x in E[g[0]])
        ax = V[b] - V[a]
        ax /= max(np.linalg.norm(ax), 1e-12)
        tips = [int(F[f].sum() - a - b) for f in faces]
        U = V[tips] - V[a]
        U -= np.outer(U @ ax, ax)
        x = U[0] / max(np.linalg.norm(U[0]), 1e-12)
        ang = np.arctan2(U @ np.cross(ax, x), U @ x)
        fwd = [i for i, h in enumerate(g) if E[h][0] == a]
        back = [i for i, h in enumerate(g) if E[h][0] == b]
        if len(fwd) != len(back):
            continue
        for i in fwd:                                  # the solid lies on the falling-angle side
            j = min(back, key=lambda k: (ang[i] - ang[k]) % (2 * np.pi))
            back.remove(j)
            into = V[[tips[i], tips[j]]].mean(0) - V[[a, b]].mean(0)
            reach = np.linalg.norm(into)
            m = n + len(new_v)
            new_v.append(V[[a, b]].mean(0) + into / max(reach, 1e-12) * min(SPLIT_MM, 0.25 * reach))
            new_f += [[a, m, tips[i]], [m, b, tips[i]], [b, m, tips[j]], [m, a, tips[j]]]
        gone += faces
        busy |= set(faces)
    if not gone:
        return V, F
    return np.vstack([V, new_v]), np.vstack([np.delete(F, gone, 0), new_f]).astype(np.int64)


def pull_apart(solid, rounds=12, tries=4):
    """Make a solid survive the STL format. Two surfaces that touch along an edge
    are separate in memory but share coordinates, so a slicer sees an edge with
    four faces. Move each copy SPLIT_MM toward the centre of its own neighbours:
    a solid corner retreats into the solid, a gap's corner into the gap."""
    import manifold3d as M
    solid = solid.simplify(0.002)
    V, F = _arrays(solid)
    if stl_defects(V, F)["sealed"]:
        return solid
    V = V.astype(np.float32)
    for k in range(rounds):
        V, F = _split_shared_edges(V.astype(np.float64), F)
        V = V.astype(np.float32)
        if stl_defects(V, F)["sealed"]:
            break
        _, inv, cnt = np.unique(V + 0.0, axis=0, return_inverse=True, return_counts=True)
        dup = cnt[inv.ravel()] > 1
        if not dup.any():
            continue                                   # only shared edges left: split again
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        ring, deg = np.zeros((len(V), 3)), np.zeros(len(V))
        np.add.at(ring, E[:, 0], V[E[:, 1]])
        np.add.at(deg, E[:, 0], 1)
        d = ring / np.maximum(deg, 1)[:, None] - V
        n = np.linalg.norm(d, axis=1)
        step = np.clip(0.5 * n, 1e-3, SPLIT_MM)
        # a little noise: copies whose neighbours balance out would move together
        noise = np.random.default_rng(k).standard_normal((len(V), 3)) * (0.15 + 0.1 * k)
        d = d / np.maximum(n, 1e-12)[:, None] + noise
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
        V = V.astype(np.float64)
        V[dup] += (d * step[:, None])[dup]
        V = V.astype(np.float32)
        if stl_defects(V, F)["sealed"]:
            break
    s = M.Manifold(M.Mesh(V, F.astype(np.uint32)))
    if s.status() != M.Error.NoError or s.num_tri() == 0:
        return solid
    # the conversion collapses hair-thin triangles and can rejoin an edge
    if tries > 1 and not stl_defects(*_arrays(s))["sealed"]:
        return pull_apart(s, rounds, tries - 1)
    return s


# ------------------------------------------------------------------ thin walls

def wall_thickness(mesh, nozzle):
    from ._print_premortem import _thin_wall_channel
    return _thin_wall_channel(mesh, nozzle=nozzle)[1]


def _spread(tri, step):
    """Even samples over triangles: a barycentric grid no coarser than `step`.
    (Random samples clump, and the gaps show up as a sandpaper texture.)"""
    L = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    n = np.clip(np.ceil(L / step).astype(int), 1, 200)
    P, I = [], []
    for k in np.unique(n):
        w = np.array([(i, j, k - i - j) for i in range(k + 1) for j in range(k + 1 - i)], float) / k
        f = np.flatnonzero(n == k)
        P.append(np.einsum("wc,fcx->fwx", w, tri[f]).reshape(-1, 3))
        I.append(np.repeat(f, len(w)))
    return np.concatenate(P), np.concatenate(I)


def _wall_padding(mesh, thick, target, reach=0.8, min_pad=0.03, fine=0.25):
    """Solid that, fused with the part, brings every thin wall up to `target`.

    Around each thin spot sits a ball of radius (target - thickness) / 2, so a
    sheet gains the same amount on both sides and ends at the target. Built as
    one distance field, so neighbouring spots join smoothly and nearby sheets
    merge instead of crossing (what pushing vertices outward got wrong). The
    radius is averaged over `reach` mm: single-ray thickness readings are noisy,
    and the average also fades the padding out instead of ending in a step."""
    import manifold3d as M
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    pad = np.where(np.isfinite(thick), np.clip(0.5 * (target - thick), 0, None), 0.0)
    if not (pad >= min_pad).any():
        return None
    tri, cen = np.asarray(mesh.triangles), np.asarray(mesh.triangles_center)
    # work only near thin faces
    near = cKDTree(cen[pad >= min_pad]).query(cen, k=1, distance_upper_bound=2 * reach)[0]
    use = np.isfinite(near) | (pad > 0)
    tri, pad, known = tri[use], pad[use], np.isfinite(thick)[use]
    P, f = _spread(tri, 0.25 * target)
    _, first = np.unique(np.round(P / (0.12 * target)).astype(np.int64), axis=0, return_index=True)
    P, f = P[first], f[first]
    tree = cKDTree(P)
    even = np.ptp(pad) == 0                            # one thickness everywhere: nothing to average
    R = np.full(len(P), pad[0] if even else 0.0)
    for a in range(0, 0 if even else len(P), 100_000):
        d, i = tree.query(P[a:a + 100_000], k=min(48, len(P)), distance_upper_bound=reach, workers=2)
        ok = np.isfinite(d)
        g = f[np.where(ok, i, 0)]
        w = np.where(ok & known[g], np.exp(-(np.where(ok, d, 0) / (0.5 * reach)) ** 2), 0)
        R[a:a + 100_000] = (w * pad[g]).sum(1) / np.maximum(w.sum(1), 1e-12)
    hold = R >= min_pad
    if not hold.any():
        return None
    P, R = P[hold], R[hold]
    tree = cKDTree(P)
    lo, hi = P.min(0) - 2 * target, P.max(0) + 2 * target
    h = max(fine * target, float((np.prod(hi - lo) / GRID_CELLS) ** (1 / 3)))
    if h > 0.5 * target:
        return None
    shape = np.ceil((hi - lo) / h).astype(int) + 1
    field = np.full(shape, 2 * h, np.float32)
    c = np.unique(np.round((P - lo) / h).astype(np.int32), axis=0)
    k = int(np.ceil(R.max() / h)) + 2
    off = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    off = off[np.linalg.norm(off, axis=1) <= k + 0.8]
    mark = np.zeros(shape, bool)
    for o in off:
        q = c + o
        q = q[((q >= 0) & (q < shape)).all(1)]
        mark[q[:, 0], q[:, 1], q[:, 2]] = True
    J_all = np.argwhere(mark)
    for a in range(0, len(J_all), 400_000):
        J = J_all[a:a + 400_000]
        d, i = tree.query(lo + J * h, k=min(6, len(P)), workers=2)
        d, i = d.reshape(len(J), -1), i.reshape(len(J), -1)
        field[J[:, 0], J[:, 1], J[:, 2]] = np.minimum((d - R[i]).min(1), 2 * h)
    field = gaussian_filter(field, 0.7)
    field[np.abs(field) < 1e-5] = 1e-5
    if not (field < 0).any():
        return None
    V, F, _, _ = marching_cubes(field, 0.0)
    V = (V * h + lo).astype(np.float32)
    s = M.Manifold(M.Mesh(V, F[:, ::-1].astype(np.uint32)))
    if s.status() == M.Error.NoError and s.volume() < 0:
        s = M.Manifold(M.Mesh(V, F.astype(np.uint32)))
    if s.status() != M.Error.NoError or s.num_tri() == 0:
        import trimesh
        s = to_manifold(trimesh.Trimesh(V, F, process=False))
        if s is None:
            return None
    return s.simplify(0.02)


def _thin_faces(m, nozzle):
    """(thickness, mask of faces on walls too thin to print, their share of the area)."""
    import trimesh
    t = wall_thickness(m, nozzle)
    thin = np.isfinite(t) & (t < WALL_TRIGGER * nozzle)
    # a speck smaller than one nozzle square is a crease, not a wall
    adj = np.asarray(m.face_adjacency)
    lab = trimesh.graph.connected_component_labels(adj[thin[adj].all(1)], node_count=len(t))
    thin &= np.bincount(lab, weights=np.where(thin, m.area_faces, 0.0))[lab] >= nozzle ** 2
    return t, thin, float(np.asarray(m.area_faces)[thin].sum() / max(m.area, 1e-12))


def build_up_walls(solid, nozzle, passes=5):
    """Fuse padding onto walls thinner than the printer can make. Undone when the
    end result is no better than the start: then it was a crease, not a wall."""
    rep = dict(changed=False, target_mm=round(WALL_TARGET * nozzle, 3), passes=0)
    start, m = solid, to_trimesh(solid)
    t, thin, frac = _thin_faces(m, nozzle)
    first = frac
    for k in range(passes):
        if frac < 5e-4:
            break
        # later passes chase small leftovers: more local, and a little stronger
        reach, target = ((0.8, 1.0), (0.5, 1.1), (0.3, 1.3), (0.2, 1.5))[min(k, 3)]
        target *= WALL_TARGET * nozzle
        t = np.where(np.isfinite(t) & ~thin, target, t)      # thick enough: no padding
        pad = _wall_padding(m, t, target, reach=reach)
        if pad is None:
            break
        out = (solid + pad)
        if out.num_tri() == 0:
            break
        solid = out.simplify(0.01)
        rep.update(changed=True, passes=k + 1)
        m = to_trimesh(solid)
        t, thin, frac = _thin_faces(m, nozzle)
    if rep["changed"] and frac > 0.9 * first:
        solid, frac = start, first
        rep.update(changed=False, passes=0)
    rep.update(thin_area_pct_before=round(100 * first, 2), thin_area_pct_after=round(100 * frac, 2))
    return solid, rep


# ------------------------------------------------- lost sheets, loose pieces

def restore_lost(solid, source, nozzle):
    """Put back source surface that sealing dropped. A sheet with no thickness has
    no inside, so a sealer leaves it out; here it returns as a wall of
    WALL_TARGET nozzles. Surface hidden inside the solid stays fused."""
    import trimesh
    from scipy.spatial import cKDTree
    rep = dict(area_pct=0.0, patches=0)
    out = to_trimesh(solid)
    src = trimesh.Trimesh(np.asarray(source.vertices), np.asarray(source.faces), process=False)
    src.merge_vertices()
    src.update_faces(src.nondegenerate_faces())
    step = max(0.2, float(np.sqrt(out.area / 400_000)))
    d = cKDTree(_spread(np.asarray(out.triangles), step)[0]).query(src.triangles_center, workers=2)[0]
    tol = max(LOST_MM, 2 * step)
    # from the lost core outward to where the sheet meets the solid
    off = d > 0.4 * tol
    if not (d > tol).any():
        return solid, rep
    off[off] = ~out.contains(src.triangles_center[off])
    adj = np.asarray(src.face_adjacency)
    lab = trimesh.graph.connected_component_labels(adj[off[adj].all(1)], node_count=len(d))
    area = np.asarray(src.area_faces)
    core = np.bincount(lab, weights=np.where(off & (d > tol), area, 0.0))
    take = off & (core[lab] >= 6 * nozzle ** 2)
    if not take.any():
        return solid, rep
    # one ring further, so the wall overlaps the solid instead of just meeting it
    ring = np.zeros(len(src.vertices), bool)
    ring[src.faces[take].ravel()] = True
    grown = take | ring[src.faces].any(1)
    sub = src.submesh([np.flatnonzero(grown)], append=True, repair=False)
    whole = to_manifold(sub) if sub.is_watertight else None
    wall = whole or _wall_padding(sub, np.zeros(len(sub.faces)), WALL_TARGET * nozzle, reach=0.4)
    if wall is None:
        return solid, rep
    new = solid + wall
    if new.num_tri() == 0:
        return solid, rep
    rep.update(area_pct=round(100 * float(area[take].sum() / area.sum()), 2),
               patches=int(len(np.unique(lab[take]))))
    return new.simplify(0.005), rep


def _near_pairs(parts, reach):
    """Closest points between pieces less than `reach` apart: {(i, j): (d, p, q)}, and boxes."""
    from scipy.spatial import cKDTree
    pts, box, out = [], [], {}
    for p in parts:
        m = to_trimesh(p)
        pts.append(_spread(np.asarray(m.triangles), max(0.25, float(np.sqrt(m.area / 200_000))))[0])
        box.append(m.bounds)
    trees = [cKDTree(q) for q in pts]
    for j in range(1, len(parts)):
        for i in range(j):
            if (np.maximum(box[i][0], box[j][0]) - np.minimum(box[i][1], box[j][1]) > reach).any():
                continue
            a, b = (i, j) if len(pts[i]) <= len(pts[j]) else (j, i)
            d, k = trees[b].query(pts[a], distance_upper_bound=reach)
            q = int(np.argmin(d))
            if np.isfinite(d[q]):
                out[i, j] = (max(float(d[q]), 1e-6), pts[a][q], pts[b][k[q]])
    return out, box


def hanging_pieces(solid, touch=0.12):
    """Pieces that neither reach the bed (z = 0) nor touch one that does. Surfaces
    `touch` apart fuse in the print (a line is squeezed wider than that)."""
    parts = [p for p in solid.decompose() if p.volume() > 0]
    if len(parts) < 2:
        return 0
    pairs, box = _near_pairs(parts, touch)
    held = {i for i, b in enumerate(box) if b[0][2] < 0.3}
    grew = True
    while grew:
        grew = False
        for i, j in pairs:
            if (i in held) != (j in held):
                held |= {i, j}
                grew = True
    return len(parts) - len(held)


def join_loose(solid, nozzle):
    """No piece may hang in the air: bridge the near ones, drop far crumbs, keep
    far large pieces (a deliberate second object) and say so."""
    import manifold3d as M
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
    rep = dict(joined=0, dropped=0, dropped_mm3=0.0, separate=1)
    solid, rep["voids_filled"], v = fill_voids(solid)
    rep["voids_mm3"] = round(v, 2)
    parts = sorted((p for p in solid.decompose()), key=lambda p: -p.volume())
    big = [p for p in parts if p.volume() >= DUST_MM3] or parts[:1]
    rep["dropped"] = len(parts) - len(big)
    rep["dropped_mm3"] = sum(p.volume() for p in parts[len(big):])
    n = len(big)
    if n > 1:
        pairs, box = _near_pairs(big, JOIN_GAP_MM)
        I, J, D = [k[0] for k in pairs], [k[1] for k in pairs], [v[0] for v in pairs.values()]
        links = coo_matrix((D, (I, J)), shape=(n, n)).tocsr()
        _, group = connected_components(links, directed=False)
        vol = np.bincount(group, weights=[p.volume() for p in big])
        keep = vol >= CRUMB_FRAC * vol.sum()
        keep[group[0]] = True
        bars = []
        for i, j in zip(*minimum_spanning_tree(links).nonzero()):
            i, j = min(i, j), max(i, j)
            if keep[group[i]]:
                _, p, q = pairs[i, j]
                r = float(np.clip(0.3 * (box[j][1] - box[j][0]).min(), 1.25 * nozzle, 2.5 * nozzle))
                ball = M.Manifold.sphere(r, 24)
                bars.append(M.Manifold.batch_hull([ball.translate([float(x) for x in e]) for e in (p, q)]))
        gone = [p for p, g in zip(big, group) if not keep[g]]
        rep["dropped"] += len(gone)
        rep["dropped_mm3"] += sum(p.volume() for p in gone)
        rep.update(joined=len(bars), separate=int(keep.sum()))
        big = [p for p, g in zip(big, group) if keep[g]]
        if bars:
            solid = fill_voids(M.Manifold.batch_boolean(big + bars, M.OpType.Add).simplify(0.005))[0]
        elif gone or rep["dropped"]:
            solid = M.Manifold.compose(big)
    elif rep["dropped"]:
        solid = big[0]
    rep["dropped_mm3"] = round(float(rep["dropped_mm3"]), 2)
    return solid, rep


# ------------------------------------------------------------- one clean solid

def solidify_for_print(mesh, nozzle_mm=0.4, walls=True, source=None):
    """Repaired mesh (mm) -> (trimesh, manifold, report). `report['ok']` is True
    only when the result passes `stl_defects`. Returns (mesh, None, report) with
    the input untouched when the surface is not closed. `source` is the mesh
    before repair, in the same frame: what the repair dropped is taken from it.
    `report['drawn']` is the solid with its walls as they were."""
    import manifold3d as M
    rep = dict(ok=False, before=stl_defects(mesh.vertices, mesh.faces), notes=[])
    solid = to_manifold(mesh)
    if solid is None:                                  # still open: rebuild the skin
        try:
            from ._solidify import solidify
            solid = to_manifold(solidify(mesh, res=128)[0])
            rep["rebuilt"] = solid is not None
        except Exception as e:
            rep["rebuild_error"] = f"{type(e).__name__}: {e}"
    if solid is None:
        rep["error"] = "the surface could not be closed, so it cannot become a solid"
        return mesh, None, rep
    v0 = float(solid.volume())
    ref = mesh if source is None else source           # the repair already turned shells outward
    if stl_defects(ref.vertices, ref.faces)["sealed"]:  # inward shells = sealed hollows, about to be filled
        raw = M.Manifold(M.Mesh(np.asarray(ref.vertices, np.float32), np.asarray(ref.faces, np.uint32)))
        if raw.status() == M.Error.NoError:
            rep["hollow_mm3"] = round(fill_voids(raw)[2], 1)
            v0 -= 2 * rep["hollow_mm3"]                # to_manifold turned them outward
    parts = solid.decompose()
    rep["pieces_in"] = len(parts)
    if len(parts) > 1:                                 # overlapping shells -> one solid
        solid = M.Manifold.batch_boolean(parts, M.OpType.Add)
        rep["pieces_fused"] = len(solid.decompose())
    if source is not None:
        solid, rep["restored"] = restore_lost(solid, source, nozzle_mm)
    drawn = solid
    if walls:
        solid, rep["walls"] = build_up_walls(solid, nozzle_mm)
    rep["drawn"] = drawn                               # before walls were built up
    solid, rep["loose"] = join_loose(solid, nozzle_mm)
    solid = fill_voids(pull_apart(solid))[0]
    out = to_trimesh(solid)
    rep["after"] = stl_defects(out.vertices, out.faces)
    rep["pieces_out"] = len(solid.decompose())
    rep["volume_change_pct"] = round(100 * (float(solid.volume()) / v0 - 1), 2) if v0 > 0 else None
    rep["ok"] = bool(rep["after"]["sealed"])
    return out, solid, rep


# --------------------------------------------------------------- stand on bed

def _rot_to_up(up):
    import trimesh
    return trimesh.geometry.align_vectors(np.asarray(up, float), [0, 0, 1.0])[:3, :3]


def _candidate_ups(mesh, extra=()):
    """The model's own axes, plus the faces of its convex hull (natural resting
    poses), largest first."""
    import trimesh
    ups = [np.eye(3)[i] * s for i in range(3) for s in (1, -1)]
    ups += [np.asarray(u, float) for u in extra]
    try:
        hull = mesh.convex_hull
        n, a = np.asarray(hull.face_normals), np.asarray(hull.area_faces)
        got = []
        for i in np.argsort(-a):
            near = [g for g in got if n[i] @ g[0] > 0.995]
            if near:
                near[0][1] += a[i]
            elif len(got) < 200:
                got.append([n[i], a[i]])
        got.sort(key=lambda g: -g[1])
        ups += [-g[0] for g in got[:24]]
    except Exception:
        pass
    out = []
    for u in ups:
        u = u / (np.linalg.norm(u) + 1e-12)
        if all(u @ o < 0.9995 for o in out):
            out.append(u)
    return out


def _footing(solid, z, com):
    """Contact area at height z, and the tilt (deg) the part survives there."""
    import shapely.geometry as G
    cs = solid.slice(z)
    area = float(cs.area())
    if area <= 0:
        return 0.0, -90.0
    pts = np.concatenate([np.asarray(p) for p in cs.to_polygons()])
    hull = G.MultiPoint(pts).convex_hull
    if hull.geom_type != "Polygon":
        return area, -90.0
    p = G.Point(com[0], com[1])
    d = hull.exterior.distance(p) * (1 if hull.contains(p) else -1)
    return area, float(np.degrees(np.arctan2(d, max(com[2] - z, 1e-6))))


def footing_facts(solid, crit_deg=45.0, inside=True):
    """How a part that stands on z = 0 stands there: the same facts as in stand_on_bed's report.
    `inside=False` leaves the overhang alone (a cavity's ceiling is not the outside's)."""
    m = to_trimesh(solid)
    h = float(m.bounds[1][2])
    foot, tilt = _footing(solid, 0.05, np.asarray(m.center_mass))
    down = (np.asarray(m.face_normals)[:, 2] < -np.cos(np.radians(crit_deg))) & (np.asarray(m.triangles_center)[:, 2] > 0.3)
    r = dict(height_mm=round(h, 2), foot_area_mm2=round(foot, 1), tilt_margin_deg=round(tilt, 1), hanging_pieces=hanging_pieces(solid),
             stands=bool(tilt > 0 and foot >= MIN_FOOT_MM2), brim=bool(foot < 2.5 * max(40.0, 0.015 * h * h)))
    if inside:
        r["support_area_frac"] = round(float(np.asarray(m.area_faces)[down].sum() / max(m.area, 1e-12)), 4)
    return r


def native_up_for(path):
    """The upright a file format implies: glTF and OBJ are Y-up, print formats Z-up."""
    ext = str(path or "").lower().rsplit(".", 1)[-1]
    return [0.0, 1.0, 0.0] if ext in ("glb", "gltf", "obj") else [0.0, 0.0, 1.0]


def stand_on_bed(solid, native_up=None, extra_ups=(), crit_deg=45.0, max_cut=MAX_FOOT_CUT_MM, upright=False):
    """Pick the build direction and shave a flat foot. Returns (solid, report).

    Among directions the part can stand in, take the one with least overhang.
    The bottom is cut only as deep as needed for a real footprint. `native_up`
    (the model's own upright, e.g. +Y in a GLB) wins near-ties: people expect a
    figure to stand on its feet. `upright`: only that one (a base will hold the part)."""
    extra_ups = list(extra_ups) + ([native_up] if native_up is not None else [])
    m = to_trimesh(solid)
    n, area, cen = np.asarray(m.face_normals), np.asarray(m.area_faces), np.asarray(m.triangles_center)
    V, com, diag = np.asarray(m.vertices), np.asarray(m.center_mass), float(np.linalg.norm(m.extents))
    best = None
    only = upright and native_up is not None
    for up in ([np.asarray(native_up, float) / np.linalg.norm(native_up)] if only else _candidate_ups(m, extra_ups)):
        R = _rot_to_up(up)
        z = V @ R[2]
        z0, height = float(z.min()), float(z.max() - z.min())
        s = solid.transform(np.hstack([R, np.zeros((3, 1))])).translate([0, 0, -z0])
        c = R @ com - [0, 0, z0]
        want = max(40.0, 0.015 * height * height)      # taller parts need a bigger foot
        limit = min(max_cut, MAX_FOOT_CUT_FRAC * height)
        native = native_up is not None and up @ (
            np.asarray(native_up, float) / np.linalg.norm(native_up)) > 0.999
        down, zc = (n @ R[2]) < -np.cos(np.radians(crit_deg)), cen @ R[2] - z0
        for cut in (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0):
            if cut > limit + 1e-9:
                break
            foot, tilt = _footing(s, cut + 0.05, c)
            overhang = float(area[down & (zc > cut + 0.3)].sum() / max(area.sum(), 1e-12))
            score = (overhang + 0.04 * height / diag + 0.05 * cut
                     + 0.30 * float(np.clip(1 - tilt / SAFE_TILT_DEG, 0, 3))
                     + 0.15 * float(np.clip(1 - foot / want, 0, 1))
                     + 0.30 * float(np.clip(1 - foot / MIN_FOOT_MM2, 0, 1))
                     - (NATIVE_UP_BONUS if native else 0.0))
            if best is None or score < best["score"]:
                best = dict(score=score, up=up, R=R, z0=z0, cut=cut, foot=foot, tilt=tilt,
                            overhang=overhang, height=height - cut, want=want)
            if foot >= want and tilt >= SAFE_TILT_DEG:
                break
    s = solid.transform(np.hstack([best["R"], np.zeros((3, 1))])).translate([0, 0, -best["z0"]])
    if best["cut"] > 0:
        s = s.trim_by_plane([0, 0, 1], best["cut"]).translate([0, 0, -best["cut"]])
    s = fill_voids(pull_apart(s))[0]
    out = to_trimesh(s)
    T = np.eye(4)
    T[:3, :3] = best["R"]
    T[2, 3] = -best["z0"] - best["cut"]
    d = stl_defects(out.vertices, out.faces)
    return s, dict(ok=bool(d["sealed"]), up=[round(float(x), 4) for x in best["up"]], transform=T,
                   support_area_frac=round(best["overhang"], 4), height_mm=round(best["height"], 2),
                   foot_area_mm2=round(best["foot"], 1), tilt_margin_deg=round(best["tilt"], 1),
                   foot_cut_mm=round(best["cut"], 2), hanging_pieces=hanging_pieces(s), stands=bool(best["tilt"] > 0 and best["foot"] >= MIN_FOOT_MM2),
                   brim=bool(best["foot"] < 2.5 * best["want"]), defects=d)


# ------------------------------------------------------------------ self-test

def selftest(verbose=True) -> bool:
    """Known answers and blind-spot controls. ASCII output."""
    import trimesh
    res = []

    def check(name, ok, info=""):
        res.append(bool(ok))
        if verbose:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {info}")

    box = trimesh.creation.box((20, 14, 10))
    # 1. the seal test sees what trimesh's is_watertight does not
    bad = box.copy()
    f = np.asarray(bad.faces).copy()
    f[0] = f[0][::-1]
    d = stl_defects(bad.vertices, f)
    blind = trimesh.Trimesh(bad.vertices, f, process=False).is_watertight
    check("flipped face is caught (trimesh calls it watertight)", blind and d["flipped"] == 3 and not d["sealed"], d)
    check("clean box reads clean", stl_defects(box.vertices, box.faces)["sealed"])
    out, _, r = solidify_for_print(trimesh.Trimesh(bad.vertices, f, process=False))
    check("flipped face is repaired, size kept", r["ok"] and abs(out.volume - 2800) < 1, round(out.volume, 1))
    # 2. two cubes sharing one edge: four faces on it, invalid as an STL
    a, b = trimesh.creation.box((10, 10, 10)), trimesh.creation.box((10, 10, 10))
    b.apply_translation((10, 10, 0))
    two = trimesh.util.concatenate([a, b])
    d = stl_defects(two.vertices, two.faces)
    out, _, r = solidify_for_print(two)
    check("cubes touching along an edge are caught and separated", d["touching"] > 0 and r["ok"], (d["touching"], r["after"]))
    # 2b. the same edge with SHARED points: a square ring pinched to one line
    P = [[0, 0], [10, 0], [10, 10], [0, 10]]
    V = np.array([[x, y, z] for z in (0, 8) for x, y in P] + [[-x, -y, z] for z in (0, 8) for x, y in P[1:]], float)
    q = lambda a, b, c, d: [[a, b, c], [a, c, d]]
    one = q(0, 3, 2, 1) + q(4, 5, 6, 7) + q(0, 1, 5, 4) + q(1, 2, 6, 5) + q(2, 3, 7, 6) + q(3, 0, 4, 7)
    remap = {0: 0, 4: 4, 1: 8, 2: 9, 3: 10, 5: 11, 6: 12, 7: 13}
    both = np.array(one + [[remap[i] for i in t] for t in one])
    W, G = _split_shared_edges(V, both)
    check("four faces on one shared edge are split into two pairs", stl_defects(V, both)["touching"] == 1
          and stl_defects(W, G)["sealed"] and abs(trimesh.Trimesh(W, G, process=False).volume - 1600) < 2, stl_defects(W, G))
    # 3. walls: too thin is built up, thick enough is left alone
    for t, lo, hi in ((0.05, 0.42, 0.85), (0.2, 0.42, 0.85), (0.8, 0.79, 0.81)):
        plate = trimesh.creation.box((20, 14, t)).subdivide().subdivide().subdivide()
        out, _, r = solidify_for_print(plate)
        th = float(np.median([x for x in wall_thickness(out, 0.4) if np.isfinite(x) and x < 5]))
        check(f"{t} mm plate -> {th:.2f} mm", r["ok"] and lo <= th <= hi, r["walls"])
    # 4. pose: a tilted block lands flat with nothing shaved; a ball gets a foot
    tilt = box.copy()
    tilt.apply_transform(trimesh.transformations.rotation_matrix(0.6, (1, 0.4, 0.2)))
    s, p = stand_on_bed(to_manifold(tilt))
    check("tilted block lands on a face, uncut", p["stands"] and p["foot_cut_mm"] == 0 and p["foot_area_mm2"] > 139, p["foot_area_mm2"])
    s, p = stand_on_bed(to_manifold(trimesh.creation.icosphere(subdivisions=4, radius=25)))
    check("ball gets a real foot, still sealed", p["ok"] and p["foot_area_mm2"] >= 40 and 0 < p["foot_cut_mm"] <= MAX_FOOT_CUT_MM,
          (p["foot_area_mm2"], p["foot_cut_mm"]))
    s, p = stand_on_bed(to_manifold(trimesh.creation.icosphere(subdivisions=4, radius=25)), max_cut=0.0)
    check("keep-shape never cuts", p["foot_cut_mm"] == 0 and abs(s.volume() - to_manifold(
        trimesh.creation.icosphere(subdivisions=4, radius=25)).volume()) < 1)
    # 5. a fin with no thickness on a block: sealing drops it, `source` brings it back
    fin = trimesh.Trimesh([[-8, 0, 4.9], [8, 0, 4.9], [8, 0, 15], [-8, 0, 15]], [[0, 1, 2], [0, 2, 3]], process=False)
    fin = fin.subdivide().subdivide().subdivide().subdivide()
    src = trimesh.util.concatenate([box, fin])
    lone, _, _ = solidify_for_print(box)
    out, _, r = solidify_for_print(box, source=src)
    check("lost fin comes back as a printable wall", lone.bounds[1][2] < 5.1 and out.bounds[1][2] > 14.8 and r["ok"]
          and r["loose"]["separate"] == 1 and 60 < out.volume - 2800 < 130, (r["restored"], round(out.volume - 2800, 1)))
    out, _, r = solidify_for_print(box, source=box)
    check("nothing lost, nothing added", r["restored"]["patches"] == 0 and abs(out.volume - 2800) < 1)
    # 6. loose pieces: near -> bridged, far crumb -> dropped, far and large -> kept apart
    for size, gap, want in ((3, 1.0, dict(joined=1, dropped=0, separate=1)), (2, 6.0, dict(joined=0, dropped=1, separate=1)),
                            (9, 6.0, dict(joined=0, dropped=0, separate=2))):
        c = trimesh.creation.box((size,) * 3)
        c.apply_translation((10 + gap + size / 2, 0, 0))
        out, s, r = solidify_for_print(trimesh.util.concatenate([box, c]))
        check(f"{size} mm piece {gap} mm away", all(r["loose"][k] == v for k, v in want.items()) and r["ok"]
              and len(s.decompose()) == want["separate"], r["loose"])
    # 7. a hollow is filled and said so; a piece in the air is counted
    core = trimesh.creation.box((10, 8, 5))
    core.invert()
    out, _, r = solidify_for_print(trimesh.util.concatenate([box, core]))
    check("sealed hollow is filled and reported", abs(out.volume - 2800) < 1 and r["hollow_mm3"] == 400
          and abs(r["volume_change_pct"] - 100 * 400 / 2400) < 0.1, (r["hollow_mm3"], r["volume_change_pct"]))
    lift = lambda dz: hanging_pieces(to_manifold(trimesh.util.concatenate(
        [box.copy().apply_translation((0, 0, 5)), trimesh.creation.box((4, 4, 4)).apply_translation((0, 0, 12 + dz))])))
    check("piece 1 mm above the rest hangs, 0.05 mm above fuses", lift(1.0) == 1 and lift(0.05) == 0)
    # 8. a ball with a pinhole and a loose flap keeps its own surface; a real opening is refused
    ball = trimesh.creation.icosphere(subdivisions=4, radius=20)
    e = ball.faces[100][:2]
    flap = trimesh.Trimesh(np.vstack([ball.vertices, ball.vertices[e[0]] * 1.05]),
                           np.vstack([np.delete(ball.faces, [0, 7], 0), [e[0], e[1], len(ball.vertices)]]), process=False)
    s, r = close_shells(flap)
    check("pinholes capped, flap cut off", s is not None and r["flaps"] == 1 and r["capped"] >= 1 and r["area_share"] > 0.999
          and abs(s.volume() / ball.volume - 1) < 1e-3, r)
    cup = trimesh.Trimesh(ball.vertices, ball.faces[ball.triangles_center[:, 2] < 5], process=False)
    s, r = close_shells(cup)
    check("a wide opening is not a pinhole", s is None and r["area_share"] == 0, r)
    # 8b. an open skin gets a wall instead of a lid; a missing base is left to be closed
    w, r = wall_open(cup)
    out, _, q = solidify_for_print(w, source=cup)
    ideal = 4 / 3 * np.pi * (20 ** 3 - 18.8 ** 3) * 0.625      # share of a 1.2 mm shell below z = 5
    d = out.nearest.on_surface(cup.triangles_center)[1].max()
    check("open cup becomes a 1.2 mm wall, outside untouched", q["ok"] and r["inside"] == 1 and r["openings"] == 1
          and abs(out.volume / ideal - 1) < 0.08 and d < 0.02, (r["wall_mm"], round(out.volume / ideal, 3), round(float(d), 4)))
    w, r = wall_open(trimesh.Trimesh(cup.vertices * [1, -1, -1], cup.faces, process=False))
    check("the same shape open at the bottom is left for closing", r is None)
    check("a closed ball is left alone", wall_open(ball)[1] is None)
    pipe = trimesh.creation.annulus(10, 20, 30, sections=48)
    pipe.update_faces(pipe.face_normals[:, 2] < 0.9)
    out, s, r = solidify_for_print(pipe)
    check("a thick pipe without its end face is not a cup", wall_open(pipe)[1] is None and s is not None
          and abs(out.volume / (np.pi * 300 * 30) - 1) < 0.02, None if s is None else round(out.volume / (np.pi * 300 * 30), 3))
    # 9. an open sheet cannot be passed off as solid
    sheet = trimesh.Trimesh([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], [[0, 1, 2], [0, 2, 3]], process=False)
    out, s, r = solidify_for_print(sheet)
    check("open sheet: sealed honestly or refused", r["ok"] == (s is not None and stl_defects(out.vertices, out.faces)["sealed"]), r.get("error"))
    print(f"  print_ready selftest: {sum(res)}/{len(res)} {'ALL PASS' if all(res) else 'FAILED'}")
    return all(res)


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest() else 1)
