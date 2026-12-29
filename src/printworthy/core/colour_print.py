"""Print a textured model in several filaments: its picture, reduced to a few colours and
painted onto the finished part.

    colour_print("model.glb", colours=4, out_dir="out") -> dict

`printworthy.prep` first makes the part printable, which changes the surface, so the colours are
looked up afresh: every spot of the finished part takes the colour of the nearest spot of the
original that faces the same way. The result, colour.3mf, holds the same surface as prep.stl;
the colours are stored as paint on its triangles, in the form PrusaSlicer uses and in the form
Orca and Bambu Studio use. Patches too small to print are given to their surroundings.
Millimetres.
"""
from __future__ import annotations

import io
import os
import zipfile

import numpy as np

SPOT_MM = 0.4          # colour is decided on patches about this large (one printed line)
SPECK_MM2 = 1.5        # a patch of one colour smaller than this is not worth a filament change
FAR_MM = 1.0           # surface farther than this from the original is new (a base, a cavity)
MOST = 16
LIGHT = 0.6            # brightness counts this much against hue: baked-in shadows are not a colour


# ------------------------------------------------------------------- colours

def _lab(rgb):
    """sRGB (0..1) -> OKLab, scaled so that 1 unit is about one just visible step (x 100)."""
    c = np.asarray(rgb, float)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.cbrt(c @ np.array([[0.4122214708, 0.2119034982, 0.0883024619], [0.5363325363, 0.6806995451, 0.2817188376], [0.0514459929, 0.1073969566, 0.6299787005]]))
    return 100 * m @ np.array([[0.2104542553, 1.9779984951, 0.0259040371], [0.7936177850, -2.4285922050, 0.7827717662], [-0.0040720468, 0.4505937099, -0.8086757660]])


def _hex(rgb):
    return "#" + "".join(f"{int(round(255 * min(max(x, 0), 1))):02X}" for x in rgb)


def _unhex(s):
    s = s.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"a filament colour looks like #C03020, not {s!r}")
    return [int(s[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def source_colours(path, n=1_200_000, seed=0):
    """Points spread over the uploaded model with their colour (sRGB) and outward direction,
    in the file's own coordinates. None when the file has no colours."""
    import trimesh
    scene = trimesh.load(path, process=False)
    parts = [g for g in (scene.dump() if hasattr(scene, "dump") else [scene]) if len(getattr(g, "faces", []))]
    areas = np.array([g.area for g in parts])
    rng, P, C, N, seen = np.random.default_rng(seed), [], [], [], False
    for g, a in zip(parts, areas):
        k = max(1, int(n * a / max(areas.sum(), 1e-30)))
        w = np.asarray(g.area_faces)
        t = np.minimum(np.searchsorted(np.cumsum(w) / max(w.sum(), 1e-30), rng.random(k)), len(w) - 1)
        r, q = np.sqrt(rng.random(k)), rng.random(k)
        b = np.stack([1 - r, r * (1 - q), r * q], 1)
        f = np.asarray(g.faces)[t]
        P.append(np.einsum("nc,ncx->nx", b, np.asarray(g.vertices)[f])); N.append(np.asarray(g.face_normals)[t])
        c, vis = np.full((k, 3), 0.8), g.visual
        mat = getattr(vis, "material", None)
        uv = getattr(vis, "uv", None)
        if getattr(vis, "kind", None) == "vertex":
            c, seen = np.einsum("nc,ncx->nx", b, np.asarray(vis.vertex_colors)[f][:, :, :3] / 255.0), True
        elif getattr(vis, "kind", None) == "face":
            c, seen = np.asarray(vis.face_colors)[t][:, :3] / 255.0, True
        elif mat is not None:
            mat = mat.to_pbr() if hasattr(mat, "to_pbr") else mat
            tint = getattr(mat, "baseColorFactor", None)
            if tint is not None:
                tint = np.asarray(tint, float)[:3] / (255.0 if np.asarray(tint).dtype.kind in "ui" else 1.0)
            pic = getattr(mat, "baseColorTexture", None)
            if pic is not None and uv is not None:
                pic = np.asarray(pic.convert("RGB"), np.float32) / 255
                at = np.einsum("nc,ncx->nx", b, np.asarray(uv)[f])
                h, wd = pic.shape[:2]
                x, y = np.floor((at[:, 0] % 1) * wd).astype(int) % wd, np.floor(((1 - at[:, 1]) % 1) * h).astype(int) % h
                c, seen = pic[y, x].astype(float), True
                if tint is not None:                   # the tint is linear light, the picture is not
                    c = np.clip((np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) * tint), 0, 1)
                    c = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
            elif tint is not None:
                c = np.broadcast_to(np.where(tint <= 0.0031308, tint * 12.92, 1.055 * tint ** (1 / 2.4) - 0.055), (k, 3))
                seen = seen or len(parts) > 1
        C.append(c)
    return (np.concatenate(P), np.concatenate(C), np.concatenate(N)) if seen else None


def choose(rgb, area, k, seed=0):
    """The k filament colours that suit these patches best (weighted k-means on visible
    difference). Small but distinct areas count for more than their size, or a red nose is lost."""
    L = _lab(rgb) * [LIGHT, 1, 1]
    key, inv = np.unique(np.round(L / 2).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    w = np.bincount(inv, weights=area)
    X = np.stack([np.bincount(inv, weights=area * L[:, i]) for i in range(3)], 1) / w[:, None]
    keep = w > 1e-5 * w.sum()
    X, w = X[keep], w[keep] ** 0.6
    k, best = min(k, len(X)), (np.inf, None)
    rng = np.random.default_rng(seed)
    for _ in range(12):
        M = X[[rng.choice(len(X), p=w / w.sum())]]
        while len(M) < k:
            d = ((X[:, None] - M) ** 2).sum(2).min(1) * w
            if d.sum() <= 0:
                break
            M = np.vstack([M, X[rng.choice(len(X), p=d / d.sum())]])
        for _ in range(40):
            who = ((X[:, None] - M) ** 2).sum(2).argmin(1)
            M2 = np.stack([np.average(X[who == i], axis=0, weights=w[who == i]) if (who == i).any() else M[i] for i in range(len(M))])
            if np.allclose(M, M2):
                break
            M = M2
        cost = (((X[:, None] - M) ** 2).sum(2).min(1) * w).sum()
        if cost < best[0]:
            best = cost, M
    M = best[1]
    who = ((L[:, None] - M) ** 2).sum(2).argmin(1)
    out = []
    for i in range(len(M)):                            # the filament shows the typical colour, not the average mud
        m = who == i
        if m.any():
            near = np.argsort(((L[m] - M[i]) ** 2).sum(1))[:max(1, m.sum() // 2)]
            out.append(np.median(rgb[m][near], axis=0))
    return np.array(out)


# ------------------------------------------------- patches on the finished part

def _split(tri, depth):
    """Triangles (n, 3, 3) cut into 4 ** depth pieces each, every piece's four children in the
    slicers' order: at corner 1, corner 2, corner 3, middle."""
    for _ in range(depth):
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tri = np.stack([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([bc, c, ca], 1), np.stack([ab, bc, ca], 1)], 1).reshape(-1, 3, 3)
    return tri


def _patches(mesh, spot):
    """Every triangle cut down to about `spot`: (centres, directions, areas, triangle numbers by depth)."""
    T = np.asarray(mesh.triangles)
    long = np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1)
    depth = np.clip(np.ceil(np.log2(np.maximum(long, 1e-9) / (1.5 * spot))), 0, 8).astype(int)
    P, N, A, groups = [], [], [], []
    for d in np.unique(depth):
        f = np.flatnonzero(depth == d)
        groups.append((int(d), f))
        s = _split(T[f], d)
        P.append(s.mean(1)); N.append(np.repeat(np.asarray(mesh.face_normals)[f], 4 ** d, 0)); A.append(np.repeat(np.asarray(mesh.area_faces)[f] / 4 ** d, 4 ** d))
    return np.concatenate(P), np.concatenate(N), np.concatenate(A), groups


def _neighbours(P, N, reach, k=9):
    """Pairs of patches that lie side by side on the same side of the surface."""
    from scipy.spatial import cKDTree
    d, i = cKDTree(P).query(P, k=min(k, len(P)), distance_upper_bound=reach, workers=2)
    a = np.repeat(np.arange(len(P)), i.shape[1])
    b, d = i.ravel(), d.ravel()
    ok = np.isfinite(d) & (a != b)
    a, b = a[ok], b[ok]
    ok = np.einsum("nx,nx->n", N[a], N[b]) > 0.3
    a, b = np.concatenate([a[ok], b[ok]]), np.concatenate([b[ok], a[ok]])
    return a, b


def _tidy(cost, A, pair, speck):
    """Labels that follow `cost` (patch x filament) but with calm borders and no specks."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    a, b = pair
    n, k = cost.shape
    G = sp.csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    G.data[:] = 1
    G = sp.diags(1 / np.maximum(np.asarray(G.sum(1)).ravel(), 1)) @ G
    lab = cost.argmin(1)
    calm = 0.5 * np.median(np.partition(cost, 1, 1)[:, 1] - cost.min(1)) if k > 1 else 0
    for _ in range(8):
        votes = G @ np.eye(k)[lab]
        new = (cost - 2 * calm * votes).argmin(1)
        if (new == lab).mean() > 0.9995:
            break
        lab = new
    for _ in range(12):                                # hand specks to whoever surrounds them, small ones first
        same = lab[a] == lab[b]
        _, comp = connected_components(sp.csr_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(n, n)), directed=False)
        size = np.bincount(comp, weights=A)
        small = size[comp] < speck
        edge = small[a] & ~same
        if not edge.any():
            break
        votes = np.zeros((len(size), k))
        np.add.at(votes, (comp[a[edge]], lab[b[edge]]), 1)
        go = votes.sum(1) > 0
        order = np.sort(size[go & (size < speck)])
        go &= size <= max(order[len(order) // 2], 0.3 * speck)
        lab = np.where(go[comp] & small, votes.argmax(1)[comp], lab)
    return lab


# ------------------------------------------------------------------- the file

def _leaf(state):
    """Paint of an undivided triangle, as the slicers write it: digits, last one first."""
    return [state * 4] if state < 3 else [12] + [15] * ((state - 3) // 15) + [(state - 3) % 15]


def _paint(states):
    """One triangle's patches (4 ** depth of them, in _split's order) -> its paint text.
    Four children of one colour become one again. A divided triangle is a 3, then its
    children from last to first; the whole text is stored back to front."""
    level = [(s, _leaf(int(s))) for s in states]
    while len(level) > 1:
        level = [(g[0][0], g[0][1]) if g[0][0] >= 0 and all(x[0] == g[0][0] for x in g) else (-1, [3] + [d for x in reversed(g) for d in x[1]])
                 for g in (level[i:i + 4] for i in range(0, len(level), 4))]
    return "".join("%X" % d for d in reversed(level[0][1]))


def write_colour_3mf(mesh, paint, filaments, path, name="part", settings=None, bed_mm=(200.0, 200.0)):
    """A 3MF with one part whose triangles carry `paint` (one text per triangle, "" for the
    first filament). `filaments` are the colours as #RRGGBB."""
    from . import threemf_writer as tw
    V = np.asarray(mesh.vertices, float)
    V = V - np.append((V[:, :2].min(0) + V[:, :2].max(0)) / 2, 0)
    tmp = io.BytesIO()
    plain = str(path) + ".plain"
    tw.write_3mf([dict(name=name, volumes=[tw.Volume(V, mesh.faces, name=name, settings={"extruder": "1"})], settings=dict(settings or {}),
                       at=(bed_mm[0] / 2, bed_mm[1] / 2))], plain)
    try:
        with zipfile.ZipFile(plain) as z, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
            for n in z.namelist():
                t = z.read(n).decode("utf-8")
                if n == tw.MODEL_FILE:
                    it = iter(paint)
                    lines = t.split("\n")
                    for i, l in enumerate(lines):
                        if l.startswith("     <triangle "):
                            p = next(it)
                            if p:
                                lines[i] = l[:-2] + f' slic3rpe:mmu_segmentation="{p}" paint_color="{p}"/>'
                    t = "\n".join(lines).replace("<resources>", '<metadata name="slic3rpe:MmPaintingVersion">1</metadata>\n <resources>', 1)
                out.writestr(n, t)
            c = ";".join(filaments)
            out.writestr("Metadata/Slic3r_PE.config", f"; generated by printworthy\n\n; extruder_colour = {c}\n; filament_colour = {c}\n")
            import json
            out.writestr("Metadata/project_settings.config", json.dumps({"filament_colour": list(filaments)}, indent=1))
    finally:
        os.remove(plain)
    with open(path, "wb") as f:
        f.write(tmp.getvalue())
    return str(path)


# -------------------------------------------------------------------- all of it

def paint_part(mesh, source, transform, colours=4, filaments=None, spot=SPOT_MM, speck=SPECK_MM2):
    """`mesh` is the finished part, `source` = source_colours(...), `transform` takes the source's
    coordinates to the part's. -> (paint per triangle, filament colours, report)"""
    from scipy.spatial import cKDTree
    M = np.asarray(transform, float)
    S, C, SN = source
    S = S @ M[:3, :3].T + M[:3, 3]
    SN = SN @ np.linalg.inv(M[:3, :3])
    SN /= np.maximum(np.linalg.norm(SN, axis=1), 1e-12)[:, None]
    P, N, A, groups = _patches(mesh, spot)
    # without the limit, every point of a base centimetres away would look through the whole model
    d, i = cKDTree(S).query(P, k=10, workers=2, distance_upper_bound=2 * FAR_MM + spot)
    none, i = i == len(S), np.minimum(i, len(S) - 1)
    fits = (np.einsum("nkx,nx->nk", SN[i], N) > 0.2) & ~none
    first = np.where(fits.any(1), fits.argmax(1), 0)
    r = np.arange(len(P))
    far = d[r, first] > FAR_MM
    ok = fits & (d <= d[r, first][:, None] + 0.5 * spot)   # average over the patch, not one texel
    ok[r, first] = True
    rgb = (C[i] * ok[:, :, None]).sum(1) / ok.sum(1)[:, None]
    old = ~far
    if not old.any():
        raise ValueError("the finished part does not lie on the original: wrong transform")
    F = np.array([_unhex(x) for x in filaments]) if filaments else choose(rgb[old], A[old], int(colours))
    cost = np.sqrt((((_lab(rgb)[:, None] - _lab(F)) * [LIGHT, 1, 1]) ** 2).sum(2))
    if far.any():                                      # new surface: the main colour, so that it costs no changes
        main = np.bincount(cost[old].argmin(1), weights=A[old], minlength=len(F)).argmax()
        cost[far] = cost.max() + 1
        cost[far, main] = 0
    lab = _tidy(cost, A, _neighbours(P, N, 2.5 * spot), speck)
    share = np.bincount(lab[old], weights=A[old], minlength=len(F))
    if far.any():
        lab[far] = share.argmax()
    if not filaments:                                  # most used first, unused ones out
        order = np.argsort(-share)[:max(1, int((share > 0).sum()))]
        F, lab, share = F[order], np.argsort(np.append(order, np.setdiff1d(np.arange(len(F)), order)))[lab], share[order]
    paint, at = [""] * len(mesh.faces), 0
    for dep, f in groups:
        n = 4 ** dep
        L = lab[at:at + n * len(f)].reshape(-1, n) + 1
        at += n * len(f)
        for t, s in zip(f, L):
            if (s == 1).all():
                continue
            paint[t] = _paint(s)
    off = np.sqrt(((_lab(rgb) - _lab(F)[lab]) ** 2).sum(1))
    z = P[:, 2]
    layers = np.floor(z / 0.2).astype(int)
    used = np.zeros((layers.max() + 1, len(F)), bool)
    used[layers, lab] = True
    rep = dict(filaments=[_hex(x) for x in F], share_pct=[round(100 * float(x), 1) for x in share / share.sum()],
               off_mean=round(float(np.average(off[old], weights=A[old])), 1), off_p95=round(float(np.percentile(off[old], 95)), 1),
               new_surface_pct=round(100 * float(A[far].sum() / A.sum()), 1), patches=len(P),
               filament_changes=int(np.maximum(used.sum(1) - 1, 0).sum()), layers=int(len(used)))
    return paint, rep["filaments"], rep


def colour_print(path, colours=4, out_dir=None, filaments=None, **prep_kwargs):
    """The whole way: a textured model -> a printable part (printworthy.prep) -> colour.3mf.
    `filaments`: the colours you own, e.g. ["#FFFFFF", "#202020", "#C03020"]; otherwise the best
    `colours` (2 to 16) are chosen. Other arguments go to prep. -> dict, `ok` says if it worked."""
    from ..pipeline import prep
    from ..profiles import get_profile
    import trimesh
    k = len(filaments) if filaments else int(colours)
    if not 2 <= k <= MOST:
        raise ValueError(f"2 to {MOST} colours")
    src = source_colours(path)
    if src is None:
        return dict(ok=False, verdict=None, files={}, note="this file has no colours: no picture on its surface and no coloured points")
    r = prep(path, out_dir=out_dir, **prep_kwargs)
    res = dict(ok=False, verdict=r.get("verdict"), headline=r.get("headline"), files=r.get("files"), prep=r)
    if r.get("verdict") not in ("PASS", "WARN") or not r.get("transform"):
        return dict(res, note="the part did not become printable, so there is nothing to colour")
    mesh = trimesh.load(r["files"]["prep_stl"])
    paint, fil, rep = paint_part(mesh, src, r["transform"], colours, filaments)
    if len(fil) < 2:
        return dict(res, note="the model has only one colour")
    out = os.path.join(r["out_dir"], "colour.3mf")
    prof = get_profile(prep_kwargs.get("profile", "generic_fdm"))
    write_colour_3mf(mesh, paint, fil, out, os.path.splitext(os.path.basename(str(path)))[0], r.get("print_settings"), prof["bed_mm"])
    res["files"]["colour_3mf"] = out
    return dict(res, ok=True, colour=rep, note=(
        f"{len(fil)} filaments: " + ", ".join(f"{h} {s:g}%" for h, s in zip(fil, rep["share_pct"])) +
        f"; about {rep['filament_changes']} filament changes in {rep['layers']} layers of 0.2 mm"))
