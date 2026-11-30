"""Shared small utilities for printworthy.core.

Single home for helpers that were duplicated across the source tree (the audit
found ~4 copies of the decimation guard) plus the ascii-safe console helpers
every selftest / CLI entry uses on cp1252 Windows consoles.
"""
from __future__ import annotations


def weld_positions(mesh):
    """Geometry-only copy with vertices merged by POSITION (no vertex moves, no
    face added or removed). Textured GLB/OBJ exports duplicate every vertex
    along UV/normal seams, and trimesh keeps those copies apart while the mesh
    carries UV visuals -- so a sealed model reads as hundreds of separate open
    patches. Returns the input unchanged on any failure."""
    try:
        import trimesh
        w = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
        w.merge_vertices()
        return w
    except Exception:
        return mesh


def decimate(mesh, max_faces=6000):
    """Quadric-decimate to <= max_faces (compute safety). Handles both trimesh
    APIs (`face_count=` kwarg vs ratio positional). Never raises; returns the
    input unchanged on any failure or if already under the cap.

    Seam weld FIRST: quadric decimation of a seam-split mesh simplifies each UV
    island on its own and pulls the shared borders apart, shattering a sealed
    model into hundreds of open shards (every Meshy GLB over the ingress cap:
    wineglass 1 piece / 0 open edges -> 384 pieces / 11,228 open edges). The
    decimated output carries no visuals anyway, so welding costs nothing.

    NOTE (port): some source copies called `simplify_quadric_decimation(n)`
    positionally, which RAISES on trimesh >= 4 (positional arg is `percent`)
    and silently no-op'd via their try/except. This canonical version actually
    decimates; selftest inputs are all under the cap, so validated numbers are
    unchanged."""
    try:
        if len(mesh.faces) <= max_faces:
            return mesh
        src = weld_positions(mesh)
        try:
            m = src.simplify_quadric_decimation(face_count=max_faces)
        except TypeError:
            m = src.simplify_quadric_decimation(1 - max_faces / len(src.faces))
        if m is None or len(m.faces) == 0:
            return mesh
        return m
    except Exception:
        return mesh


def selftest() -> bool:
    """Regression for the seam-split shatter: a closed sphere split into 100
    UV-style charts must decimate to ONE closed piece, through the helper and
    through the real upload path (file -> load_and_guard -> seam weld). On the
    pre-fix code this read 86 pieces / ~1,470 open edges."""
    import os
    import tempfile
    import numpy as np
    import trimesh

    s = trimesh.creation.icosphere(subdivisions=5)
    c = s.triangles_center
    lon = np.floor((np.arctan2(c[:, 1], c[:, 0]) + np.pi) / (2 * np.pi) * 12).astype(int)
    lat = np.floor((c[:, 2] + 1) / 2 * 8).astype(int)
    chart = lon * 8 + lat
    V, F, base = [], [], 0
    for k in np.unique(chart):
        used, inv = np.unique(s.faces[chart == k], return_inverse=True)
        F.append(inv.reshape(-1, 3) + base)
        V.append(s.vertices[used])
        base += len(used)
    split = trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False)

    def topo(m):
        w = weld_positions(m)
        lab = trimesh.graph.connected_component_labels(
            w.face_adjacency, node_count=len(w.faces))
        _, cnt = np.unique(w.edges_sorted, axis=0, return_counts=True)
        return int(lab.max() + 1), int((cnt == 1).sum())

    ok = True
    pcs, opn = topo(decimate(split.copy(), 4000))
    say(f"[1] decimate(seam-split sphere): {pcs} piece(s), {opn} open edges")
    ok &= (pcs == 1 and opn == 0)
    from . import preflight_core as pc
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "split_sphere.ply")
        split.export(p)
        m, _ = pc.load_and_guard(p, decimate_faces=4000)
        pcs2, opn2 = topo(m)
        say(f"[2] load_and_guard(seam-split sphere): {len(m.faces)} faces, "
            f"{pcs2} piece(s), {opn2} open edges")
        ok &= (pcs2 == 1 and opn2 == 0 and len(m.faces) <= 4000)
    say("SEAM_WELD_SELFTEST", "PASS" if ok else "FAIL")
    return ok


def fmt_fos(x, prec=2):
    """Display form of a factor-of-safety. The FEM clips FOS to a 1e6 ceiling
    for unloaded elements (validated numerics, untouched); at the DISPLAY layer
    that sentinel means the load there was negligible — never show it raw."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if x != x or x >= 1e6:        # NaN, inf, or the unloaded-element ceiling
        return "n/a (load tiny)"
    return f"{x:.{prec}f}"


def ascii_console():
    """Make stdout/stderr survive cp1252 consoles (errors='replace'). Call at
    the top of every selftest / CLI entry point. Never raises."""
    import sys
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except Exception:
            pass


def say(*args, sep=" ", end="\n", file=None):
    """print() that never dies with UnicodeEncodeError on a cp1252 console."""
    import sys
    f = file if file is not None else sys.stdout
    text = sep.join(str(a) for a in args) + end
    try:
        f.write(text)
    except UnicodeEncodeError:
        enc = getattr(f, "encoding", None) or "ascii"
        f.write(text.encode(enc, errors="replace").decode(enc, errors="replace"))
