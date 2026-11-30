"""Certificate baseline against the UPLOADED file, not the analysis copy.

The repair's deviation certificate (`_fix_accurate.deviation_certificate`) is
measured against the mesh the fixer was handed: the welded, possibly decimated
analysis copy. Anything printworthy's own processing did BEFORE the fix is
invisible to it. That blind spot is how a Meshy GLB shattered into 384 shards
by ingress decimation still certified "100% of the surface kept, 0.000 mm".

This module re-measures the delivered result against the user's own file:

  geometry  : % of the uploaded surface within the certificate tolerance of the
              output, and the max/p99 coverage deviation (upload surface ->
              output; EXACT point-to-surface, queried against the small output
              mesh only, so it never builds a BVH over a large upload).
              The reverse drift (output -> upload) is approximated against a
              dense KD sample of the upload (audit only; spacing disclosed).
  topology  : separate pieces, watertightness and open edges, upload vs output,
              plus the surface-area ratio. Geometry alone cannot see a
              shatter-and-seal (the shard caps sit inside hairline cracks right
              next to the original surface); piece counts can.

Pure, never raises: on any failure returns {"ok": False, "error": ...}.
"""
from __future__ import annotations

import os

import numpy as np

# The fix may legitimately REMOVE pieces (debris, re-joined shards) but should
# never ADD them; a few may appear where decimation cuts a hairline bridge.
FRAGMENT_MIN_ADDED = 3          # absolute floor for "the output fragmented"
FRAGMENT_REL_ADDED = 0.10       # ... and relative to the upload's piece count
KEPT_DROP_FLAG_PTS = 5.0        # vs-upload kept% this far below the repair-step %


def _pieces(m) -> int:
    import trimesh
    if m is None or len(m.faces) == 0:
        return 0
    lab = trimesh.graph.connected_component_labels(
        m.face_adjacency, node_count=len(m.faces))
    return int(lab.max() + 1)


def _open_edges(m) -> int:
    es = np.asarray(m.edges_sorted)
    if len(es) == 0:
        return 0
    _, c = np.unique(es, axis=0, return_counts=True)
    return int((c == 1).sum())


def load_upload(src):
    """The user's file as a position-welded, geometry-only mesh (no decimation)."""
    import trimesh
    from ._mesh_util import weld_positions
    if isinstance(src, (str, os.PathLike)):
        m = trimesh.load(str(src), force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            geoms = [g for g in m.geometry.values() if hasattr(g, "faces")]
            if not geoms:
                return None
            m = trimesh.util.concatenate(geoms)
    else:
        m = src
    if m is None or not hasattr(m, "faces") or len(m.faces) == 0:
        return None
    return weld_positions(m)


def is_fragmented(upload_pieces: int, output_pieces: int) -> bool:
    added = output_pieces - upload_pieces
    return added >= max(FRAGMENT_MIN_ADDED, FRAGMENT_REL_ADDED * upload_pieces)


def upload_baseline(src, out, scale: float, *, n_samp: int = 20000,
                    unchanged_tol_frac: float = 0.002, kd_samples: int = 300_000,
                    repair_step_kept_pct=None, seed: int = 0) -> dict:
    """Measure the delivered mesh `out` (analysis mm frame) against the upload.

    src    : the uploaded file path, or the caller's original in-memory mesh.
    out    : the mesh printworthy delivers (same frame as the fixer's input).
    scale  : the factor that took the analysis copy into its mm frame
             (pipeline: print_mm / longest extent; a pure scale, no shift).
    """
    res = {"ok": False}
    try:
        import trimesh
        from scipy.spatial import cKDTree
        from ._mesh_util import weld_positions

        up = load_upload(src)
        if up is None:
            res["error"] = "upload unreadable"
            return res
        up.apply_scale(float(scale))
        diag = float(np.linalg.norm(up.bounds[1] - up.bounds[0]))
        if not diag > 0:
            res["error"] = "degenerate upload bounds"
            return res
        tol = unchanged_tol_frac * diag

        # coverage: uploaded surface -> delivered mesh (exact, small target)
        s, _ = trimesh.sample.sample_surface(up, int(n_samp), seed=seed)
        _, d2, _ = out.nearest.on_surface(np.asarray(s, dtype=np.float64))

        # drift: delivered vertices -> uploaded surface (KD approximation)
        dense, _ = trimesh.sample.sample_surface(up, int(kd_samples), seed=seed + 1)
        dense = np.vstack([np.asarray(dense), np.asarray(up.vertices)])
        d1, _ = cKDTree(dense).query(np.asarray(out.vertices, dtype=np.float64), k=1)
        spacing = float(np.sqrt(up.area / max(len(dense), 1)))

        ow = weld_positions(out)
        up_pcs, out_pcs = _pieces(up), _pieces(ow)
        kept = float((d2 <= tol).mean()) * 100.0
        res.update(
            ok=True,
            upload_faces=int(len(up.faces)), output_faces=int(len(ow.faces)),
            upload_pieces=up_pcs, output_pieces=out_pcs,
            pieces_added=int(out_pcs - up_pcs),
            fragmented=bool(is_fragmented(up_pcs, out_pcs)),
            upload_watertight=bool(up.is_watertight),
            output_watertight=bool(ow.is_watertight),
            upload_open_edges=_open_edges(up),
            area_ratio=round(float(ow.area / up.area), 4) if up.area > 0 else None,
            surface_kept_pct=round(kept, 2),
            max_deviation_mm=round(float(d2.max()), 4),
            p99_deviation_mm=round(float(np.percentile(d2, 99)), 4),
            drift_max_mm_approx=round(float(d1.max()), 4),
            drift_sample_spacing_mm=round(spacing, 4),
            tol_mm=round(tol, 4), n_samp=int(n_samp),
            method=("coverage exact (upload samples -> output surface); drift "
                    "approximate (output vertices -> dense upload samples)"),
        )
        if isinstance(repair_step_kept_pct, (int, float)):
            res["kept_drop_pts"] = round(float(repair_step_kept_pct) - kept, 2)
            res["kept_dropped"] = bool(res["kept_drop_pts"] >= KEPT_DROP_FLAG_PTS)
        return res
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        return res


def baseline_line(ub: dict) -> str:
    """One buyer-facing line, measured against the uploaded file. '' if absent."""
    try:
        if not (isinstance(ub, dict) and ub.get("ok")):
            return ""
        line = (f"Compared with your uploaded file: {ub['surface_kept_pct']:.0f}% of "
                f"its surface kept within {ub['tol_mm']:.2f} mm, max deviation "
                f"{ub['max_deviation_mm']:.3f} mm")
        if ub.get("fragmented"):
            line += (f" -- but the result is in {ub['output_pieces']} separate "
                     f"pieces where your file had {ub['upload_pieces']}")
        return line + "."
    except Exception:
        return ""


def selftest(verbose: bool = True) -> bool:
    """Controls for the baseline itself:
      [1] identity: a mesh vs itself -> ~100% kept, ~0 mm, nothing flagged.
      [2] shatter-and-seal (the failure this exists for): a sphere cut into
          100 charts, each chart sealed into its own closed shell by capping
          its border -> geometry still reads near-faithful, but `fragmented`
          MUST fire.
      [3] lost surface: half the sphere deleted -> kept% must drop to ~50%.
    """
    import trimesh

    def say(*a):
        if verbose:
            print(*a)

    s = trimesh.creation.icosphere(subdivisions=4, radius=30.0)
    ok = True

    ub = upload_baseline(s, s.copy(), 1.0, n_samp=5000, kd_samples=50000)
    say(f"[1] identity: kept {ub.get('surface_kept_pct')}%, max "
        f"{ub.get('max_deviation_mm')} mm, pieces {ub.get('upload_pieces')}->"
        f"{ub.get('output_pieces')}, fragmented={ub.get('fragmented')}")
    ok &= bool(ub.get("ok") and ub["surface_kept_pct"] >= 99.9
               and ub["max_deviation_mm"] < 1e-6 and not ub["fragmented"])

    # [2] shatter-and-seal: per-chart shells closed by a fan cap at the centroid
    c = s.triangles_center
    lon = np.floor((np.arctan2(c[:, 1], c[:, 0]) + np.pi) / (2 * np.pi) * 12).astype(int)
    lat = np.floor((c[:, 2] / 30.0 + 1) / 2 * 8).astype(int)
    chart = lon * 8 + lat
    shards = []
    for k in np.unique(chart):
        sub = s.submesh([np.flatnonzero(chart == k)], append=True)
        es = sub.edges_sorted
        u, inv, cnt = np.unique(es, axis=0, return_inverse=True, return_counts=True)
        border = sub.edges[cnt[inv] == 1]           # oriented boundary edges
        apex = sub.vertices.mean(axis=0) * 0.97     # cap apex just inside
        V = np.vstack([sub.vertices, apex])
        cap = np.column_stack([border[:, 1], border[:, 0],
                               np.full(len(border), len(V) - 1)])
        shards.append(trimesh.Trimesh(V, np.vstack([sub.faces, cap]), process=False))
    sealed = trimesh.util.concatenate(shards)
    ub = upload_baseline(s, sealed, 1.0, n_samp=5000, kd_samples=50000)
    say(f"[2] shatter-and-seal: kept {ub.get('surface_kept_pct')}%, max "
        f"{ub.get('max_deviation_mm')} mm, pieces {ub.get('upload_pieces')}->"
        f"{ub.get('output_pieces')}, area x{ub.get('area_ratio')}, "
        f"fragmented={ub.get('fragmented')}")
    ok &= bool(ub.get("ok") and ub["fragmented"] and ub["output_pieces"] >= 50)

    # [3] lost surface: keep only the upper hemisphere
    half = s.submesh([np.flatnonzero(s.triangles_center[:, 2] > 0)], append=True)
    ub = upload_baseline(s, half, 1.0, n_samp=5000, kd_samples=50000)
    say(f"[3] lost half: kept {ub.get('surface_kept_pct')}%, max "
        f"{ub.get('max_deviation_mm')} mm")
    ok &= bool(ub.get("ok") and 40.0 <= ub["surface_kept_pct"] <= 60.0
               and ub["max_deviation_mm"] > 10.0)

    say("UPLOAD_BASELINE_SELFTEST", "PASS" if ok else "FAIL")
    return ok
