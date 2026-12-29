"""Warp pre-compensation: bend the part the opposite way before it is printed.

    precompensate(mesh, material="PLA", *, scale=None, iterations=1, ...) -> dict

`_print_fem.warp_analysis` predicts how the finished part curls when it comes off the bed. Here
that movement is subtracted from the part, so what comes off the bed is closer to the design. The
bent part is analysed again; if the prediction is not better than doing nothing, or the part no
longer passes the printability check, you get the original back with ok=False.

- The surface is divided finely first: only points can move, and a flat plate has just eight.
- The part must already lie the way it is printed (z up), as in prep.stl.
- Uncalibrated, the millimetres are a comparison and not a measurement: the model rather
  underestimates. Fit it to your printer with `printworthy calibrate`.
- Curling only. No thermal simulation, no splitting between layers.
"""

from __future__ import annotations

import numpy as np


_CLAIM_UNCAL = (
    "UNCALIBRATED / COMPARATIVE pre-compensation. CERTIFIED: sign + shape of the "
    "correction (the underlying FEM reproduces the Timoshenko bimetal closed form "
    "under refinement). NOT certified: an absolute millimetre. The warp field is a "
    "conservative LOWER bound (Q1 hex shear-locks), so expect UNDER-compensation "
    "until you fit the per-printer/filament scale on your own printed+measured "
    "coupon (printworthy.core._warp_calibrate). Applies only to released-curl thermal "
    "warp, not delamination or cure-shrinkage modes.")

_CLAIM_CAL = (
    "CALIBRATED pre-compensation for profile '{label}' (scale {scale:.3f}): "
    "magnitude fitted to your measured coupon; sign+shape from the validated FEM. "
    "Assumes one scale transfers across geometry (a 2nd coupon would confirm).")


def _refuse(mesh, note, *, applied_scale=1.0, uncalibrated=True):
    """Honest refusal: return the ORIGINAL mesh unchanged, ok=False."""
    return {
        "ok": False,
        "mesh": mesh,
        "applied_scale": float(applied_scale),
        "iterations": 0,
        "max_predeform_mm": 0.0,
        "predicted_residual_mm": None,
        "uncalibrated": bool(uncalibrated),
        "claim": _CLAIM_UNCAL,
        "note": note,
    }


def _interp_field(node_coords, U, query_pts, pitch_max, k=8):
    """Inverse-distance-weighted interpolation of the node field U onto query_pts.

    cKDTree over the FEM nodes (same import idiom as _fix_accurate.py:639). IDW
    over the k nearest nodes; a query point whose nearest node is beyond 2*pitch
    (outside the voxel hull) falls back to the single nearest node value.
    Returns (n_query, 3).
    """
    from scipy.spatial import cKDTree

    node_coords = np.asarray(node_coords, dtype=float)
    U = np.asarray(U, dtype=float)
    query_pts = np.asarray(query_pts, dtype=float)

    tree = cKDTree(node_coords)
    kk = int(min(k, len(node_coords)))
    d, idx = tree.query(query_pts, k=kk)
    if kk == 1:
        return U[np.atleast_1d(idx)]

    d = np.atleast_2d(d)
    idx = np.atleast_2d(idx)
    eps = 1e-9
    w = 1.0 / (d + eps)                          # (nq, kk)
    Uq = (w[:, :, None] * U[idx]).sum(axis=1) / w.sum(axis=1)[:, None]

    # vertices outside the voxel hull -> nearest node only (no smearing)
    far = d[:, 0] > (2.0 * float(pitch_max))
    if far.any():
        Uq[far] = U[idx[far, 0]]
    return Uq


def _finer(mesh, most=60_000):
    """The same surface with edges short enough to bend: a 60th of the size, or as short as
    `most` faces allow."""
    import trimesh
    size = float(np.max(mesh.extents))
    edge = max(size / 60, (float(mesh.area) * 4 / 3 ** 0.5 / most * 2) ** 0.5)
    if len(mesh.edges_unique_length) and mesh.edges_unique_length.max() <= edge:
        return mesh.copy()
    from .print_ready import to_manifold, to_trimesh
    m = to_manifold(mesh)
    if m is not None:                                  # keeps the solid closed
        return to_trimesh(m.refine_to_length(edge))
    V, F = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, edge)
    return trimesh.Trimesh(V, F)


def precompensate(mesh, material="PLA", *, build_dir=None, scale=None,
                  iterations=1, calibration_label=None,
                  max_predeform_frac=0.05, max_elem=2500):
    """Pre-deform `mesh` against its predicted released-curl warp field.

    Returns {ok, mesh, applied_scale, iterations, max_predeform_mm,
             predicted_residual_mm, uncalibrated, claim, note}. Never raises;
    an honest refusal returns the ORIGINAL mesh with ok=False.

    build_dir : must be None (+z build axis) in v1 -- a non-default axis is
                REFUSED (the reorient transform is not threaded out of the
                keep_field field yet; see module docstring SCOPE LIMIT).
    scale     : override the calibration scale k. None -> use
                _warp_calibrate.get_scale(resolved_material, calibration_label),
                which defaults to (1.0, None) when uncalibrated.
    max_predeform_frac : per-vertex displacement magnitude cap, as a fraction of
                part height, so a bad scale can never grossly distort the part.
    max_elem  : SOLID-element cap for each FEM pass; hard-limited to 2500.
    """
    # --- lazy imports ----
    from . import _print_fem as pf
    from . import _warp_calibrate as wc
    from . import _printability as printab

    # --- scope guard: +z only in v1 -----------------------------------------
    if build_dir is not None:
        return _refuse(
            mesh,
            "REFUSED: warp pre-compensation v1 supports only the default +z build "
            "axis (build_dir=None). A non-default build_dir rotates the mesh about "
            "its centroid before the FEM voxelizes it, so the returned displacement "
            "field lives in a rotated frame; applying it to the original mesh would "
            "silently mis-place the correction. Reorient to +z, or wait for the "
            "reorient-transform threading (follow-up).")

    iters = int(max(1, min(3, iterations)))          # hard cap 1..3
    me = int(min(max_elem, 2500))                    # keeps one analysis small

    try:
        orig = _finer(mesh)
        orig_V = np.asarray(orig.vertices, dtype=float)
    except Exception as e:
        return _refuse(mesh, f"REFUSED: mesh has no usable vertices ({type(e).__name__}: {e}).")

    # part height (for the safety clamp): +z extent
    try:
        zext = float(orig_V[:, 2].max() - orig_V[:, 2].min())
    except Exception:
        zext = 0.0
    disp_cap = max_predeform_frac * zext if zext > 0 else np.inf

    def _analyze(mesh_geo):
        """Run the public FEM, return (u_at_verts, res_data) or (None, reason)."""
        res = pf.warp_analysis(mesh_geo, material=material, build_dir=None,
                               max_elem=me, keep_field=True)
        if not res.get("ok"):
            return None, res.get("reason", "FEM refused")
        node_coords = res.get("node_coords_mm")
        U = res.get("u_field_mm")
        if node_coords is None or U is None:
            return None, "keep_field did not return the displacement field"
        pitch = res.get("pitch_mm", (1.0, 1.0, 1.0))
        pitch_max = float(max(pitch))
        q = np.asarray(mesh_geo.vertices, dtype=float)
        u_v = _interp_field(node_coords, U, q, pitch_max)
        return u_v, res.data

    # --- pass 0: uncompensated field u(orig) --------------------------------
    u_at_cur, data0 = _analyze(orig)
    if u_at_cur is None:
        return _refuse(orig, f"REFUSED: warp FEM could not analyze the input mesh ({data0}).")

    # resolve calibration scale from the RESOLVED material name the FEM reported
    resolved_material = data0.get("material", material)
    if scale is not None:
        k = float(scale)
        cal_label = None
    else:
        k, cal_label = wc.get_scale(resolved_material, calibration_label)
        k = float(k)
    uncalibrated = cal_label is None

    # uncompensated predicted residual = how far the released part drifts from
    # the design if we do NOTHING (max per-vertex warp magnitude).
    residual_uncomp = float(np.linalg.norm(u_at_cur, axis=1).max()) if u_at_cur.size else 0.0

    def _clamp(disp):
        """Clamp per-vertex displacement magnitude to disp_cap."""
        if not np.isfinite(disp_cap):
            return disp
        n = np.linalg.norm(disp, axis=1)
        over = n > disp_cap
        if over.any():
            disp = disp.copy()
            disp[over] *= (disp_cap / (n[over] + 1e-30))[:, None]
        return disp

    # --- fixed-point iteration ----------------------------------------------
    #   cur = orig - k*u(cur);  each pass re-solves the field of the new cur.
    #   After the loop, u_at_cur == u(cur_final), so the printed part is
    #   cur + u(cur_final) and its drift from the design is measurable directly.
    cur = orig
    cur_V = orig_V
    fem_fail = None
    for _ in range(iters):
        disp = _clamp(k * u_at_cur)
        cur_V = orig_V - disp
        cur = orig.copy()
        cur.vertices = cur_V
        u_next, _d = _analyze(cur)
        if u_next is None:
            fem_fail = _d
            break
        u_at_cur = u_next

    if fem_fail is not None:
        return _refuse(
            orig,
            f"REFUSED: FEM could not analyze the pre-deformed mesh ({fem_fail}); "
            "not shipping an unverified compensation.",
            applied_scale=k, uncalibrated=uncalibrated)

    max_predeform_mm = float(np.linalg.norm(cur_V - orig_V, axis=1).max()) if cur_V.size else 0.0

    # predicted post-comp residual: the released precompensated part is
    # cur + u(cur); its drift from the ORIGINAL design is the honest residual.
    printed_comp = cur_V + u_at_cur
    residual_comp = float(np.linalg.norm(printed_comp - orig_V, axis=1).max()) if cur_V.size else 0.0

    # --- zero-CTE / zero-field no-op ----------------------------------------
    if max_predeform_mm == 0.0:
        return {
            "ok": True,
            "mesh": orig,
            "applied_scale": k,
            "iterations": iters,
            "max_predeform_mm": 0.0,
            "predicted_residual_mm": round(residual_comp, 6),
            "uncalibrated": uncalibrated,
            "claim": _CLAIM_UNCAL if uncalibrated else _CLAIM_CAL.format(label=cal_label, scale=k),
            "note": ("no-op: predicted warp field is ~0 (e.g. zero-CTE material or "
                     "no through-thickness eigenstrain gradient) -- input returned "
                     "unchanged. [uncalibrated/comparative]"),
        }

    # --- printability gate on the DEFORMED mesh (hard rollback on FAIL) ------
    try:
        pr = printab.assess_printability(cur, assume_unit="mm")
        verdict = pr.get("verdict", "PASS")
    except Exception as e:                              # assess is pure, but be safe
        verdict, pr = "FAIL", {"plain_summary": f"printability check errored: {e}"}
    if verdict == "FAIL":
        return _refuse(
            orig,
            "ROLLED BACK to the original mesh: pre-compensation produced an "
            "UNPRINTABLE result (printability verdict FAIL: "
            f"{pr.get('plain_summary', 'see issues')}). The original "
            "is better than a part that does not print.",
            applied_scale=k, uncalibrated=uncalibrated)

    # --- never-worse rollback -----------------------------------------------
    if residual_comp >= residual_uncomp - 1e-12:
        return _refuse(
            orig,
            "ROLLED BACK to the original mesh: predicted post-compensation "
            f"residual ({residual_comp:.4g} mm) is NOT better than doing nothing "
            f"({residual_uncomp:.4g} mm) -- the model does not gain here, so the "
            "input is returned unchanged rather than distorted for no benefit. "
            "[uncalibrated/comparative]",
            applied_scale=k, uncalibrated=uncalibrated)

    drop = residual_uncomp / (residual_comp + 1e-30)
    note = (
        f"pre-compensated at scale k={k:.3f} "
        f"({'uncalibrated default' if uncalibrated else f'calibrated profile {cal_label!r}'}); "
        f"{iters} fixed-point iteration(s); max pre-deform {max_predeform_mm:.4g} mm "
        f"(cap {disp_cap if np.isfinite(disp_cap) else float('inf'):.4g} mm = "
        f"{max_predeform_frac:.0%} of {zext:.4g} mm height). "
        f"Predicted released-part drift from design: {residual_uncomp:.4g} mm "
        f"uncompensated -> {residual_comp:.4g} mm compensated (~{drop:.1f}x better). "
        f"Printability verdict on the deformed mesh: {verdict}. "
        "[uncalibrated/comparative -- calibrate on your own printed coupon for absolute mm]"
    )

    return {
        "ok": True,
        "mesh": cur,
        "applied_scale": k,
        "iterations": iters,
        "max_predeform_mm": round(max_predeform_mm, 6),
        "predicted_residual_mm": round(residual_comp, 6),
        "uncalibrated": uncalibrated,
        "claim": _CLAIM_UNCAL if uncalibrated else _CLAIM_CAL.format(label=cal_label, scale=k),
        "note": note,
    }
