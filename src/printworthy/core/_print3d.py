"""3D-printing geometry helpers: overhang, orientation, hollowing, estimates.

  optimize_orientation : the build orientation that MINIMIZES support material
                         (overhang area x drop height). It ignores the bed; the
                         shipped pose comes from print_ready.stand_on_bed.
  overhang_analysis    : per-face overhang severity at a given orientation.
  printability_report  : watertight / manifold / bbox / min wall thickness / support%.

Permissive: numpy / scipy / trimesh. NO GPL.
"""
import numpy as np
import trimesh


# ---------------------------------------------------------------------------
#  overhang / support model
# ---------------------------------------------------------------------------
def _face_overhang(mesh, up, crit_deg=45.0):
    """Per-face overhang severity in [0,1] for build direction `up` (layers stack
    along +up; the build plate is the min-up face). A DOWNWARD-facing face is
    self-supporting if its angle from horizontal >= crit; below that it needs
    support. severity = how far below the critical angle (0 = ok, 1 = facing
    straight down). Returns (severity (F,), needs_support (F,) bool)."""
    up = np.asarray(up, float); up /= np.linalg.norm(up) + 1e-12
    n = np.asarray(mesh.face_normals, float)
    ndu = n @ up                                   # >0 up-facing, <0 down-facing
    crit = np.radians(crit_deg)
    # face angle from horizontal = 90 - angle(n, up); overhang if that < crit_deg
    # i.e. angle(n,up) > 90 - crit  AND down-facing (ndu<0)
    cos_thresh = -np.cos(crit)                     # ndu below this => overhang
    needs = ndu < cos_thresh
    # severity: 0 at the threshold, 1 at straight-down (ndu=-1)
    sev = np.clip((cos_thresh - ndu) / (1.0 + cos_thresh + 1e-12), 0, 1)
    sev[~needs] = 0.0
    return sev, needs


def support_cost(mesh, up, crit_deg=45.0):
    """Estimated support material for build direction `up` = sum over overhang
    faces of (face area x severity x drop-height-to-base). Lower = less support."""
    up = np.asarray(up, float); up /= np.linalg.norm(up) + 1e-12
    sev, needs = _face_overhang(mesh, up, crit_deg)
    if not needs.any():
        return 0.0
    area = np.asarray(mesh.area_faces, float)
    h = np.asarray(mesh.triangles_center, float) @ up
    base = float(h.min())
    drop = np.clip(h - base, 0, None)              # height above the build plate
    return float(np.sum(area[needs] * sev[needs] * drop[needs]))


def _candidate_ups(mesh, n_sphere=80):
    """Candidate build-up directions: convex-hull face normals (natural flat
    rest-bases, both signs) + a Fibonacci sphere sampling."""
    cands = []
    try:
        hull = mesh.convex_hull
        hn = np.asarray(hull.face_normals, float)
        cands.extend(list(hn)); cands.extend(list(-hn))
    except Exception:
        pass
    # Fibonacci sphere
    i = np.arange(n_sphere) + 0.5
    phi = np.arccos(1 - 2 * i / n_sphere)
    th = np.pi * (1 + 5 ** 0.5) * i
    fib = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    cands.extend(list(fib))
    C = np.array(cands)
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
    # dedup near-duplicates
    keep, seen = [], []
    for c in C:
        if all(abs(c @ s) < 0.997 for s in seen):
            seen.append(c); keep.append(c)
    return np.array(keep)


def _orient_score(mesh, up, crit_deg, area_tot, diag, w_height):
    """SUPPORT material is PRIMARY (support_frac in [0,1]); part height is a small
    secondary tiebreaker (lower = fewer layers = faster). Returns (score, sfrac,
    height)."""
    sev, needs = _face_overhang(mesh, up, crit_deg)
    sfrac = float(np.sum(np.asarray(mesh.area_faces)[needs]) / (area_tot + 1e-12))
    h = np.asarray(mesh.vertices, float) @ (up / (np.linalg.norm(up) + 1e-12))
    height = float(h.max() - h.min())
    score = sfrac + w_height * (height / (diag + 1e-9))   # sfrac dominates
    return score, sfrac, height


def optimize_orientation(mesh, crit_deg=45.0, w_height=0.04, w_strength=0.0,
                         field_dir=None, n_sphere=160, refine=True, verbose=False):
    """Build orientation (up vector) minimizing SUPPORT material (primary) + a
    `w_height` term (shorter part = fewer layers = faster). `refine`: local search
    around the best candidate for a continuous optimum. Returns dict {up,
    support_frac, height, transform}."""
    cands = _candidate_ups(mesh, n_sphere)
    area_tot = float(mesh.area); diag = float(np.linalg.norm(mesh.extents))
    best = None
    for up in cands:
        score, sfrac, height = _orient_score(mesh, up, crit_deg, area_tot, diag, w_height)
        if w_strength > 0 and field_dir is not None:
            fd = np.asarray(field_dir, float); fd /= np.linalg.norm(fd) + 1e-12
            score += w_strength * abs(fd @ up)
        if best is None or score < best[0]:
            best = (score, np.asarray(up, float), sfrac, height)
    # continuous refinement: jitter the best up over a shrinking cone
    if refine:
        rng = np.random.default_rng(0)
        up = best[1].copy()
        for step in (0.25, 0.12, 0.05, 0.02):
            improved = True
            while improved:
                improved = False
                for _ in range(24):
                    cand = up + step * rng.standard_normal(3)
                    cand /= np.linalg.norm(cand) + 1e-12
                    s, sf, ht = _orient_score(mesh, cand, crit_deg, area_tot, diag, w_height)
                    if s < best[0] - 1e-9:
                        best = (s, cand, sf, ht); up = cand; improved = True
    _, up, sfrac, height = best
    if verbose:
        print(f"  best up={up.round(3)} support_frac={100*sfrac:.1f}% height={height:.1f}")
    return {"up": up, "support_frac": float(sfrac), "height": float(height),
            "transform": trimesh.geometry.align_vectors(up, [0, 0, 1.0])}


def print_estimate(body, up, layer_mm=0.2, wall_mm=2.0, speed_mm_s=50.0,
                   infill=0.15, hollow=True):
    """Rough print time + material estimate for `body` built along `up`.
    Material = shell walls + infill (or solid). Time ~ extruded length / speed.
    Returns dict (cm3, grams@PLA, layers, hours)."""
    up = np.asarray(up, float); up /= np.linalg.norm(up) + 1e-12
    h = np.asarray(body.vertices, float) @ up
    height = float(h.max() - h.min())
    layers = max(1, int(np.ceil(height / layer_mm)))
    v_solid = float(body.volume) if body.is_watertight else float(body.bounding_box.volume) * 0.4
    if hollow:
        # wall shell + infill of the cavity
        sinfo = {}
        try:
            _, sinfo = hollow_shell(body, wall_mm=wall_mm)
        except Exception:
            pass
        saved = sinfo.get("material_saved_pct", 60.0) / 100.0
        v_wall = v_solid * (1 - saved)
        v_used = v_wall + v_solid * saved * infill
    else:
        v_used = v_solid
    cm3 = v_used / 1000.0
    grams = cm3 * 1.24                          # PLA density ~1.24 g/cm3
    # FDM time heuristic: extrusion time + per-layer overhead. ~0.12 h/cm3 of
    # extruded material (perimeters+infill at typical 50mm/s, 0.2mm) + layer accel.
    hours = cm3 * 0.12 + layers * 0.0025
    return {"layers": layers, "height_mm": round(height, 1),
            "material_cm3": round(cm3, 2), "grams_PLA": round(grams, 1),
            "est_hours": round(hours, 2)}


# ---------------------------------------------------------------------------
#  printability report
# ---------------------------------------------------------------------------
def min_wall_thickness(mesh, n_samples=2000):
    """Estimate the minimum wall thickness via the Shape Diameter Function: cast a
    ray inward from sample points along -normal, distance to the far side. The min
    over samples ~ thinnest wall (sub-nozzle-width walls fail to print)."""
    try:
        rmi = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    except Exception:
        rmi = mesh.ray
    idx = np.random.default_rng(0).choice(len(mesh.faces), min(n_samples, len(mesh.faces)), replace=False)
    origins = mesh.triangles_center[idx] - 1e-4 * mesh.face_normals[idx]
    dirs = -mesh.face_normals[idx]
    try:
        locs, ray_idx, _ = rmi.intersects_location(origins, dirs, multiple_hits=False)
    except Exception:
        return float("nan")
    if len(locs) == 0:
        return float("nan")
    d = np.linalg.norm(locs - origins[ray_idx], axis=1)
    d = d[d > 1e-5]
    return float(np.percentile(d, 1)) if len(d) else float("nan")


def printability_report(mesh, nozzle=0.4, oriented_up=None, crit_deg=45.0):
    """Watertight/manifold/feature checks + support estimate. `nozzle` = nozzle
    width in the mesh's units (set the mesh to mm). Returns a dict."""
    ext = mesh.bounding_box.extents
    rep = {
        "watertight": bool(mesh.is_watertight),
        "manifold": bool(mesh.is_winding_consistent and mesh.is_watertight),
        "n_faces": int(len(mesh.faces)),
        "bbox_mm": [round(float(x), 2) for x in ext],
        "volume_mm3": round(float(mesh.volume), 2) if mesh.is_watertight else None,
    }
    mw = min_wall_thickness(mesh)
    rep["min_wall_mm"] = round(mw, 3) if np.isfinite(mw) else None
    rep["thin_walls"] = (mw < 2 * nozzle) if np.isfinite(mw) else None
    if oriented_up is not None:
        _, needs = _face_overhang(mesh, oriented_up, crit_deg)
        rep["support_frac"] = round(float(np.sum(mesh.area_faces[needs]) / mesh.area), 3)
    return rep


# ---------------------------------------------------------------------------
#  EI/field connection: curved-layer (non-planar) toolpaths
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
#  hollowing / uniform-wall shell (material savings)
# ---------------------------------------------------------------------------
def hollow_shell(body, wall_mm=2.0, pitch_mm=None, drain_dir=None, drain_diam_mm=0.0):
    """Hollow a watertight solid to a UNIFORM-thickness shell (the #1 material/time
    saver in printing). Voxel-erode the solid by `wall_mm` and keep solid MINUS
    eroded -> a closed shell with an inner cavity. Optional drain hole (resin
    prints) along -drain_dir. Returns (shell_mesh, info). Robust (voxel-based, so
    no self-intersection like naive vertex offset on thin/concave parts)."""
    if not body.is_watertight:
        return body, {"ok": False, "reason": "input not watertight"}
    pitch = pitch_mm or max(wall_mm / 3.0, float(body.extents.max()) / 220.0)
    n_erode = max(1, int(round(wall_mm / pitch)))
    try:
        from scipy.ndimage import binary_erosion
        vox = body.voxelized(pitch=pitch).fill()
        mat = np.asarray(vox.matrix, bool)
        eroded = binary_erosion(mat, iterations=n_erode)
        if not eroded.any():
            return body, {"ok": False, "reason": "wall too thick (nothing left to hollow)"}
        inner = trimesh.voxel.VoxelGrid(eroded, transform=vox.transform).marching_cubes
        inner.fix_normals()
        inner_in = inner.copy(); inner_in.invert()           # cavity wall faces inward
        shell = trimesh.util.concatenate([body, inner_in])
        v_solid = float(body.volume)
        # material savings from the robust VOXEL-COUNT ratio (mesh volume of the
        # fine inner marching-cubes is unreliable; voxel counts are exact).
        saved_frac = float(eroded.sum()) / max(float(mat.sum()), 1.0)
        info = {"ok": True, "wall_mm": wall_mm,
                "solid_cm3": round(v_solid / 1000, 2),
                "shell_cm3": round(v_solid * (1 - saved_frac) / 1000, 2),
                "material_saved_pct": round(100 * saved_frac, 1)}
    except Exception as e:
        return body, {"ok": False, "reason": str(e)}
    if drain_diam_mm > 0 and drain_dir is not None:
        try:
            g = np.asarray(drain_dir, float); g /= np.linalg.norm(g) + 1e-12
            ctr = body.centroid - g * (body.extents.max())
            cyl = trimesh.creation.cylinder(radius=drain_diam_mm / 2,
                                            height=2 * body.extents.max())
            cyl.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], g))
            cyl.apply_translation(ctr)
            shell = shell.difference(cyl)
            info["drain_hole_mm"] = drain_diam_mm
        except Exception:
            pass
    return shell, info


# ---------------------------------------------------------------------------
#  full print-optimized pipeline
# ---------------------------------------------------------------------------


def _lay_flat(body, up):
    """Return a copy of `body` rotated so `up`->+Z and resting on z=0 (print-ready)."""
    b = body.copy()
    b.apply_transform(trimesh.geometry.align_vectors(np.asarray(up, float), [0, 0, 1.0]))
    b.apply_translation([0, 0, -float(b.vertices[:, 2].min())])
    return b


