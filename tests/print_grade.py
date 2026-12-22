"""Independent print grader. Deliberately does NOT import printworthy.

Grades an STL the way a slicer receives it: 32-bit coordinates, vertices matched by position.
A file is GOOD only if every one of these holds:
  sealed    every edge has exactly two faces, consistent winding, positive volume
  solid     manifold3d accepts it
  slicer    PrusaSlicer reports it manifold with nothing to repair, and slices it
  one part  every piece reaches the bed or touches one that does; nothing hangs in the air
  stands    the centre of mass sits over the first layer's footprint, so it does not topple,
            and at least 15 mm2 touches the bed
  material  at 100 % infill the slicer lays down >= 95 % of the model's volume
            (walls too thin to extrude simply vanish from the g-code)

usage: print_grade.py [--jobs 4] [--json out.json] file.stl [file.stl ...]
Set PRINTWORTHY_SLICER to the prusa-slicer-console path if it is not on PATH."""
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

MATERIAL_MIN = 0.95
CONTACT_MIN = 15.0      # mm2; judgement call, about a 4 x 4 mm patch


def find_slicer():
    env = os.environ.get("PRINTWORTHY_SLICER")
    if env and os.path.exists(env):
        return env
    return shutil.which("prusa-slicer-console") or shutil.which("prusa-slicer")


def hanging(m, touch=0.12):
    """Pieces that neither reach the bed nor touch (within a line's squish) a piece that does."""
    import numpy as np, trimesh
    from scipy.spatial import cKDTree
    parts = m.split(only_watertight=False)
    if len(parts) < 2:
        return 0
    pts = [np.vstack([c.vertices, trimesh.sample.sample_surface(c, min(60000, 2000 + int(c.area * 8)), seed=0)[0]]) for c in parts]
    trees, floor = [cKDTree(p) for p in pts], m.bounds[0][2] + 0.3
    held = {i for i, c in enumerate(parts) if c.bounds[0][2] < floor}
    todo = list(held)
    while todo:
        i = todo.pop()
        for j in set(range(len(parts))) - held:
            a, b = (i, j) if len(pts[i]) < len(pts[j]) else (j, i)
            if np.isfinite(trees[b].query(pts[a], distance_upper_bound=touch)[0]).any():
                held.add(j); todo.append(j)
    return len(parts) - len(held)


def geometry(path):
    import numpy as np, trimesh, manifold3d as M
    m = trimesh.load(path, force="mesh")                 # STL load welds by position
    e = m.edges
    s = np.sort(e, axis=1)
    _, inv, c = np.unique(s, axis=0, return_inverse=True, return_counts=True)
    turn = np.bincount(inv.ravel(), weights=np.where(e[:, 0] < e[:, 1], 1, -1))
    r = dict(tris=len(m.faces), open_edges=int((c == 1).sum()), touching_edges=int((c > 2).sum()),
             flipped_edges=int(((c == 2) & (turn != 0)).sum()), volume=float(m.volume),
             pieces=int(m.body_count), size=[round(float(x), 2) for x in m.extents])
    st = M.Manifold(M.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32))).status()
    r["solid"] = st == M.Error.NoError
    # first layer (0.2 mm, sampled at its middle): area, and is the centre of mass over its hull?
    r["contact_mm2"], r["stands"] = 0.0, False
    sec = m.section([0, 0, 1], [0, 0, float(m.bounds[0][2]) + 0.1])
    if sec is not None:
        import shapely.geometry as G, shapely.ops as O
        rings = [G.Polygon(d[:, :2]).buffer(0) for d in sec.discrete if len(d) > 3]
        foot = O.unary_union(rings) if rings else None
        if foot is not None and not foot.is_empty:
            r["contact_mm2"] = round(float(foot.area), 2)
            r["stands"] = bool(foot.convex_hull.contains(G.Point(*m.center_mass[:2])) and foot.area >= CONTACT_MIN)
    r["hanging"] = hanging(m)
    r["sealed"] = not (r["open_edges"] or r["touching_edges"] or r["flipped_edges"]) and r["volume"] > 0
    return r


def slicer(path, exe, timeout=170):
    r = {}
    p = subprocess.run([exe, "--info", path], capture_output=True, text=True, timeout=60)
    info = dict(re.findall(r"^\s*(\w+)\s*=\s*(\S+)", p.stdout, re.M))
    r["info"] = {k: info[k] for k in info if k in ("manifold", "open_edges", "degenerate_facets", "edges_fixed",
                 "facets_removed", "facets_reversed", "backwards_edges", "number_of_parts", "volume")}
    d = tempfile.mkdtemp(prefix="pw_grade_")
    try:
        g = os.path.join(d, "o.gcode")
        p = subprocess.run([exe, "--export-gcode", "--fill-density", "100%", "--fill-pattern", "rectilinear",
                            "--layer-height", "0.2", "--first-layer-height", "0.2", "--nozzle-diameter", "0.4", "--filament-diameter", "1.75",
                            "--skirts", "0", "--brim-width", "0", "--bed-shape", "0x0,300x0,300x300,0x300", "--max-print-height", "300",
                            "--center", "150,150", "-o", g, path], capture_output=True, text=True, timeout=timeout)
        r["sliced"] = os.path.exists(g)
        r["messages"] = [l.strip()[:160] for l in (p.stdout + p.stderr).splitlines()
                         if re.search(r"warn|error|repair|empty|loose|float|stab|adhes|bridg|open edge|no layers|outside|no extrusions", l, re.I) and "=>" not in l and "stability issues" not in l][:6]
        if r["sliced"]:
            t = open(g, encoding="utf-8", errors="replace").read()
            v = re.search(r"filament used \[cm3\]\s*=\s*([\d.]+)", t)
            r["extruded_mm3"] = float(v.group(1)) * 1000 if v else None
            r["layers"] = t.count(";LAYER_CHANGE")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return r


def grade(path):
    r = dict(file=path)
    try:
        q = subprocess.run([sys.executable, os.path.abspath(__file__), "--geometry", path], capture_output=True, text=True, timeout=120)
        r.update(json.loads(q.stdout.splitlines()[-1]))
        exe = find_slicer()
        if not exe:
            r.update(good=False, why=["no slicer found"]); return r
        r["slicer"] = s = slicer(path, exe)
        i = s["info"]
        clean = i.get("manifold") == "yes" and all(i.get(k, "0") == "0" for k in ("open_edges", "edges_fixed", "facets_removed", "facets_reversed", "backwards_edges"))
        r["material"] = round(s["extruded_mm3"] / r["volume"], 3) if s.get("extruded_mm3") and r["volume"] > 0 else 0.0
        why = [n for n, ok in (("not sealed", r["sealed"]), ("not a solid", r["solid"]), ("slicer finds defects", clean), (f"falls over ({r['contact_mm2']} mm2 on the bed)", r["stands"]),
                               (f"{r['hanging']} pieces hang in the air", r["hanging"] == 0),
                               ("did not slice", s["sliced"]), (f"only {r['material']:.0%} of the material prints", r["material"] >= MATERIAL_MIN)) if not ok]
        r.update(good=not why, why=why)
    except Exception as ex:
        r.update(good=False, why=[f"grader: {type(ex).__name__}: {str(ex)[:120]}"])
    return r


if __name__ == "__main__":
    if sys.argv[1:2] == ["--geometry"]:
        print(json.dumps(geometry(sys.argv[2]))); sys.exit()
    a = argparse.ArgumentParser(); a.add_argument("files", nargs="+"); a.add_argument("--jobs", type=int, default=4); a.add_argument("--json")
    a = a.parse_args()
    files = [f for p in a.files for f in (sorted(glob.glob(p)) or [p])]
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(grade, files))
    for r in rows:
        s = r.get("slicer", {})
        print(("GOOD " if r["good"] else "BAD  ") + os.path.basename(os.path.dirname(r["file"]))[:36].ljust(36),
              f"tris {r.get('tris')} pcs {r.get('pieces')} open {r.get('open_edges')} touch {r.get('touching_edges')} flip {r.get('flipped_edges')} bed {r.get('contact_mm2')} mat {r.get('material')}",
              "; ".join(r["why"]), {k: v for k, v in s.get("info", {}).items() if k not in ("volume", "number_of_parts", "manifold") and v != "0"} or "", s.get("messages") or "")
    print(f"{sum(r['good'] for r in rows)} of {len(rows)} good to print")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
