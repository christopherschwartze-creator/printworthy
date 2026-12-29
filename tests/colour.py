"""Known answers for colour printing. The judge is the slicer's g-code: at every outer line it is
checked which filament is laid down there. Needs PrusaSlicer (PRINTWORTHY_SLICER). Exit code 0 = all pass."""
import os, re, subprocess, sys, tempfile, time
import numpy as np, trimesh
from PIL import Image
from printworthy.core import colour_print as cp

res = []


def check(name, ok, info=""):
    res.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {info}", flush=True)


def slice_colours(path, n, layer=0.2):
    """Slice with n filaments -> (points in the middle of the outer lines, filament there, length), g-code"""
    exe = os.environ["PRINTWORTHY_SLICER"]
    d = tempfile.mkdtemp(); g = os.path.join(d, "o.gcode")
    many = lambda x: ",".join([x] * n)
    p = subprocess.run([exe, "--export-gcode", "--nozzle-diameter", many("0.4"), "--filament-diameter", many("1.75"), "--temperature", many("210"), "--first-layer-temperature", many("210"),
                        "--layer-height", str(layer), "--first-layer-height", "0.2", "--skirts", "0", "--bed-shape", "0x0,200x0,200x200,0x200", "-o", g, path], capture_output=True, text=True, timeout=300)
    if not os.path.exists(g):
        raise RuntimeError((p.stdout + p.stderr)[-400:])
    t = open(g, encoding="utf-8", errors="replace").read()
    tool, kind, z, at, P, T, L = 0, "", 0.0, None, [], [], []
    for l in t.splitlines():
        if l.startswith(";TYPE:"):
            kind = l[6:]
        elif re.match(r"T\d+", l):
            tool = int(l[1:].split()[0])
        elif l.startswith(";Z:"):
            z = float(l[3:])
        elif l.startswith("G1 "):
            v = dict(re.findall(r"([XYE])(-?[\d.]+)", l))
            new = (float(v.get("X", at[0] if at else 0)), float(v.get("Y", at[1] if at else 0)))
            if "E" in v and float(v["E"]) > 0 and at and ("X" in v or "Y" in v) and kind in ("External perimeter", "Overhang perimeter"):
                P.append([(at[0] + new[0]) / 2 - 100, (at[1] + new[1]) / 2 - 100, z - layer / 2]); T.append(tool); L.append(np.hypot(new[0] - at[0], new[1] - at[1]))
            at = new
    return np.array(P), np.array(T), np.array(L), t


FOUR = np.array([[0.9, 0.9, 0.88], [0.1, 0.1, 0.12], [0.8, 0.15, 0.1], [0.1, 0.3, 0.75]])


def pattern(p, c=(0, 0, 15.0)):
    """Known pattern on a ball: four quarters, and below the middle two swapped."""
    q = np.asarray(p, float) - c
    return (q[:, 0] > 0).astype(int) + 2 * ((q[:, 1] > 0) ^ (q[:, 2] < 0)).astype(int)


def edge(p):
    """Distance to the nearest border of the pattern."""
    q = np.abs(np.asarray(p, float) - (0, 0, 15.0))
    return q.min(1)


if __name__ == "__main__":
    # 1. the texts for undivided triangles, as found in files saved by the slicers
    check("codes of filament 1 to 5", [cp._paint([s]) for s in (1, 2, 3, 4, 5)] == ["4", "8", "0C", "1C", "2C"])
    check("four equal children become one", cp._paint([2] * 64) == "8" and cp._paint([2] * 63 + [1]) != "8")
    # 2. choosing colours: a small red area among greys and shadows survives
    rng = np.random.default_rng(0)
    rgb = np.concatenate([np.array([0.8, 0.8, 0.78]) * rng.uniform(0.75, 1, (6000, 1)), np.array([0.15, 0.2, 0.5]) * rng.uniform(0.7, 1, (3900, 1)), np.array([0.85, 0.1, 0.1]) * rng.uniform(0.9, 1, (100, 1))])
    F = cp.choose(rgb, np.ones(len(rgb)), 3)
    red = np.linalg.norm(cp._lab(F) - cp._lab([0.81, 0.095, 0.095]), axis=1).min()
    check("1 % of red among shaded grey and blue gets its own filament", red < 5, [cp._hex(x) for x in F])
    two = cp.choose(rgb, np.ones(len(rgb)), 2)
    check("control: with two filaments it does not", np.linalg.norm(cp._lab(two) - cp._lab([0.81, 0.095, 0.095]), axis=1).min() > 10, [cp._hex(x) for x in two])
    # 3. a ball with a known pattern, coarse triangles (4 mm) that the paint has to divide
    ball = trimesh.creation.icosphere(subdivisions=3, radius=15); ball.apply_translation((0, 0, 15))
    fine = trimesh.creation.icosphere(subdivisions=6, radius=15); fine.apply_translation((0, 0, 15))
    pts, t = trimesh.sample.sample_surface(fine, 400_000, seed=0)
    turn = trimesh.transformations.random_rotation_matrix(np.array([0.2, 0.5, 0.9])); turn[:3] *= 0.013; turn[:3, 3] = 1, 2, 3
    back = np.linalg.inv(turn)                          # the "file" is turned, small and elsewhere
    n = fine.face_normals[t] @ turn[:3, :3].T
    src = (trimesh.transform_points(pts, turn), FOUR[pattern(pts)], n / np.linalg.norm(n, axis=1)[:, None])
    fil = [cp._hex(x) for x in FOUR]
    paint, f, r = cp.paint_part(ball, src, back, filaments=fil)
    with tempfile.TemporaryDirectory() as d:
        a = cp.write_colour_3mf(ball, paint, f, os.path.join(d, "a.3mf"))
        P, T, L, g = slice_colours(a, 4)
        want, far = pattern(P), edge(P) > 0.6
        ok = np.average(T[far] == want[far], weights=L[far])
        check("every outer line gets its filament, away from the borders", ok > 0.99 and far.mean() > 0.5, f"{100 * ok:.1f} % of {len(P)} lines, {g.count(chr(10) + 'T')} changes")
        near = np.average(T[~far] == want[~far], weights=L[~far])
        check("and mostly also within 0.6 mm of a border", near > 0.7, f"{100 * near:.1f} %")
        b = cp.write_colour_3mf(ball, [""] * len(ball.faces), f, os.path.join(d, "b.3mf"))
        P, T, L, _ = slice_colours(b, 4)
        ok = np.average(T == pattern(P), weights=L)
        check("control: without paint a quarter is right", 0.15 < ok < 0.35, f"{100 * ok:.1f} %")
        wrong = [p if len(p) < 6 else p[:-5] + p[-5:-1][::-1] + p[-1] for p in paint]      # children in the wrong order
        P, T, L, _ = slice_colours(cp.write_colour_3mf(ball, wrong, f, os.path.join(d, "c.3mf")), 4)
        far = edge(P) > 0.6
        bad = np.average(T[far] == pattern(P)[far], weights=L[far])
        check("control: patches in the wrong order show up", bad < 0.985, f"{100 * bad:.1f} %")
        # 4. specks go, a real spot stays
        C = np.tile(FOUR[0], (len(pts), 1))
        out = pts - (0, 0, 15.0)
        for c, rad in (((15, 0, 0), 0.5), ((0, 15, 0), 3.0)):
            C[np.linalg.norm(out - c, axis=1) < rad] = FOUR[2]
        _, _, r = cp.paint_part(ball, (src[0], C, src[2]), back, filaments=[fil[0], fil[2]])
        area = r["share_pct"][1] / 100 * ball.area
        check("a 1 mm speck goes, a 6 mm spot stays", abs(area / (np.pi * 9) - 1) < 0.1, f"{area:.1f} mm2 of {np.pi * 9:.1f}")
        # 5. the whole way from a textured file
        pic = np.zeros((64, 64, 3), np.uint8); pic[:, :32] = (230, 225, 220); pic[:, 32:] = (200, 40, 30)
        box = trimesh.creation.box((1, 0.6, 0.4))
        box = trimesh.Trimesh(box.triangles.reshape(-1, 3), np.arange(36).reshape(-1, 3), process=False)
        for _ in range(5):
            box = trimesh.Trimesh(*trimesh.remesh.subdivide(box.vertices, box.faces), process=False)
        mid = box.triangles_center[:, 0] > 0
        box = trimesh.Trimesh(box.triangles.reshape(-1, 3), np.arange(3 * len(box.faces)).reshape(-1, 3), process=False)
        uv = np.c_[np.repeat(np.where(mid, 0.75, 0.25), 3), np.full(len(box.vertices), 0.5)]
        box.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(pic), metallicFactor=0.0))
        box.export(os.path.join(d, "two.glb"))
        r = cp.colour_print(os.path.join(d, "two.glb"), colours=2, out_dir=os.path.join(d, "two"), print_mm=40, slicer_savings=False)
        P, T, L, _ = slice_colours(r["files"]["colour_3mf"], 2)
        M = np.asarray(r["prep"]["transform"]); part = trimesh.load(r["files"]["prep_stl"])
        mid = np.append((part.bounds[0][:2] + part.bounds[1][:2]) / 2, 0)
        x = trimesh.transform_points(P + mid, np.linalg.inv(M))[:, 0]
        k = np.abs(x) > 0.02
        right = np.average((x[k] > 0) == (T[k] == T[k][x[k].argmax()]), weights=L[k])
        got = sorted(r["colour"]["filaments"])
        check("two-coloured block, file to g-code", r["ok"] and right > 0.99 and got == ["#C8281E", "#E6E1DC"], (f"{100 * right:.1f} %", got, r["colour"]["share_pct"]))
        # a base is far from the original: it gets the main colour, and looking for its colour must not take forever
        t = time.time()
        many = cp.source_colours(os.path.join(d, "two.glb"))
        M = np.diag([40.0, 40, 40, 1]); M[2, 3] = 60       # the block 50 mm above a plate
        plate = trimesh.creation.box((60, 60, 3)); plate.apply_translation((0, 0, 1.5))
        whole = trimesh.util.concatenate([trimesh.load(os.path.join(d, "two.glb"), force="mesh").apply_transform(M), plate])
        rep = cp.paint_part(whole, many, M, 2)[2]
        check("a base far away takes no time and counts as new surface", time.time() - t < 30 and rep["new_surface_pct"] > 40, (round(time.time() - t, 1), rep["new_surface_pct"]))
        trimesh.creation.box((20, 20, 20)).export(os.path.join(d, "plain.stl"))
        r = cp.colour_print(os.path.join(d, "plain.stl"), out_dir=os.path.join(d, "plain"), slicer_savings=False)
        check("control: a file without colours is refused, with the reason", not r["ok"] and "no colours" in r["note"], r["note"])
    print("ALL PASS" if all(res) else f"{res.count(False)} of {len(res)} FAILED")
    sys.exit(not all(res))
