"""Known answers for the base, hollowing, smallest size, slicer hand-off, folder mode and app.
Every check has a counterpart that must fail. Slicing needs PrusaSlicer (PRINTWORTHY_SLICER, or on
the path); without it those checks count as failed. Exit code 0 = all pass.

usage: features.py [units] [slicer] [folder] [warp] [materials] [price] [page] [app]     (default: all)"""
import json, os, re, subprocess, sys, tempfile, zipfile
import numpy as np, trimesh

res = []


def check(name, ok, info=""):
    res.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {info}", flush=True)


def box(size, at):
    b = trimesh.creation.box(size); b.apply_translation(at); return b


def fuse(*x):
    return trimesh.boolean.union(list(x))


def units():
    for m in ("core.plinth", "core.hollow", "core.size_advice"):
        p = subprocess.run([sys.executable, "-W", "ignore", "-m", "printworthy." + m], capture_output=True, text=True)
        check(m + " self-test", p.returncode == 0, (p.stdout.strip().splitlines() or p.stderr.strip().splitlines() or ["no output"])[-1].strip())


def gcode(exe, path, d, *more):
    out = os.path.join(d, "o.gcode")
    if os.path.exists(out):
        os.remove(out)
    subprocess.run([exe, "--export-gcode", *more, "-o", out, path], capture_output=True, text=True, timeout=120)
    return open(out, encoding="utf-8", errors="replace").read() if os.path.exists(out) else ""


def slicer():
    from printworthy import slicer as sl
    from printworthy.core import print_ready as pry
    s = sl.find_slicer("prusa")
    if not s:
        return check("PrusaSlicer is there", False, "set PRINTWORTHY_SLICER")
    pen = trimesh.creation.cylinder(3, 60, sections=48); pen.apply_translation((0, 0, 30))
    table = fuse(box((6, 6, 20), (0, 0, 10)), box((40, 40, 3), (0, 0, 21.4)))
    brick = box((60, 40, 10), (0, 0, 5))
    with tempfile.TemporaryDirectory() as d:
        seen = {}
        for name, m in (("pen", pen), ("table", table), ("brick", brick)):
            st = sl.project_settings(pry.footing_facts(pry.to_manifold(m)), dict(layer_mm=0.15))
            p = sl.write_project(m, os.path.join(d, name + ".3mf"), st, name, (250, 210))
            g = gcode(s["path"], p, d)
            x = [float(v) for v in re.findall(r"^G1 X([\d.]+) Y[\d.]+ E", g, re.M)]
            seen[name] = dict(st=st, brim=len(re.findall(r";TYPE:Skirt/Brim", g)) > 0 and "outer_only" in st.get("brim_type", ""), support=";TYPE:Support material" in g,
                              layers=g.count(";LAYER_CHANGE"), mid=round((min(x) + max(x)) / 2, 1) if x else None)
            if name != "brick":
                m.export(os.path.join(d, name + ".stl"))
                g = gcode(s["path"], os.path.join(d, name + ".stl"), d)
                seen[name + "_stl"] = dict(support=";TYPE:Support material" in g, layers=g.count(";LAYER_CHANGE"))
        check("a pencil asks for a brim, a brick for nothing", "brim_width" in seen["pen"]["st"] and set(seen["brick"]["st"]) == {"layer_height"}, (seen["pen"]["st"], seen["brick"]["st"]))
        check("a table top asks for supports and the slicer makes them", seen["table"]["support"] and not seen["pen"]["support"], seen["table"])
        check("control: from the STL the slicer makes none", not seen["table_stl"]["support"], seen["table_stl"])
        check("the layer height arrives: 60 mm at 0.15", abs(seen["pen"]["layers"] - 400) <= 2 and seen["pen_stl"]["layers"] < 220, (seen["pen"]["layers"], seen["pen_stl"]["layers"]))
        check("it lies in the middle of the bed", abs(seen["brick"]["mid"] - 125) < 3, seen["brick"]["mid"])
        with_brim = gcode(s["path"], os.path.join(d, "pen.3mf"), d, "--skirts", "0")
        none = gcode(s["path"], os.path.join(d, "pen.stl"), d, "--skirts", "0")
        check("the brim is really laid down; control: not from the STL", ";TYPE:Skirt/Brim" in with_brim and ";TYPE:Skirt/Brim" not in none and none)
        # opening: a stand-in program that writes down what it was asked to open
        note, old = os.path.join(d, "asked.txt"), os.environ.get("PRINTWORTHY_SLICER")
        fake = os.path.join(d, "orca-slicer" + (".bat" if os.name == "nt" else ""))
        open(fake, "w").write(f'@echo %1> "{note}"\n' if os.name == "nt" else f'#!/bin/sh\necho "$1" > "{note}"\n')
        os.chmod(fake, 0o755)
        os.environ["PRINTWORTHY_SLICER"] = fake
        try:
            r = sl.open_in_slicer(os.path.join(d, "pen.3mf"))
            for _ in range(50):
                if os.path.exists(note) and os.path.getsize(note):
                    break
                subprocess.run([sys.executable, "-c", "import time; time.sleep(0.1)"])
            got = open(note).read().strip().strip('"') if os.path.exists(note) else ""
            check("open: the slicer is started with the file", r["ok"] and r["slicer"] == "orca" and os.path.normcase(got) == os.path.normcase(os.path.join(d, "pen.3mf")), (r, got))
            r = sl.open_in_slicer(os.path.join(d, "missing.3mf")), sl.open_in_slicer(os.path.join(d, "pen.3mf"), "superslicer")
            check("control: a missing file or slicer is said, not hidden", not r[0]["ok"] and not r[1]["ok"], [x["note"][:60] for x in r])
        finally:
            os.environ.pop("PRINTWORTHY_SLICER")
            if old:
                os.environ["PRINTWORTHY_SLICER"] = old


def folder():
    from printworthy.pipeline import prep
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "my models"); os.mkdir(src)
        man = fuse(box((8, 8, 30), (0, 0, 15)), box((24, 8, 6), (0, 0, 24)))
        man.export(os.path.join(src, "man.stl")); box((20, 20, 20), (0, 0, 10)).export(os.path.join(src, "Man.obj"))
        open(os.path.join(src, "broken.glb"), "w").write("not a model"); open(os.path.join(src, "notes.txt"), "w").write("hello")
        p = subprocess.run([sys.executable, "-W", "ignore", "-m", "printworthy.cli", "prep", src, "--no-slicer", "--base"], capture_output=True, text=True, encoding="utf-8")
        out = src + "_print"
        import csv
        rows = list(csv.DictReader(open(os.path.join(out, "summary.csv"), encoding="utf-8-sig"))) if os.path.exists(os.path.join(out, "summary.csv")) else []
        by = {r["file"]: r for r in rows}
        check("folder: one line per model, the text file is left out", sorted(by) == ["Man.obj", "broken.glb", "man.stl"], p.stdout.strip().splitlines()[-1:] or p.stderr[-300:])
        check("two models with one name get two folders", by and by["Man.obj"]["name"].lower() != by["man.stl"]["name"].lower() and all(os.path.exists(os.path.join(out, by[f]["name"] + ".stl")) for f in ("Man.obj", "man.stl")), [r["name"] for r in rows])
        check("control: the broken one is reported, gives no file, and the exit code says so", by and by["broken.glb"]["verdict"] in ("REJECTED", "ERROR") and by["broken.glb"]["error"] and not os.path.exists(os.path.join(out, "broken.stl")) and p.returncode == 1, by.get("broken.glb"))
        a, b = (prep(os.path.join(src, "man.stl"), out_dir=os.path.join(d, k), slicer_savings=False, **kw) for k, kw in (("plain", {}), ("base", dict(base="round"))))
        k = [r["fix"]["upload_baseline"] for r in (a, b)]
        check("a base does not count as damage to the model", b["print_ready"]["base"]["ok"] and abs(k[0]["surface_kept_pct"] - k[1]["surface_kept_pct"]) < 1 and k[1]["new_surface_pct"] < 1, (k[0]["surface_kept_pct"], k[1]["surface_kept_pct"], k[1]["new_surface_pct"]))
        from printworthy.core._upload_baseline import upload_baseline
        m = trimesh.load(b["files"]["prep_stl"]); m.apply_translation((0, 0, -b["print_ready"]["base"]["lift_mm"]))
        check("control: judged as a repair, the base would", upload_baseline(os.path.join(src, "man.stl"), m, 1.0)["new_surface_pct"] > 10)
        h = trimesh.load(b["files"]["prep_stl"]).extents[2]
        check("the base comes on top of the asked size", abs(h - 30 - b["print_ready"]["base"]["lift_mm"]) < 0.02, round(float(h), 2))
        z = zipfile.ZipFile(b["files"]["project_3mf"]).read("Metadata/Slic3r_PE_model.config").decode()
        check("prep.3mf carries the settings of the report", all(f'key="{x}" value="{v}"' in z for x, v in b["print_settings"].items()) and b["print_settings"], b["print_settings"])
        r = prep(os.path.join(src, "Man.obj"), out_dir=os.path.join(d, "hol"), profile="resin", hollow_mm=2.0, slicer_savings=False)
        q = r["print_ready"]["hollow"]
        check("resin: hollowed in the pipeline, and the report says how to print it", q["ok"] and "drain holes" in r["report"]["markdown"] and "hollowing suggested" not in r["report"]["markdown"], (r["verdict"], q["saved_pct"]))
        r = prep(os.path.join(src, "Man.obj"), out_dir=os.path.join(d, "hol2"), profile="resin", slicer_savings=False)
        check("control: without the option it is only suggested", "hollow" not in r["print_ready"] and "--hollow" in r["report"]["markdown"])


def command(*args):
    """A printworthy command as a user would run it -> (exit code, its JSON)"""
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "printworthy.cli", *map(str, args), "--json"], capture_output=True, text=True, encoding="utf-8")
    try:
        return p.returncode, json.loads(p.stdout[p.stdout.index("{"):])
    except ValueError:
        return p.returncode, dict(note=(p.stdout + p.stderr)[-300:])


def warp():
    from printworthy.core.warp_precomp import _finer, precompensate
    plate = box((80, 30, 2), (0, 0, 1))
    r = precompensate(plate, "PLA")
    was, now = r["max_predeform_mm"], r["predicted_residual_mm"]
    check("a plate: at most a third of the warp is left", r["ok"] and now < 0.35 * was, (was, now))
    even, moved = _finer(plate), np.asarray(r["mesh"].vertices)
    d = moved[:, 2] - even.vertices[:, 2]
    rim = np.abs(even.vertices[:, 0]) > 38
    from printworthy.core import _print_fem as pf
    lift = pf.warp_analysis(plate, "PLA", max_elem=2500)
    up = lift.get("max_corner_lift_mm", lift.get("corner_lift_mm", 0))
    check("the ends, which would lift, are bent down against the middle", d[rim].mean() < d[~rim].mean() - 0.02 and up > 0, (round(float(d[rim].mean() - d[~rim].mean()), 3), up))
    wrong = precompensate(plate, "PLA", scale=-1.0)
    check("control: bent the wrong way it is refused and the part comes back as it was", not wrong["ok"] and abs(wrong["mesh"].volume - plate.volume) < 1e-6 * plate.volume, wrong["note"][:90])
    check("still one closed solid", r["mesh"].is_watertight and abs(r["mesh"].volume / plate.volume - 1) < 0.02, round(r["mesh"].volume / plate.volume, 4))
    with tempfile.TemporaryDirectory() as d:
        plate.export(os.path.join(d, "plate.stl"))
        code, out = command("precompensate", os.path.join(d, "plate.stl"), "--out", os.path.join(d, "o"))
        check("command: writes the bent part", code == 0 and os.path.exists(out.get("file") or ""), out.get("note", "")[:60])


def materials():
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "printworthy.core.multimaterial"], capture_output=True, text=True)
    check("multimaterial self-test, with the slicer changing tools", p.returncode == 0 and "\nALL_PASS" in p.stdout, [x for x in p.stdout.splitlines() if "PASS" in x or "FAIL" in x or "DEFER" in x][-4:] or p.stderr[-200:])


def price():
    rates = dict(currency="EUR", machine_per_h=2.5, material_per_kg=25.0, labor_flat=5.0, margin_pct=30.0, min_price=1.0)
    with tempfile.TemporaryDirectory() as d:
        at = lambda *x: os.path.join(d, *x)
        json.dump(rates, open(at("rates.json"), "w"))
        os.makedirs(at("in"))
        box((40, 40, 20), (0, 0, 10)).export(at("in", "brick.stl"))
        open(at("in", "broken.stl"), "w").write("this is not a model")
        a, b = (command("quote", at("in", "brick.stl"), "--rates", at("rates.json"), "--out", at(o)) for o in ("a", "b"))
        q = a[1]
        want = (q["filament_g"] / 1000 * 25 + q["print_time_h"] * 2.5 + 5) * 1.3
        check("the price is the one from the rates", a[0] == 0 and abs(q["total"] - want) < 0.03, (q["total"], round(want, 2)))
        check("the same file costs the same again", all(q[k] == b[1][k] for k in ("total", "filament_g", "print_time_h")))
        big = command("quote", at("in", "brick.stl"), "--rates", at("rates.json"), "--print-mm", 80, "--out", at("c"))[1]
        check("twice the size costs more", big["filament_g"] > 2.5 * q["filament_g"] and big["total"] > q["total"], (q["filament_g"], big["filament_g"]))
        code, no = command("quote", at("in", "brick.stl"))
        check("control: without rates there is no price", code == 2 and no.get("total") is None and "rate" in no["note"], no["note"][:60])
        code, many = command("quote", at("in"), "--rates", at("rates.json"), "--out", at("many"))
        table = open(at("many", "quotes.csv"), encoding="utf-8").read().splitlines()
        check("a folder: one price, one reason, one table", many["n_ok"] == 1 and many["n_total"] == 2 and len(table) == 3 and many["quotes"][1].get("total") is None, (many["n_ok"], len(table)))


def page():
    import hashlib
    with tempfile.TemporaryDirectory() as d:
        stl = os.path.join(d, "ball_$x_1.stl")           # a name that must not be read as a formula
        ball = trimesh.creation.icosphere(3, 10); ball.apply_translation((0, 0, 10)); ball.export(stl)
        code, _ = command("prep", stl, "--out", os.path.join(d, "o"), "--no-slicer", "--pdf")
        pdf, part = os.path.join(d, "o", "report.pdf"), os.path.join(d, "o", "prep.stl")
        raw = open(pdf, "rb").read() if os.path.exists(pdf) else b""
        try:
            import pypdf
            pages = pypdf.PdfReader(pdf).pages
            text = "".join(p.extract_text() for p in pages)
        except ImportError:
            return check("pypdf is there to read the page", False, "pip install pypdf")
        same = lambda: hashlib.sha256(open(part, "rb").read()).hexdigest() in text.replace("\n", "")
        check("one page that names the file and the verdict", raw[:4] == b"%PDF" and len(pages) == 1 and "ball_$x_1.stl" in text and "Verdict" in text)
        check("its fingerprint is that of the file", same())
        b = bytearray(open(part, "rb").read()); b[200] ^= 1; open(part, "wb").write(b)
        check("control: one changed bit and it no longer is", not same())


def app():
    from printworthy import app as a
    a.build_demo()
    with tempfile.TemporaryDirectory() as d:
        box((20, 20, 20), (0, 0, 10)).export(os.path.join(d, "cube.stl")); open(os.path.join(d, "bad.stl"), "w").write("no")
        ctl = ("generic_fdm", True, 40, "Auto-detect", 0.4, "PLA", True, True, False, "Round", False, 2.0)
        last = list(a.run(os.path.join(d, "cube.stl"), *ctl))[-1]
        names = [os.path.basename(x) for x in last[3]]
        check("app: one model, with base", "Ready to print" in last[0] and "prep.3mf" in names and "prep.stl" in names and last[4].endswith("prep.3mf"), names)
        two = trimesh.creation.icosphere(4, 15); two.apply_translation((0, 0, 15))
        two.visual = trimesh.visual.ColorVisuals(two, vertex_colors=np.where(two.vertices[:, :1] > 0, [[200, 40, 30, 255]], [[230, 225, 220, 255]]).astype(np.uint8))
        two.export(os.path.join(d, "two.glb"))
        for name, want in (("two.glb", True), ("cube.stl", False)):
            last = list(a.run(os.path.join(d, name), *ctl, "2 filaments"))[-1]
            names = [os.path.basename(x) for x in last[3]]
            check("app: two filaments" if want else "control: a file without colours is prepared in one, and says so",
                  ("colour.3mf" in names) == want and "prep.stl" in names and ("no colours" in last[0]) != want, names)
        steps = list(a.run_many([os.path.join(d, "cube.stl"), os.path.join(d, "bad.stl")], *ctl))
        inside = zipfile.ZipFile(steps[-1][2]).namelist()
        check("app: many models, table grows, zip at the end", len(steps) == 4 and len(steps[-1][1]) == 2 and "cube.stl" in inside and "summary.csv" in inside and "1 of 2" in steps[-1][0], steps[-1][0])
        check("control: nothing dropped gives a hint, no files", list(a.run(None, *ctl))[-1][3] == [] and list(a.run_many(None, *ctl))[-1][2] is None)
        os.environ["PRINTWORTHY_PRESET"] = "space"
        try:
            check("the slicer button is for the user's own computer only", a._hosted())
        finally:
            os.environ.pop("PRINTWORTHY_PRESET")
        check("control: here it is not hosted", not a._hosted())


if __name__ == "__main__":
    for part in sys.argv[1:] or ["units", "slicer", "folder", "warp", "materials", "price", "page", "app"]:
        globals()[part]()
    print("ALL PASS" if all(res) else f"{res.count(False)} of {len(res)} FAILED")
    sys.exit(not all(res))
