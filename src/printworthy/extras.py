"""The commands beside check, fix and prep:

    printworthy colour        textured model -> a part painted in a few filaments
    printworthy quote         what does it cost to print this file, or this whole folder?
    printworthy precompensate bend the part against the warp that is expected
    printworthy multimat      two materials: the rigid one where the load is
"""
from __future__ import annotations

import argparse
import json
import os

COMMANDS = {
    "colour": "textured model -> a printable part painted in a few filaments (colour.3mf)",
    "quote": "price of printing a file or a folder, from your own rates",
    "precompensate": "bend the part against the warp that is expected when it comes off the bed",
    "multimat": "two materials: the rigid one where the load is (materials.3mf)",
}
SHOWN = 400                                            # longer texts are left to --json


def _common(p):
    p.add_argument("--profile", default="generic_fdm", help="printer preset, as in `printworthy prep`")
    p.add_argument("--print-mm", type=float, default=None, help="longest side of the printed part in mm")
    p.add_argument("--out", default=None, help="output folder")
    p.add_argument("--json", action="store_true", help="print everything as JSON")


def _parser(cmd):
    p = argparse.ArgumentParser(prog="printworthy " + cmd, description=COMMANDS[cmd])
    p.add_argument("path", help={"colour": "textured model (GLB, or OBJ with its picture)", "quote": "mesh file or folder"}.get(cmd, "mesh file"))
    _common(p)
    if cmd == "colour":
        p.add_argument("--colours", "--colors", type=int, default=4, help="how many filaments, 2 to 16 (default 4)")
        p.add_argument("--filaments", default=None, metavar="#RRGGBB,...", help="use exactly these filament colours")
        p.add_argument("--base", default=None, nargs="?", const="round", choices=("round", "oval", "square", "outline"), help="stand it on a base")
        p.add_argument("--open", default=None, nargs="?", const="any", choices=("any", "prusa", "orca", "bambu"), help="open the result in the slicer")
    elif cmd == "quote":
        p.add_argument("--rates", default=None, help="your prices as JSON, see examples/rates.json.example; without them there is no price")
        p.add_argument("--material", default=None)
        p.add_argument("--csv", default=None, help="for a folder: the table to write (default: quotes.csv in the output folder)")
        p.add_argument("--timeout", type=float, default=300.0, help="most seconds for the slicer, per file")
    else:
        p.add_argument("--material", default="PLA")
    if cmd == "precompensate":
        p.add_argument("--scale", type=float, default=None, help="your printer's warp divided by the predicted one (default: from `printworthy calibrate`, else 1)")
    if cmd == "multimat":
        p.add_argument("--load-axis", required=True, choices=("x", "y", "z"), help="direction of the load; the foot is held")
        p.add_argument("--force", type=float, default=100.0, help="load in newtons (default 100)")
        p.add_argument("--rigid", type=int, default=1, help="extruder of the rigid material (default 1)")
        p.add_argument("--soft", type=int, default=2, help="extruder of the other material (default 2)")
        p.add_argument("--percentile", type=float, default=70.0, help="the rigid part starts at this percentile of the stress (default 70)")
    return p


def _part(a):
    """The finished part of the file, lying as it is printed. -> (mesh, prep result)"""
    import trimesh

    from .pipeline import prep
    r = prep(a.path, out_dir=a.out, profile=a.profile, print_mm=a.print_mm, material=a.material, slicer_savings=False)
    stl = (r.get("files") or {}).get("prep_stl")
    if r.get("verdict") not in ("PASS", "WARN") or not stl:
        return None, r
    return trimesh.load(stl, force="mesh"), r


def _colour(a):
    from .core.colour_print import colour_print
    own = [c.strip() for c in (a.filaments or "").replace(";", ",").split(",") if c.strip()] or None
    r = colour_print(a.path, colours=a.colours, filaments=own, out_dir=a.out, profile=a.profile, print_mm=a.print_mm, base=a.base, slicer_savings=False)
    r["file"] = (r.get("files") or {}).get("colour_3mf")
    if r["ok"] and a.open:
        from .slicer import open_in_slicer
        o = open_in_slicer(r["file"], None if a.open == "any" else a.open)
        r["note"] += f" Opened in {o['slicer']}." if o["ok"] else f" Not opened: {o['note']}"
    return {k: r.get(k) for k in ("ok", "verdict", "file", "colour", "note")}


def _quote(a):
    from .quote import quote, quote_batch
    kw = dict(profile=a.profile, material=a.material, rates=a.rates, timeout_s=a.timeout, out_dir=a.out, print_mm=a.print_mm)
    if not os.path.isdir(a.path):
        return quote(a.path, **kw)
    from .batch import models_in
    folder = kw.pop("out_dir") or os.path.abspath(a.path).rstrip("\\/") + "_quotes"
    os.makedirs(folder, exist_ok=True)
    return quote_batch(models_in(a.path), csv_path=a.csv or os.path.join(folder, "quotes.csv"), out_dir=folder, **kw)


def _precompensate(a):
    from .core.warp_precomp import precompensate
    mesh, r = _part(a)
    if mesh is None:
        return dict(ok=False, note=f"the part is not printable yet: {r.get('headline') or r.get('error')}")
    w = precompensate(mesh, a.material, scale=a.scale, calibration_label=a.profile)
    w["file"] = None
    if w["ok"]:
        w["file"] = os.path.join(r["out_dir"], "precompensated.stl")
        w["mesh"].export(w["file"])
    w.pop("mesh")
    return w


def _multimat(a):
    from .core.multimaterial import material_map
    from .pipeline import _load_case
    mesh, r = _part(a)
    if mesh is None:
        return dict(ok=False, note=f"the part is not printable yet: {r.get('headline') or r.get('error')}")
    m = material_map(mesh, _load_case(a.load_axis, a.force), material=a.material, out_3mf=os.path.join(r["out_dir"], "materials.3mf"),
                     rigid_extruder=a.rigid, soft_extruder=a.soft, percentile=a.percentile)
    m["note"] = m.get("note") or m.get("reason")
    return m


def main(argv):
    """-> exit code: 0 done, 2 refused, with the reason."""
    from .core._mesh_util import say
    a = _parser(argv[0]).parse_args(argv[1:])
    try:
        r = globals()["_" + argv[0]](a)
    except Exception as e:                             # nobody should have to read a traceback
        r = dict(ok=False, note=f"{type(e).__name__}: {e}")
    if a.json:
        say(json.dumps(r, indent=2, default=str))
    else:
        say("OK" if r.get("ok") else "REFUSED: " + str(r.get("note") or "no reason given"))
        for k, v in r.items():
            if isinstance(v, (str, int, float)) and not isinstance(v, bool) and k != "note" and len(str(v)) <= SHOWN:
                say(f"   {k.replace('_', ' ')}: {v}")
        if r.get("ok") and r.get("note"):
            say("   " + str(r["note"]))
    return 0 if r.get("ok") else 2
