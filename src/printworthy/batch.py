"""Folder mode: the one-call pipeline over every model in a folder.

    batch_prep(folder_in, folder_out, **prep_kwargs)
        -> {"ok", "n_total", "n_ok", "results": [...], "summary_csv", "note"}

One model at a time, so a folder needs no more memory than a single model. A file that fails
gets a line that says why; it never stops the others. `folder_out` gets, per model, a folder
with everything prep() makes, plus the finished <name>.stl of all models side by side, ready to
be dragged into a slicer, and one table, summary.csv, that is written after every model.
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import time

MESH_EXTS = (".stl", ".obj", ".ply", ".off", ".3mf", ".glb", ".gltf")
COLUMNS = ("file", "name", "verdict", "seconds", "longest_mm", "height_mm", "prints_well_from_mm", "too_thin_pct",
           "surface_kept_pct", "supports", "brim", "headline", "error")


def models_in(folder):
    """The model files directly inside a folder, sorted."""
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(MESH_EXTS))


def names(files):
    """One folder name per file. chair.glb and chair.stl must not end up in the same one."""
    out, taken = [], {"summary"}
    for f in files:
        base = n = re.sub(r"[^\w\-. ]+", "_", os.path.splitext(os.path.basename(f))[0]).strip(" .") or "model"
        i = 2
        while n.lower() in taken:                      # Windows does not tell Chair from chair
            n, i = f"{base}_{i}", i + 1
        taken.add(n.lower())
        out.append(n)
    return out


def _row(res):
    """What someone with forty models wants to see at a glance."""
    pose = (res.get("print_ready") or {}).get("pose") or {}
    adv, st, rev = res.get("size_advice") or {}, res.get("print_settings"), res.get("review") or {}
    ext = [x for x in (res.get("extents_mm") or []) if isinstance(x, (int, float))]
    return dict(verdict=res.get("verdict"), headline=res.get("headline"), error=res.get("error") or res.get("rejected"),
                longest_mm=round(max(ext), 1) if ext else None, height_mm=pose.get("height_mm"), prints_well_from_mm=adv.get("good_mm"),
                too_thin_pct=adv.get("thin_pct"), surface_kept_pct=rev.get("surface_kept_pct"),
                supports=None if st is None else ("yes" if st.get("support_material") else "no"),
                brim=None if st is None else ("yes" if st.get("brim_width") else "no"))


def batch_prep(folder_in, folder_out, files=None, progress=None, **prep_kwargs):
    """Run prep on every model directly inside `folder_in` (sorted), or on the paths in `files`.
    `progress(i, n, row)` is called after each. Never raises."""
    empty = {"ok": False, "n_total": 0, "n_ok": 0, "results": [], "summary_csv": None}
    try:
        from .pipeline import prep
        if files is None:
            folder_in = str(folder_in)
            if not os.path.isdir(folder_in):
                return dict(empty, note=f"input folder not found: {folder_in}")
            files = models_in(folder_in)
        if not files:
            return dict(empty, note=f"no models ({', '.join(MESH_EXTS)}) in {folder_in}")
        folder_out = str(folder_out)
        os.makedirs(folder_out, exist_ok=True)
        table, rows, saved = os.path.join(folder_out, "summary.csv"), [], True
        for i, (path, name) in enumerate(zip(files, names(files)), 1):
            row = dict.fromkeys(COLUMNS)
            row.update(file=os.path.basename(path), name=name)
            t0 = time.perf_counter()
            try:
                res = prep(path, out_dir=os.path.join(folder_out, name), **prep_kwargs)
                row.update(_row(res))
                stl = (res.get("files") or {}).get("prep_stl")
                if stl and res.get("verdict") in ("PASS", "WARN"):
                    shutil.copyfile(stl, os.path.join(folder_out, name + ".stl"))
            except Exception as e:                     # one bad file must not stop the rest
                row.update(verdict="ERROR", error=f"{type(e).__name__}: {e}")
            row["seconds"] = round(time.perf_counter() - t0, 1)
            rows.append(row)
            try:
                with open(table, "w", newline="", encoding="utf-8-sig") as fh:      # so that Excel reads it right
                    w = csv.DictWriter(fh, COLUMNS)
                    w.writeheader()
                    w.writerows(rows)
                saved = True
            except OSError:                            # open in Excel: try again after the next model
                saved = False
            if progress:
                progress(i, len(files), row)
        n_ok = sum(r["verdict"] in ("PASS", "WARN") for r in rows)
        return {"ok": n_ok == len(rows), "n_total": len(rows), "n_ok": n_ok, "results": rows, "summary_csv": table if saved else None,
                "note": f"{n_ok} of {len(rows)} models are ready in {folder_out}" + ("" if saved else "; summary.csv could not be written (is it open?)")}
    except Exception as e:
        return dict(empty, note=f"folder mode failed: {type(e).__name__}: {e}")
