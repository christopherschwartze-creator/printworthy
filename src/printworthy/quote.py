"""A price for a print job: is it printable, what had to be repaired, grams, hours, total.

    quote(path_or_mesh, *, profile="generic_fdm", material=None, rates=None, ...) -> dict
    quote_batch(paths, *, rates=None, csv_path=None, ...) -> dict

The part goes through `prep`, the prepared STL is sliced for real, and the price is

    total = max(min_price, (material + machine + labor_flat) * (1 + margin_pct / 100))

- Prices come only from your rate card (`rates`: a dict or a JSON file, see
  examples/rates.json.example). Without one, or with a field missing, there is no quote.
- No quote either if the part stays unprintable, or if no slicer gives an estimate.
- If the slicer reports 0 g (a profile without a material density) the grams come from a table of
  usual densities, and `assumptions` says so.
- `labor_flag` is raised when the repair was more than trivial, with the reasons. The extra charge
  it suggests is listed separately and is never part of `total`.
- The same file with the same rates gives the same numbers; `assumptions` records the version, the
  rates and a fingerprint of the printer profile.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random

__all__ = ["quote", "quote_batch"]

_REQUIRED_RATE_KEYS = ("currency", "machine_per_h", "material_per_kg",
                       "labor_flat", "margin_pct", "min_price")
_NUMERIC_RATE_KEYS = ("machine_per_h", "material_per_kg", "labor_flat",
                      "margin_pct", "min_price")

# Standard manufacturer-datasheet midpoints, NOT a measurement of any specific
# filament/resin batch. PLA matches printworthy's own core._print3d heuristic
# (`grams = cm3 * 1.24`) so the two numbers never quietly disagree.
_DENSITY_G_CM3 = {
    "pla": 1.24,
    "petg": 1.27,
    "abs": 1.04,
    "resin": 1.10,
}
_DENSITY_SOURCE = (
    "built-in density table (standard manufacturer-datasheet "
    "midpoints -- PLA 1.24 g/cm3 matches printworthy's own core._print3d "
    "heuristic; others are typical midrange values), NOT a measurement of "
    "your specific filament/resin batch."
)


def _density_for(material):
    key = "".join(ch for ch in str(material or "").lower() if ch.isalnum())
    return _DENSITY_G_CM3.get(key)


def _load_rates(rates):
    """rates: None | dict | path-like JSON file. -> (clean_dict_or_None, note)."""
    if rates is None:
        return None, ("no rate card supplied -- quote refuses rather than "
                     "invent prices. Pass rates=<dict> or rates=<path to a "
                     "JSON file> (see rates.json.example).")
    if isinstance(rates, (str, os.PathLike)):
        try:
            with open(rates, encoding="utf-8") as fh:
                rates = json.load(fh)
        except Exception as e:
            return None, (f"could not read rate card {os.fspath(rates)!r}: "
                         f"{type(e).__name__}: {e}")
    if not isinstance(rates, dict):
        return None, "rate card must be a dict or a path to a JSON file"
    clean = {k: v for k, v in rates.items() if not str(k).startswith("_")}
    missing = [k for k in _REQUIRED_RATE_KEYS if k not in clean]
    if missing:
        return None, ("rate card is missing required field(s) "
                     f"{missing} -- quote refuses rather than invent a "
                     "price. See rates.json.example.")
    for k in _NUMERIC_RATE_KEYS:
        try:
            clean[k] = float(clean[k])
        except (TypeError, ValueError):
            return None, f"rate card field {k!r} is not numeric: {clean[k]!r}"
    if not clean.get("currency"):
        return None, "rate card field 'currency' is empty"
    return clean, None


def _labor_signals(fix_info):
    """Derive repair-severity reasons from the fixer's own signals.

    Each reason is named, so a print shop sees why the flag is up."""
    reasons = []
    if not isinstance(fix_info, dict) or not fix_info:
        return reasons
    if fix_info.get("before_verdict") == "FAIL":
        reasons.append("pre-fix verdict was FAIL (mesh needed real repair)")
    dc = fix_info.get("deviation_certificate") or {}
    if dc.get("used_voxel_seal"):
        reasons.append("a coarse voxel-seal bridge was needed for a real "
                       "non-manifold junction (non-trivial repair)")
    if dc.get("rolled_back"):
        reasons.append("the fixer rolled back to the original mesh (could "
                       "not safely improve it)")
    sup = dc.get("surface_unchanged_pct")
    if isinstance(sup, (int, float)) and sup < 100.0:
        reasons.append(f"only {sup:.1f}% of the surface was kept verbatim "
                       "by the fix")
    return reasons


def _refuse(note, *, verdict="REFUSED", currency=None, assumptions=None,
           printable_as_is=None, fix_summary=None, labor_flag=None):
    """One consistent refusal shape -- every key from the docstring's return
    schema is present and explicitly None/False, never omitted."""
    return {"ok": False, "verdict": verdict, "printable_as_is": printable_as_is,
            "fix_summary": fix_summary, "filament_g": None, "filament_cm3": None,
            "print_time_h": None, "machine_cost": None, "material_cost": None,
            "labor_flag": labor_flag, "labor_reasons": [],
            "suggested_labor_surcharge": None, "total": None,
            "currency": currency, "material": None, "profile": None,
            "assumptions": assumptions or {}, "files": {}, "out_dir": None,
            "note": note}


def quote(path_or_mesh, *, profile="generic_fdm", material=None, rates=None,
         slicer=None, timeout_s=300, out_dir=None, print_mm=None, verbose=False):
    """One mesh -> one price, the same every time. Never raises.

    path_or_mesh : mesh file path or a trimesh (same as printworthy.pipeline.prep).
    profile      : printer preset name / dict (printworthy.profiles).
    material     : 'PLA'|'PETG'|'ABS'|'resin'|... (default: the profile's).
    rates        : REQUIRED. dict or path to a rate-card JSON (see
                  rates.json.example). None -> honest refusal, never a price.
    slicer       : forwarded to printworthy.slicer.estimate (None = auto-detect).
    timeout_s    : hard wall-clock cap on the slicer subprocess.
    out_dir      : where prep's deliverables land (default: a fresh temp dir).
    print_mm     : longest side of the printed part (default: as prep decides).

    Returns a dict; see this module's docstring for the full schema and the
    honesty gates that make it refuse instead of guessing.
    """
    assumptions: dict = {}
    try:
        import printworthy

        from . import pipeline
        from . import profiles as mp_profiles
        from . import slicer as mp_slicer
    except Exception as e:
        return _refuse(f"printworthy import failed: {type(e).__name__}: {e}",
                       verdict="ERROR")

    clean_rates, rate_note = _load_rates(rates)
    if clean_rates is None:
        return _refuse(rate_note)

    # resolve the profile dict up front (also feeds the slicer estimate) -----
    try:
        prof_dict = mp_profiles.get_profile(profile)
    except Exception as e:
        return _refuse(f"could not resolve profile {profile!r}: "
                      f"{type(e).__name__}: {e}", verdict="ERROR")
    profile_hash = hashlib.sha256(
        json.dumps(prof_dict, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]

    assumptions.update({
        "printworthy_version": getattr(printworthy, "__version__", None),
        "profile_name": prof_dict.get("name"),
        "profile_hash": profile_hash,
        "rates": dict(clean_rates),
    })

    # best-effort determinism: seed the global RNG before the fixer's
    # deviation certificate samples the original surface (trimesh 4.11.5's
    # Trimesh.sample() is unseeded) -- see module docstring DETERMINISM.
    random.seed(0)
    try:
        import numpy as _np
        _np.random.seed(0)
    except Exception:
        pass

    res = pipeline.prep(path_or_mesh, profile=profile, material=material,
                        fix=True, orient=True, check_only=False,
                        slicer_savings=False, out_dir=out_dir,
                        print_mm=print_mm, verbose=verbose)

    if not res.get("ok"):
        return _refuse(
            "this mesh is not quotable: " +
            str(res.get("headline") or res.get("error") or res.get("verdict")),
            verdict=res.get("verdict", "ERROR"),
            currency=clean_rates.get("currency"), assumptions=assumptions)

    verdict = res.get("verdict")
    cert = res.get("cert") or {}
    printable_as_is = cert.get("verdict") == "PASS"

    if verdict == "FAIL":
        return _refuse(
            "refused: this mesh is not printable even after the fixer's "
            "best attempt (" + str(res.get("headline") or "") + "). Quoting "
            "a price for an object that will not print would not be honest.",
            verdict=verdict, currency=clean_rates.get("currency"),
            assumptions=assumptions, printable_as_is=printable_as_is)

    prep_stl = (res.get("files") or {}).get("prep_stl")
    if not prep_stl or not os.path.isfile(prep_stl):
        return _refuse("no prepped STL was produced -- cannot quote.",
                       verdict="ERROR", currency=clean_rates.get("currency"),
                       assumptions=assumptions, printable_as_is=printable_as_is)

    fix_info = res.get("fix") or {}
    dc = fix_info.get("deviation_certificate") or {}
    fix_summary = None
    if fix_info:
        fix_summary = {
            "note": fix_info.get("note"),
            "before_verdict": fix_info.get("before_verdict"),
            "after_verdict": fix_info.get("after_verdict"),
            "surface_unchanged_pct": dc.get("surface_unchanged_pct"),
            "max_deviation_mm": dc.get("max_deviation_mm"),
            "used_voxel_seal": dc.get("used_voxel_seal"),
            "rolled_back": dc.get("rolled_back"),
            "genus_in": dc.get("genus_in"),
            "genus_out": dc.get("genus_out"),
            "watertight": dc.get("watertight"),
        }
    labor_reasons = _labor_signals(fix_info)
    labor_flag = bool(labor_reasons)

    slice_out = (os.path.join(res["out_dir"], "quote_slice")
                if res.get("out_dir") else None)
    est = mp_slicer.estimate(prep_stl, profile=prof_dict, slicer=slicer,
                             timeout_s=timeout_s, out_dir=slice_out)
    assumptions["slicer"] = est.get("slicer")
    assumptions["slicer_note"] = est.get("note")
    if not est.get("ok"):
        return _refuse("refused: no usable slicer estimate -- " +
                       str(est.get("note")),
                       verdict=verdict, currency=clean_rates.get("currency"),
                       assumptions=assumptions, printable_as_is=printable_as_is,
                       fix_summary=fix_summary, labor_flag=labor_flag)

    filament_mm3 = est.get("filament_mm3")
    if filament_mm3 is None:
        return _refuse("refused: the slicer produced no filament-volume "
                       "estimate -- cannot price material cost.",
                       verdict=verdict, currency=clean_rates.get("currency"),
                       assumptions=assumptions, printable_as_is=printable_as_is,
                       fix_summary=fix_summary, labor_flag=labor_flag)

    filament_cm3 = filament_mm3 / 1000.0
    material_used = str(res.get("material") or material or prof_dict.get("material") or "PLA")
    filament_g = est.get("filament_g")
    grams_source = "slicer"
    if not filament_g:                      # None or 0.0 -> config-free profile
        density = _density_for(material_used)
        if density is None:
            return _refuse(
                f"refused: no density known for material {material_used!r} "
                "and the slicer reported 0 g (config-free profile) -- "
                "cannot price material cost honestly.",
                verdict=verdict, currency=clean_rates.get("currency"),
                assumptions=assumptions, printable_as_is=printable_as_is,
                fix_summary=fix_summary, labor_flag=labor_flag)
        filament_g = filament_cm3 * density
        grams_source = "density_table"
        assumptions["density_g_cm3"] = density
        assumptions["density_source"] = _DENSITY_SOURCE
    assumptions["grams_source"] = grams_source

    if not filament_g or filament_g <= 0:
        return _refuse("refused: computed filament grams was zero -- not "
                       "pricing a job at $0.", verdict=verdict,
                       currency=clean_rates.get("currency"),
                       assumptions=assumptions, printable_as_is=printable_as_is,
                       fix_summary=fix_summary, labor_flag=labor_flag)

    print_time_s = est.get("print_time_s")
    print_time_h = (print_time_s / 3600.0) if print_time_s is not None else None

    kg = filament_g / 1000.0
    material_cost = kg * clean_rates["material_per_kg"]
    machine_cost = (print_time_h or 0.0) * clean_rates["machine_per_h"]
    labor_base = clean_rates["labor_flat"]
    subtotal = material_cost + machine_cost + labor_base
    total = max(clean_rates["min_price"],
               subtotal * (1.0 + clean_rates["margin_pct"] / 100.0))
    suggested_labor_surcharge = clean_rates["labor_flat"] if labor_flag else 0.0

    return {
        "ok": True,
        "verdict": verdict,
        "printable_as_is": printable_as_is,
        "fix_summary": fix_summary,
        "filament_g": round(filament_g, 2),
        "filament_cm3": round(filament_cm3, 3),
        "print_time_h": round(print_time_h, 3) if print_time_h is not None else None,
        "machine_cost": round(machine_cost, 2),
        "material_cost": round(material_cost, 2),
        "labor_flag": labor_flag,
        "labor_reasons": labor_reasons,
        "suggested_labor_surcharge": round(suggested_labor_surcharge, 2),
        "total": round(total, 2),
        "currency": clean_rates.get("currency"),
        "material": material_used,
        "profile": prof_dict.get("name"),
        "assumptions": assumptions,
        "files": {"prep_stl": prep_stl, "gcode": est.get("gcode_path"),
                 "report_md": (res.get("files") or {}).get("report_md")},
        "out_dir": res.get("out_dir"),
        "note": ("ESTIMATE from a config-free slice unless your printer "
                "profile was supplied to the profile= argument; grams via "
                f"{grams_source}; total = (material + machine + base labor) "
                "x (1 + margin), floored at min_price. suggested_labor_"
                "surcharge is a FLAG, not included in total -- review "
                "before invoicing a heavy-repair job."),
    }


def _scalars(d, prefix="", out=None):
    """The plain values of a quote, one level deep, for the table."""
    out = {} if out is None else out
    for k, v in d.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[f"{prefix}{k}"] = v
        elif isinstance(v, dict) and not prefix:
            _scalars(v, prefix=f"{k}.", out=out)
    return out


def quote_batch(paths, *, rates=None, csv_path=None, out_dir=None, **kw):
    """Many meshes -> list of `quote()` dicts + an optional quotes.csv.

    `paths` is a list of mesh files. They run one after the other.
    Never raises.
    """
    try:
        paths = [os.fspath(p) for p in paths]
    except Exception as e:
        return {"ok": False, "n_total": 0, "n_ok": 0, "quotes": [],
                "csv_path": None,
                "note": f"paths must be an iterable of file paths: {e}"}

    quotes, rows = [], []
    from .batch import names
    for p, stem in zip(paths, names(paths)):
        this_out = os.path.join(str(out_dir), stem) if out_dir else None
        try:
            q = quote(p, rates=rates, out_dir=this_out, **kw)
        except Exception as e:                    # never-raise per file
            q = _refuse(f"quote failed: {type(e).__name__}: {e}",
                       verdict="ERROR")
        quotes.append(q)
        row = {"file": os.path.basename(p)}
        row.update({k: v for k, v in _scalars(q).items() if k not in row})
        rows.append(row)

    n_ok = sum(1 for q in quotes if q.get("ok"))
    csv_note = None
    if csv_path:
        try:
            cols = ["file", "ok", "verdict", "total", "currency", "filament_g",
                   "print_time_h", "labor_flag"]
            cols += sorted({k for r in rows for k in r} - set(cols))
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
        except Exception as e:
            csv_note = f"quotes.csv write failed: {type(e).__name__}: {e}"
            csv_path = None

    return {"ok": bool(quotes) and n_ok == len(quotes), "n_total": len(quotes),
            "n_ok": n_ok, "quotes": quotes, "csv_path": csv_path,
            "note": csv_note or (f"{n_ok}/{len(quotes)} meshes quoted"
                                 if quotes else "no paths given")}
