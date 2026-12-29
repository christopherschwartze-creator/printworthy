"""One page to hand over with a part: what was checked, what was changed, and the fingerprint of
the file, so that anybody can tell whether the file they have is the one that was checked.

    write_pdf(result, out_pdf=None) -> path        `result` is what printworthy.prep() returned
"""
from __future__ import annotations

import hashlib
import os
import textwrap

NOT = ("This page sums up automatic geometry checks. It does not promise that the part will print, how strong it is, "
       "or that it is fit for any purpose, and it does not replace looking at the part yourself. "
       "To check the file: its SHA-256 (Windows: certutil -hashfile FILE SHA256) must be the one above.")


def fingerprint(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def lines(result):
    """What the page says, as (style, text). Numbers are taken from the result as they are."""
    js, files, name = result.get("report_json") or {}, result.get("files") or {}, None
    out = [("h", "Files")]
    for key in ("prep_stl", "project_3mf", "colour_3mf"):
        p = files.get(key)
        if p and os.path.exists(p):
            name = name or os.path.basename(files.get("input") or p)
            out.append(("t", f"{os.path.basename(p)}, {os.path.getsize(p) / 1e6:.2f} MB, SHA-256:"))
            out.append(("m", fingerprint(p)))
    out += [("h", "Verdict: " + str(result.get("verdict"))), ("t", result.get("headline") or "")]
    size = result.get("extents_mm") or ((js.get("facts") or {}).get("bbox_mm"))
    if size:
        out += [("h", "Size"), ("t", " x ".join(f"{x:.1f}" for x in size) + " mm" + (f" ({str(result['units_source']).replace('_', ' ')})" if result.get("units_source") else ""))]
        if (result.get("size_advice") or {}).get("text"):
            out.append(("t", result["size_advice"]["text"]))
    fix = js.get("fix") or {}
    if fix.get("fidelity_line"):
        out += [("h", "Changes to the model"), ("t", fix["fidelity_line"])]
    settings = result.get("print_settings") or {}
    if settings:
        out += [("h", "Print settings it needs"), ("t", f"{js.get('material') or ''}, " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in settings.items() if isinstance(v, (str, int, float, bool))))]
    if js.get("issues"):
        out.append(("h", "To be aware of"))
        out += [("t", "- " + i["title"]) for i in js["issues"]]
    if js.get("good"):
        out += [("h", "Checked and good")] + [("t", "- " + g) for g in js["good"]]
    return name or "part", out + [("h", "What this page is not"), ("s", NOT)]


def write_pdf(result, out_pdf=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    from matplotlib.figure import Figure
    out_pdf = out_pdf or os.path.join(result["out_dir"], "report.pdf")
    name, body = lines(result)
    pt, wide = dict(h=11.5, t=9, m=8, s=7.5), dict(h=80, t=104, m=100, s=125)
    rows = [(k, w) for k, text in body for w in textwrap.wrap(str(text), wide[k], break_on_hyphens=False) or [""]]
    pictures = [p for p in dict.fromkeys((result.get("renders") or {}).values() if isinstance(result.get("renders"), dict) else result.get("renders") or [])
                if isinstance(p, str) and p.lower().endswith(".png") and os.path.exists(p)][:1]
    need = sum(pt[k] * 1.4 + (7 if k == "h" else 0) for k, _ in rows)
    room = 11.69 * 72 - 95 - (190 if pictures else 0)
    small = min(1.0, room / need)
    with matplotlib.rc_context({"pdf.compression": 0, "pdf.fonttype": 42}):
        fig = Figure(figsize=(8.27, 11.69))
        FigureCanvasPdf(fig)
        y = 1 - 40 / (11.69 * 72)
        down = lambda p: p / (11.69 * 72)
        fig.text(0.07, y, f"Print report: {name}", size=17, weight="bold", va="top", parse_math=False)
        y -= down(30)
        if pictures:
            import matplotlib.image as image
            ax = fig.add_axes([0.07, y - down(185), 0.86, down(180)])
            ax.imshow(image.imread(pictures[0]))
            ax.axis("off")
            y -= down(190)
        for k, text in rows:
            y -= down(7 * small) if k == "h" else 0
            fig.text(0.07, y, text, size=pt[k] * small, weight="bold" if k == "h" else "normal", va="top",
                     family="monospace" if k == "m" else "sans-serif", color="0.35" if k == "s" else "black", parse_math=False)
            y -= down(pt[k] * 1.4 * small)
        fig.savefig(out_pdf, format="pdf", metadata={"Title": f"Print report: {name}", "CreationDate": None})
    return out_pdf
