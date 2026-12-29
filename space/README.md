---
title: printworthy
emoji: 🖨️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.19.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Drop a 3D model, get a print-ready file + review
---

# printworthy — get your 3D model ready for a print

Drop a 3D model (GLB / OBJ / STL / PLY / OFF / 3MF). Returns:

- **One verdict** in plain words: ready to print / not printable yet.
- **Tweak** with clear measurement: *we changed X% of your surface,
  max deviation Y mm* — the rest is exactly your original.
- **Sanity check**: maintains file size.
- **A design review**: identifies thin walls, trapped pockets, support-heavy angles,
  and offers a suggested printing orientation with visual risk previews.
- **Downloads**: the fixed model as `prep.stl`, and as `prep.3mf` with the settings it
  needs (supports, brim, layer height) for PrusaSlicer, Orca and Bambu Studio, and a
  shop-ready review (`review.md`).
- **Options**: a base to stand on, a hollow inside with drain holes for resin, the
  model's own colours in 2 to 8 filaments (`colour.3mf`), many models at once.
- **Optional warp prediction** (~1 min): a real physics simulation,
  clearly labeled *uncalibrated* — it shows where and roughly how much,
  not certified numbers.

**Privacy:** files are processed in memory, not stored, logged, or used
for statistic or training — nothing is uploaded anywhere except this Space.
Limits: 25 MB / 3M triangles.

Free and open source (MIT): https://github.com/christopherschwartze-creator/printworthy