# printworthy

> **Drop a mesh, get a print-ready package — or a plain-English explanation of why not.**
> Permissive, geometric/FEM-based, honest about its limits. Not a slicer, not artist-grade,
> not a hosted service.

`printworthy` takes a messy triangle mesh (from Meshy/Tripo/Rodin/Hunyuan, a phone scan, a
CAD export) and runs the whole prep in one call: printability check → source-accurate
repair (with a deviation certificate) → build orientation → warp/strength physics →
graded-infill 3MF where it actually helps → a plain-language report. Every stage is
validated against closed-form solutions, controls, or independent validators — and every
output says plainly what it does and does **not** certify. It never crashes on bad input
and never reports success over a non-printable result — verified across a 143-cell matrix
of pathological inputs (every entry point × empty/NaN/inside-out/oversize/corrupt/non-mesh/
real-broken-AI files): 141/141 product cells clean, the only 2 failures being deliberately
planted tripwires that prove detection works. See `FOOLPROOF_REPORT.md` (July 2026; after the
December rewrite, 18 bad inputs were rerun through `prep()` with no crash and no false success).

> ℹ️ Name status: the `printworthy` package name is **unclaimed on PyPI** (verified
> 2026-07-03) — but the package is **not published there**; install from source.
> Trademark is **not cleared**: preliminary name research (PyPI / GitHub / HF /
> web) is written up in `NAME_RESEARCH.md` — that is research to hand to counsel,
> **not** a clearance. Get counsel sign-off before the first public release. See
> also `RELEASE_MANIFEST.md`.

## See it

**Diagnose → source-accurate fix, on a real AI-generated mesh.** A 54,672-face axe from an
image-to-3D model: the risk heatmap flags the blocking issue, then the fix keeps the surface
verbatim and certifies exactly what changed.
(Figure from the July version; thin walls are now also built up, unless you pass `--keep-shape`.)

![Diagnose then certified fix of a real AI-generated axe: risk heatmap on the left flags a FAIL (thinnest wall 0.23 mm, one phantom tunnel); the fix keeps 100% of the surface, 0.000 mm max deviation, watertight, topology preserved.](docs/images/before-after-fix.png)

**Measured on 115 models (2026-12-22).** An independent script (`tests/print_grade.py`, which
does not import `printworthy`) asks PrusaSlicer and its own geometry checks whether each output
is good to print: sealed with every face pointing out, one solid, nothing hanging in the air,
stands on the bed, and at least 95 % of the material actually gets extruded.

| Models | Good to print |
|---|---|
| 75 AI models (Meshy, Hunyuan3D, SF3D), printed at 60 mm; used during development | 75 of 75 |
| 40 random Thingi10K models, first run blind, then again on the final code | 40 of 40 both times |

The previous version scored 0 of 12 on the 12 AI models it was graded on. The shape is kept: the
median model has 99.5 % (AI) or 100 % (Thingi10K) of its surface unchanged. Exceptions are
models whose walls are thinner than the nozzle everywhere (3 of 75: a guitar, an axe, a stapler);
those get walls of about 0.6 mm, which moves their surface by up to 0.7 mm. A cup or vase drawn as
a single open skin gets a 1.2 mm wall on the inside and stays open. "Good to print" is a
slicer and geometry result. **No test print has been made yet**, and most models still need
supports or a brim. `printworthy`'s own verdict agrees on all 115. In a separate set of ten open
surfaces it missed one: a 5 mm part that falls over got only a warning about its size.

**Printability risk heatmap** — geometric heuristics (45° overhang + Shape-Diameter thin-wall
+ warp + support-scar), oriented to minimise supports. Not a slicer simulation.

![Six-panel printability risk heatmap of the axe: combined risk, overhang, thin-wall and warp channels, blue = safe, red = high risk.](docs/images/risk-heatmap-ai-axe.png)

**Graded infill / reinforce** — the FEM load path drives a dense-core modifier where stress
concentrates (red), plain infill elsewhere; exported as a slicer-ready 3MF. Here mean von
Mises in the reinforced core is **6.64** vs **3.41** in a random-placement control
(*relative/comparative, uncalibrated* importance field — not a certified safety margin).

![Cantilever beam in grey with a red dense-core infill modifier following the high-stress load path from root to tip.](docs/images/reinforce-dense-core.png)

**Warp prediction** — inherent-strain FEM (reproduces the Timoshenko bimetal closed form
under refinement). Flat PLA bracket, predicted **0.103 mm** corner lift, distortion ×127 for
visibility. Labeled **UNCALIBRATED** — a lower bound until the one-coupon calibration.

![Flat bracket shown undeformed on the bed and after release, coloured by predicted off-bed corner lift; annotated as a PLA uncalibrated inherent-strain estimate.](docs/images/warp-prediction.png)

**Fix certificate** — every fix ships an auditable summary: delivered-file SHA-256, surface
kept %, max deviation, dimensions, and an explicit "what this certificate is **NOT**" block.

![printworthy fix certificate showing SHA-256 of the delivered STL, verdict ready, surface kept 100%, max deviation 0.0 mm, and a disclaimer that it is not a guarantee the part will print.](docs/images/fix-certificate.png)

**Risk-driven supports** — the premortem risk field places **SupportEnforcer** volumes only
where risk is real (schema-verified against PrusaSlicer; slicing effect MEASURED, not
asserted — a real overhang gained **+1.27 cm³ / +42.5 %** support material with auto-detect
off, `S2_FEATURES_REPORT.md`).

![Support-zone view of a comb-like part oriented on the build plate with the risk field driving where supports are enforced.](docs/images/support-zones.png)

**What it handles** — a slice of the real test corpus (AI image-to-3D + CAD parts) that the
pipeline runs end-to-end; `pf` = printability fraction, `fr` = high-risk area fraction.

![Gallery of sixteen real meshes — brackets, enclosures, hinges, plates — each labelled with face count, printability fraction and extents.](docs/images/corpus-gallery.png)

## One command, one call

| Entry | Does | Honest scope |
|---|---|---|
| **`printworthy prep part.glb`** | The full pipeline: verdict + repair + orient + physics + graded 3MF + report, packaged into an output folder. | Physics estimates are labeled uncalibrated until you run the one-coupon calibration. |
| **`printworthy check part.glb`** | Analysis only — **PASS / WARN / FAIL** with the reason, *where*, and the fix. Nothing is modified. | Geometric heuristics + a real (uncalibrated) warp FEM. Advisory, not a slicer. |
| **`printworthy fix part.glb`** | The source-accurate repair alone (before→after, ~100 % of the surface kept verbatim, max-deviation certificate). | Fidelity is measured, not assumed; garbage topology gets an honest refusal, not a mangled "fix". |
| **`printworthy reinforce bracket.stl`** | Mesh + load case → slicer-ready **3MF with graded infill** (dense on the FEM load path). PrusaSlicer/Orca/Bambu print it as-is. Includes a gradient pre-screen that tells you when plain uniform infill is the better deal. | Importance field is *relative* load (uncalibrated), not a certified safety margin. |
| **`printworthy calibrate`** | One printed coupon → a per-printer/filament scale that turns warp estimates into calibrated millimetres. | One scalar per (printer, filament, profile). |
| **`printworthy app`** | The same pipeline as a local drag-and-drop web app (Gradio). | Local only; nothing is uploaded anywhere. |

> The **auto-rig** tool (static mesh → posable glTF-2.0 rig) ships as a separate package —
> it is not part of `printworthy`.

Under them sits a **reduced-order FEM for 3D printing** (`scikit-fem` + `pyamg`): an
inherent-strain **warp** predictor (reproduces the Timoshenko bimetal closed form under
refinement) and an orthotropic **strength / orient-for-strength** channel — with a
one-coupon **calibration** that turns the uncalibrated estimate into a certified millimetre
for your exact printer + filament.

## Honest framing (read this)

- **Permissive only.** Every runtime dependency is MIT / BSD / Apache / MPL-2 (see
  `THIRD_PARTY_NOTICES.md`). No GPL, no copyleft, no proprietary/non-commercial code. A
  bundled `license_guard.py` scans the source and *proves* it.
- **Geometric / FEM, not learned.** No ML model, no training, no GPU required. The FEM
  solver is certified against closed forms; the print *predictions* on top are physics-based
  **estimates** (right sign/shape/trend + order of magnitude), not certified numbers until
  you run the coupon calibration.
- **"Watertight" ≠ "genus-correct"**; verdicts are advisory triage.
- **One unwalked gate per tool:** the headless validation is strong (closed forms, controls,
  a real PrusaSlicer CLI in the loop), but the *physical* confirmation is yours — print one
  warp coupon, load one graded bracket.
- **Not a venture product.** This is a free, open, credibility/utility release. The ML
  rigging platforms own the production-rig market; the slicer/CAD incumbents own
  optimization. `printworthy` fills the lightweight-permissive-geometric gap they leave.

## Install

`printworthy` is **not published to PyPI** — it is open-source and installed from
source. From a local clone (works today):

```bash
git clone https://github.com/christopherschwartze-creator/printworthy.git
cd printworthy
pip install .                       # core (permissive only)
pip install ".[fast]"               # + faster decimation
```

Or, once the repo is public, install straight from GitHub without cloning:

```bash
pip install "git+https://github.com/christopherschwartze-creator/printworthy.git"
```

The Hugging Face Space bundles its own wheel, so users of the hosted demo
install nothing.

## Quickstart

```bash
# the whole pipeline in one shot -> output folder with prep.stl + report + renders
printworthy prep mypart.glb

# check only (nothing modified): verdict + the one reason + where + the fix
printworthy check mypart.glb

# graded-infill 3MF for a loaded part (open the .3mf in PrusaSlicer)
printworthy reinforce bracket.stl -o reinforced.3mf --load-axis 2 --force 200 \
    --tiers "55:50:mid,85:100:core"

# local drag-and-drop web app
printworthy app
```

```python
import printworthy
result = printworthy.prep("mypart.glb", profile="generic_fdm", reinforce_load="z")
print(result["verdict"], "-", result["headline"])   # never raises
```

## Roadmap & feature status (each module carries its full build plan)

| Feature | Stub | One line |
|---|---|---|
| **Warp pre-compensation** | `core/warp_precomp.py` — stub here; **implemented in the separate pro package** | Invert the validated warp field: pre-deform the mesh so the print comes off the bed straight. The flagship. |
| **Risk-driven supports** | `core/support_mods.py` — **implemented** | Premortem risk field → schema-verified **SupportEnforcer / SupportBlocker** volumes (PrusaSlicer `Model.cpp`/`3mf.cpp`); the slicing effect (enforcer adds / blocker removes support material) is MEASURED via a CLI proof, not asserted — `printworthy prep --supports` CLI wiring not yet landed, call `support_mods()` directly. |
| **Stress-mapped multi-material** | `core/multimaterial.py` — stub here; **implemented in the separate pro package** (real T0/T1 tool changes measured in gcode) | The reinforce field assigns **extruders**: rigid on the load path, soft/cheap elsewhere. |
| **Smart split + connectors** | `split.py` (`plan_seams`, `plan_connectors`) — **implemented** | Seams scored (concavity/load/area) into concave creases (EI neck-cut) or CoACD interfaces, exact `manifold3d` boolean cut with a labeled fallback ladder, peg/socket connectors + fit coupon — opt-in via `split_for_bed(mesh, profile, smart=True)`. |
| **Instant print quotes** | `quote.py` — stub here; **implemented in the separate pro package** (byte-reproducible quote body; refuses without a rate card) | Bureau intake: verdict + fix certificate + reproducible cost quote, single file or batch. |
| **Trust map (AI-invented detector)** | `core/trust_map.py` — **implemented**; wired opt-in via `prep(..., trust_camera=...)` | Per-face **geometric visibility** check against the source camera: green = the photo actually showed this face, red = back-facing/occluded/out-of-frame and invented by the AI, blue = added by the repair step. Free & public — it's the honesty headline, not a paywall. Needs an *explicit, calibrated* source camera (`trust_map.Camera`); with no camera the feature is simply **absent**, never inferred or faked. Pose *estimation* from a bare image is shipped experimental inside `trust_map.py` but not yet reachable from `prep()` — that image-upload input surface is still open. Near-silhouette faces are shown *soft* (low confidence); on a dense mesh the base-pose uncertainty band is an approximation, so an **opt-in, RAM-gated pose-stability certification** (`trust_map(..., pose_jitter_deg=2.0)`) re-measures a ±2° camera-orbit and folds every actually-flipping face into the soft band — closing the pose-precision gate *within* the certified cone by measurement (flips beyond it stay a disclosed residual; validated on the real corpus, see `Applied/Quasi/provenance/results/trust_map_pose_jitter_validation.json`). See it: `printworthy.prep(mesh, trust_camera=trust_map.Camera.look_at(position=[0,0,60], target=[0,0,0]))` — a `trust.png` overlay (green/orange/blue) lands next to the other renders, and `result["channels"]["trust"]["frac_invented_pct"]` gives the area-weighted number. |

Rows marked **implemented** are real, verified features in this package. The remaining
public stubs are callable and return an honest `{"ok": False, "implemented": False, note}`
— nothing pretends to work before it does. Pro-package rows are proprietary
implementations sold separately; their public stubs (with full build plans) stay here in
good faith.

## Status

Alpha / staging. The code is built and validated; this repository is the **clean OSS
perimeter** (license, notices, packaging, GPL guard). The source modules are vendored per
`RELEASE_MANIFEST.md`. See `CHANGELOG.md`.

## License

MIT — see `LICENSE`. Third-party components: `THIRD_PARTY_NOTICES.md`.
