# Changelog

All notable changes to **printworthy** are recorded here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); versions follow SemVer.

## Unreleased

### Changed
- **Everything is free.** What was planned as a paid package is now part of this one, see below.
- Resin mode builds up walls thinner than 0.42 mm; it used to measure against the pixel size, and a
  0.06 mm wall passed.
- `batch_prep` writes a short table instead of some hundred columns, and two files with the same
  name (chair.glb, chair.stl) no longer share one folder.

### Added
- **Printing in several colours** (`printworthy colour`, `core/colour_print.py`, and in the app).
  A textured model becomes a printable part painted in 2 to 16 filaments: `colour.3mf` for
  PrusaSlicer, Orca and Bambu Studio. The colours are chosen for the model, or you name your own.
- **Price quotes** (`printworthy quote`): one file or a folder, from your own rates; the same file
  always gets the same price, and without rates there is none.
- **Warp pre-compensation** (`printworthy precompensate`): bends the part against the warp that is
  predicted. If the prediction does not get better, the part comes back unchanged.
- **Two materials by load** (`printworthy multimat`): the rigid one where the part is stressed most.
- **`prep --pdf`**: one page to hand over with the part, with the fingerprint of the file.
- **A base** (`core/plinth.py`; `--base round|oval|square|outline`, `prep(base=...)`). The part
  stands upright on a base as wide as its feet and its balance need: it survives being tipped by
  20 degrees. The model sinks in just far enough (at most 1 mm) for every foot to be fused.
- **Hollowing with drain holes for resin** (`core/hollow.py`; `--hollow [WALL] --drain MM`). The wall
  is measured in all directions, so it is nowhere thinner than asked; thin arms stay solid. Every
  cavity gets two holes near its bottom; one that is too small for a hole stays solid, so nothing
  is ever sealed in.
- **The smallest size that prints well** (`core/size_advice.py`), in every report: how much of the
  surface sits on walls too thin for the nozzle at this size, how much of the outline is too fine
  for a printed line, and from which size on it prints as drawn. The report names which of the two
  sets the limit.
- **`prep.3mf`** next to `prep.stl`: the same part with the settings it needs (layer height, supports,
  brim). They are set for the part, so your own printer and filament profiles stay. `--open` starts
  the installed slicer with it (`slicer.open_in_slicer`; `PRINTWORTHY_SLICER` points to one that is
  not in a usual place).
- **Folders**: `check`, `fix` and `prep` take a folder. A broken file gets a line that says why and
  never stops the others. All finished parts lie side by side as `<name>.stl`, next to one table.
- **App**: base, hollowing and resin printers; a tab for many models at once; a button that opens the
  result in the slicer when the app runs on your own computer.
- `result["transform"]`: where a point of the uploaded file ends up in `prep.stl`.
- `tests/features.py`: known answers for all of this, each with a control that must fail.
- **Certificate baseline = the uploaded file** (`core/_upload_baseline.py`). The
  repair certificate measured the fix against the analysis copy (welded, maybe
  decimated) and so could not see anything ingress processing did first. Every
  fix is now also measured against the user's own file: % of the uploaded
  surface within tolerance, max/p99 deviation (exact, queried against the small
  output), plus pieces / watertight / surface area upload vs output — geometry
  alone cannot see a shatter-and-seal (controls: it reads 100% kept / 0.000 mm),
  the piece count can. The headline fidelity line, the review's trust numbers
  (worse of repair-step and vs-upload) and a top review warning use it; a
  fragmented output can never be a PASS. Corpus: 69/69 measured; vs-upload max
  deviation averages 0.157 mm (repair step alone claimed 0.012 mm); flags 4
  Hunyuan meshes that decimation still splits (crane 28 → 293 pieces).
- **The output is now one clean solid that stands on the bed** (`core/print_ready.py`).
  "Watertight" used to mean every edge has two faces; it did not notice faces that
  point the wrong way, and a third of the "watertight" files had some. Now, on by
  default: the closed surface is kept as it is (`close_shells`: loose flaps cut off,
  pinholes capped; a rebuild from voxels is now only the fallback), faces are turned
  consistently, overlapping pieces are fused, sealed hollows are filled, open sheets
  come back as printable walls, walls thinner than the nozzle are built up, loose
  pieces are bridged or dropped, and the part gets a pose it can stand in with a
  flat foot (at most 1 mm is shaved off the bottom). Every change is listed in the
  report. `--keep-shape` / `prep(keep_shape=True)` turns off wall build-up and shaving.
- **Open surfaces stay open** (`print_ready.wall_open`). A cup, vase or lampshade drawn as
  one skin used to be closed over and printed as a block. It now gets a wall (1.2 mm, or
  three nozzle widths if that is more) on the inside; the outside stays exactly as drawn.
  A sheet that encloses nothing, such as a leaf, grows evenly on both sides. If the only
  opening is underneath, it is a missing base and is still closed, with a warning. So is a
  missing face with a hole in it, such as the end of a thick pipe.
- **Fewer false "wall too thin" refusals**: a large face whose centre happens to lie in a crease
  no longer counts as a thin wall; it has to be thin at most of the points measured.
- **`tests/print_grade.py`**: an independent grader. It does not import printworthy;
  it asks PrusaSlicer and its own geometry checks whether a file is good to print.
- After-fix verdicts "Not a clean solid", "separate piece(s) hang in the air" and
  "Does not stand on its own", measured on the exact file that ships.

### Removed
- **Quad retopology** (`--retopo`, `core.quad_remesh` and its helpers, the
  `retopo-pyqf` extra): moved to a separate package. Fewer triangles do not make a
  print better; plain simplification keeps the shape closer.
- `--thicken` / `core/_thicken.py` (never released): replaced by the default wall build-up.

### Changed
- Local upload cap raised from 25 MB to 250 MB (the hosted demo keeps 25 MB).
- Upload surface that ends up hidden inside the solid is counted apart in the
  certificate (`hidden_inside_pct`), not as damage.
- A sealed internal cavity is **INFO in FDM mode** (prints as an air pocket),
  still blocking for resin/powder or unknown mode (`build_cert(mode=...)`).
- After the automatic fix the headline says the issues "remain after the
  automatic fix" instead of pointing back at "the free Fix"
  (`preflight_core.cert_headline`, shared with the cavity cross-check).

### Fixed
- **Textured GLBs over the 60k-face ingress cap were shattered before analysis.**
  `_mesh_util.decimate()` ran quadric decimation on the raw, seam-split mesh
  (exporters duplicate every vertex along UV/normal seams), so each UV island was
  simplified on its own and the shared borders pulled apart — before the
  pipeline's seam weld ever ran. A sealed one-piece Meshy wineglass reached the
  fixer as 384 pieces / 11,228 open edges; the fixer then sealed every shard into
  its own shell, and back-to-back shards read as 0.00 mm walls → false FAIL.
  `decimate()` now welds by position first (new `weld_positions()`); the two
  direct `simplify_quadric_decimation` calls in `_solidify.py` route through it.
  Measured on the Forge corpus (271 meshes): edges torn open by ingress
  320,217 → 2,523; the 19 affected Meshy uploads within the size cap went
  19 FAIL → 11 WARN / 8 FAIL (remaining FAILs are real sub-nozzle walls at the
  60 mm default size), fixed outputs 227–1,717 pieces → 1–5 (two inputs that are
  genuinely multi-part excepted). Meshes not decimated are unchanged.
  Regression: `printworthy.core._mesh_util.selftest()` (100-chart seam-split
  sphere; read 86 pieces / 1,472 open edges before the fix).

## [0.1.0a1] — unreleased (launch-ready; alpha, not yet published)

> Version note: bumped off the `0.1.0.dev0` development marker to the alpha
> pre-release `0.1.0a1`. Still **not published to PyPI** — install from source
> (see README). "Alpha" (not `rc`/`1.0`) is deliberate: the code is
> feature-complete and fuzz-hardened, but the first real-hardware Space deploy
> and the physical print validations (warp coupon, load test) are still
> unwalked. Promote to `0.1.0` at the actual public release if desired.


The complete free tier: one-call prep pipeline, hardened, packaged for
Hugging Face Spaces, with demo assets and launch collateral. A separate
proprietary pro package (warp pre-compensation, retopo-pro, quotes,
multi-material, credit-gated Pro Space) exists outside this repo; its public
stubs here carry the full build plans.

### Added
- **`printworthy.prep()` one-call pipeline** (`pipeline.py`): load → ingress
  guards → analyze (premortem / traps / topology / unit scan) → source-accurate
  **fix** (deviation certificate, never-worse rollback, fidelity-gated
  sealing) → orient → optional warp/strength FEM → graded-infill 3MF →
  bed-fit → slicer savings → plain-language report. Never raises; never
  reports success over a non-printable result.
- **Printability gate** (`core/_printability.py`) — a PASS verdict is
  structurally impossible over inside-out / non-watertight / degenerate
  output; out_dir writability probed at ingress; deliverable-exists check
  before any success verdict.
- **Print-FEM** (`scikit-fem` + `pyamg`): inherent-strain warp
  (Timoshenko-validated), orthotropic strength / orient-for-strength,
  explicit `length_unit` Pa bridge + metre-scale `unit_warning`, one-coupon
  **calibration** (`printworthy calibrate`).
- **`reinforce`** — graded-infill 3MF (schema source-verified against
  PrusaSlicer `3mf.cpp`; CLI-proven 1.85× modifier application) + the
  **gradient pre-screen** (`recommend_grading`): grading is offered only when
  the stress gradient beats the recipe ratio (~5.3×) — measured to separate
  the parts where grading wins (+20–35 % material) from the majority where
  uniform infill is the better deal.
- **Risk-driven support enforcers/blockers** (`core/support_mods.py` +
  `printworthy supports`, `prep --supports`): premortem risk field →
  `SupportEnforcer`/`SupportBlocker` volumes (strings source-verified against
  PrusaSlicer `Model.cpp`; slicing effect measured, not asserted:
  enforcer +42.5 % / blocker −26.7 % support material on the control part).
- **Smart bed-split** (`split.py`, `split_for_bed(..., smart=True)`): seams
  scored into concave creases (dumbbell control: seam lands dead-center on
  the neck), exact `manifold3d` cuts on the original mesh, peg/socket
  connectors + printable `fit_coupon()`, labeled fallback ladder; CoACD
  isolated in a wall-clock-bounded subprocess (a native crash can no longer
  take down the host process).
- **Novice review document** (`report.build_review`) — one page,
  verdict-first (READY / NOT READY YET / WE COULDN'T READ THIS FILE), the
  trust line ("we touched X % of your surface, max deviation Y mm"), a
  copy-pasteable "for your print shop" block, every warning with exactly one
  next action; `review_selfcheck()` enforces ~23 acceptance criteria
  mechanically.
- **Hugging Face Space packaging** (`space/`): pinned requirements, wheel
  delivery + `check_wheel.py` staleness guard (it has caught two stale wheels
  to date), `preset="space"` hosted bundle (soft time budget, capped FEM,
  keep-original-size default), `DEPLOY.md` + the full first-timer guide
  `PUBLISH_TO_HUGGINGFACE.md` (free tier + paid-offering architecture).
- **Demo assets**: `docs/images/` (7 captioned renders from real corpus
  meshes), `examples/` walkthroughs with measured numbers, `LAUNCH_POSTS.md`
  drafts, `LAUNCH_READY_REPORT.md`.
- **`license_guard.py`** — AST scan proving zero copyleft / non-commercial
  imports (CLEAN at every commit).

### Fixed (highlights from the hardening campaigns — full records in *_REPORT.md)
- Fixer: junction-vertex boundary loops silently skipped; `fill_holes()`
  creating non-manifold edges; inside-out marching-cubes output shipping as
  "watertight" (surface fidelity on real broken AI meshes: 60.4 % → **99.4 %
  mean, median 100 %**).
- FEM stress compared MPa-numeric against Pa allowables (FOS pinned at the
  1e6 ceiling) — explicit unit bridge added.
- Unbounded memory in premortem's thin-wall ray channel (2.4 GB → 0.36 GB via
  ray batching) — found the hard way, when the validation harness OOM'd the
  build machine.
- Read-only output directory produced a hollow PASS with zero deliverables.
- False "not watertight" FAIL on clean parts; an 11.3-minute hosted job with
  no feedback (→ 71.5 s worst-case under the space preset); silent rescaling
  of every upload (→ keep-original-size + explicit unit nudge).

### Verified
- **Foolproofing: the full 143-cell matrix is complete** — every entry point
  × every pathological input class on shipped code: **141/141 product cells
  clean** (0 crashes, 0 silent-wrongs, 0 hangs, 0 memory hogs); the only two
  failures are deliberately planted tripwires proving the detection works.
  See `FOOLPROOF_REPORT.md`.
- All selftests green: fixer, solidify, printability, reinforce (+tiers),
  FEM (closed-form gates), warp calibration.

### Notes
- **`autorig` (animation build) ships separately** — not bundled.
- Permissive-only (MIT/BSD/Apache/MPL-2); GPL/CGAL/non-commercial
  deliberately unreachable; `pyQuadriFlow` remains an LGPL-flagged opt-in
  extra (its prebuilt blob provably links Eigen's LGPL solver — the pro
  package ships a license-clean rebuild instead).
- Physics predictions are **uncalibrated estimates** unless a coupon is
  fitted; verdicts are advisory. The remaining unwalked gates are physical:
  print one warp coupon, load one graded bracket, measure real Space timings.

### Remaining before publish
Owner actions only — see `START_HERE_LAUNCH_CHECKLIST.md`: trademark check on
the name, set author/homepage, GitHub push, Space deploy, Lemon Squeezy
test-mode purchase, launch posts.
